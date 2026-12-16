"""Localizzazione sullo split val con tutti i candidati della mappa di train."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import load_config
from .dataset import RoverDataset
from .grid import CandidateGrid
from .loss import cosine_matrix
from .metrics import TOP_K, localization_metrics, print_metrics
from .model import LunarModel


def model_from_config(cfg):
    """Costruisce il modello del checkpoint senza scaricare pesi preaddestrati."""
    if cfg.get("model_type") == "transgeo":
        from .transgeo_model import TransGeoModel
        return TransGeoModel(cfg, pretrained=False)
    if cfg.get("model_type") in ("dual_encoder", "dual_efficientnet_b0"):
        from .dual_model import DualEncoderModel
        return DualEncoderModel(cfg, pretrained=False)
    return LunarModel(cfg, pretrained=False)


def encode(dataset, extract, device, size, workers, label):
    # L'ordine del DataLoader deve corrispondere a grid.xy o a dataset.rows.
    loader = DataLoader(dataset, batch_size=size, shuffle=False, num_workers=workers,
                        pin_memory=device.type == "cuda")
    parts = []
    for step, images in enumerate(loader, 1):
        parts.append(extract(images.to(device, non_blocking=True)).cpu())
        if step == 1 or step % 25 == 0 or step == len(loader):
            print(f"{label}  {min(step * size, len(dataset))}/{len(dataset)}", flush=True)
    return torch.cat(parts)


def save_results(folder, metrics, columns, grid, indices, scores):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    columns["similarity"] = scores[:, 0]
    with (folder / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(columns.keys())
        writer.writerows(zip(*columns.values()))

    # Salviamo anche le aree da esaminare in un futuro raffinamento locale.
    with (folder / "top_candidates.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["panorama_id", "rank", "index", "x", "y", "similarity"])
        for name, ids, values in zip(columns["panorama_id"], indices, scores):
            for rank, (idx, value) in enumerate(zip(ids, values), 1):
                writer.writerow([name, rank, idx, *grid.xy[idx], value])


class Validation:
    """Le caratteristiche del DINOv3 congelato si possono riusare tra le epoche."""

    @torch.inference_mode()
    def __init__(self, model, cfg, batch_size, workers):
        model.eval()
        self.device = next(model.parameters()).device
        self.grid = CandidateGrid(cfg, "train")
        if cfg.get("model_type") == "transgeo":
            from .transgeo_dataset import TransGeoDataset
            dataset = TransGeoDataset(cfg, split="val", panorama_only=True)
        else:
            dataset = RoverDataset(cfg, split="val", panorama_only=True)
        self.rows = dataset.rows
        if not self.rows:
            raise ValueError("Lo split di validazione è vuoto")
        self.batch_size = batch_size
        # I ritagli provengono tutti dalla stessa mappa. I worker leggono i PNG dei rover.
        self.maps = encode(self.grid, model.extract_features, self.device, batch_size, 0, "Mappa")
        self.panos = encode(dataset, model.panorama_features, self.device, batch_size,
                            workers, "Panoramiche")

    @torch.inference_mode()
    def evaluate(self, model, folder, epoch, plots=True, panorama_id=None, split="val"):
        model.eval()
        maps = model.project_map(self.maps.to(self.device))
        panos = model.project_panorama(self.panos.to(self.device))
        indices, scores = [], []
        for batch in panos.split(self.batch_size):
            similarity = cosine_matrix(batch, maps)
            if not torch.isfinite(similarity).all():
                raise RuntimeError("Similarità non finita")
            # In caso di parità scegliamo prima l'indice più basso.
            ids = similarity.argsort(dim=1, descending=True, stable=True)[:, :max(TOP_K)]
            indices.append(ids.cpu().numpy())
            scores.append(similarity.gather(1, ids).cpu().numpy())

        indices, scores = np.vstack(indices), np.vstack(scores)
        metrics, columns = localization_metrics(self.rows, self.grid, indices)
        metrics["epoch"] = epoch
        metrics["split"] = split
        print_metrics(metrics, label="Training" if split == "train" else "Validazione")
        save_results(folder, metrics, columns, self.grid, indices, scores)
        if plots:
            from .validation_plots import plot_validation
            plot_validation(folder, self.grid, columns, panos, maps, panorama_id)
        print(f"Risultati in {folder}", flush=True)
        return metrics


def main():
    parser = argparse.ArgumentParser(description="Valida il checkpoint sulla griglia di train")
    parser.add_argument("--checkpoint", type=Path, help="File .pt, di default l'ultimo train salvato")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--panorama-id", help="Heatmap aggiuntiva per un PNG di val")
    args = parser.parse_args()
    path = args.checkpoint
    if path is None:
        runs = load_config()["output_dir"].glob("train_*/checkpoint.pt")
        path = max(runs, key=lambda p: p.stat().st_mtime_ns, default=None)
    if path is None or not path.is_file():
        parser.error("Checkpoint assente. Specifica --checkpoint con il percorso del file .pt")
    path = path.resolve()
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    cfg = checkpoint["config"].copy()
    for key in ("data_root", "output_dir"):
        cfg[key] = Path(cfg[key])
    size = cfg["batch_size"] if args.batch_size is None else args.batch_size
    workers = cfg.get("num_workers", 0) if args.num_workers is None else args.num_workers
    if size < 1 or workers < 0:
        parser.error("Usa batch size positivo e numero di worker non negativo")
    if args.panorama_id:
        split = json.loads((cfg["output_dir"] / "splits.json").read_text(encoding="utf-8"))
        if args.panorama_id not in split["val"]:
            parser.error("Il PNG richiesto deve appartenere allo split val")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_num_threads(1)  # Evita di distribuire i piccoli ritagli su tutti i core CPU.
    print(f"{path} | epoca {checkpoint['epoch']} | {device}", flush=True)
    # Il checkpoint contiene anche l'encoder, quindi non serve scaricarlo.
    model = model_from_config(cfg)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    validation = Validation(model, cfg, size, workers)
    folder = path.parent / ("validation" if path.name == "checkpoint.pt" else f"validation_{path.stem}")
    validation.evaluate(model, folder, checkpoint["epoch"], panorama_id=args.panorama_id)


if __name__ == "__main__":
    main()
