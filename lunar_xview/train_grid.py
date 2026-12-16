"""Training delle proiezioni sulla griglia, con DINO congelato e feature in cache."""

import argparse
import csv
import json
from copy import copy
from datetime import datetime
from pathlib import Path
from time import perf_counter

import torch

from .config import DEFAULT_CONFIG, check_training_config, load_config
from .dataset import RoverDataset
from .grid import CandidateGrid
from .model import LunarModel
from .train import validation_score
from .validate import Validation, encode


def grid_loss(scores, positive, temperature):
    """Media delle log-probabilità dei positivi, direzione panoramica -> mappa.

    Tutti i candidati ammessi entrano nel denominatore. Le colonne possono non
    contenere positivi: non si applica la direzione inversa della vecchia loss.
    """
    counts = positive.sum(1)
    if (counts == 0).any():
        raise ValueError("Una panoramica non ha positivi nella griglia di training")
    logits = scores / temperature
    return (torch.logsumexp(logits, dim=1)
            - logits.masked_fill(~positive, 0).sum(1) / counts).mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--encoder-checkpoint", type=Path,
                        help="Opzionale: riusa solo DINO da un checkpoint; altrimenti carica "
                             "DINO preaddestrato dalla cache o lo scarica")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()
    cfg = load_config(args.config)
    cfg["num_workers"] = args.num_workers
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    check_training_config(cfg)
    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_num_threads(1)
    if args.encoder_checkpoint is None:
        model = LunarModel(cfg, pretrained=True)
    else:
        source = torch.load(args.encoder_checkpoint, map_location="cpu", weights_only=True)
        if source["config"]["encoder"] != cfg["encoder"]:
            raise ValueError("Encoder del checkpoint diverso dalla configurazione")
        model = LunarModel(cfg, pretrained=False)
        model.encoder.load_state_dict({k.removeprefix("encoder."): v
                                       for k, v in source["model"].items()
                                       if k.startswith("encoder.")})
        del source
    model.to(device).eval()

    # Stessi rover e stesso limite geografico del training precedente.
    dataset = RoverDataset(cfg, split="train", augment=True)
    dataset.panorama_only = True
    dataset.augment = False
    val_dataset = RoverDataset(cfg, split="val", panorama_only=True)
    grid = CandidateGrid(cfg, "train")
    allowed = torch.from_numpy(grid.xy[:, 1] <= dataset.max_center_y)
    centers = torch.from_numpy(grid.xy[allowed.numpy()])
    xy = torch.tensor([(r["x"], r["y"]) for r in dataset.rows], dtype=torch.float64)
    positives = (xy[:, None] - centers[None, :]).abs().amax(2) <= cfg["footprint_m"] / 2
    counts = positives.sum(1)
    if not (counts > 0).all():
        raise ValueError("Griglia di training senza copertura di tutti i rover")
    # Nessun ritaglio ammesso deve sovrapporsi ai ritagli positivi di validazione.
    first_val_y = min(r["y"] for r in val_dataset.rows)
    first_val_center = min(y for _, y in grid.xy if y >= first_val_y - cfg["footprint_m"] / 2)
    if centers[:, 1].max().item() + cfg["footprint_m"] + grid.g.gy > first_val_center:
        raise ValueError("Manca il margine geografico fra train e validazione")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = cfg["output_dir"] / f"train_grid_{cfg['aggregation']}_{stamp}"
    folder.mkdir(parents=True)
    settings = dict(cfg, data_root=str(cfg["data_root"]), output_dir=str(cfg["output_dir"]),
                    device=str(device), loss="grid_supervised_contrastive_forward",
                    train_size=len(dataset), train_candidates=int(allowed.sum()),
                    validation_candidates=len(grid), max_center_y=dataset.max_center_y,
                    mean_positives=counts.float().mean().item(),
                    encoder_checkpoint=(str(args.encoder_checkpoint.resolve())
                                        if args.encoder_checkpoint is not None else None),
                    projections_initialized_from_scratch=True,
                    negative_policy="all_nonpositive_training_grid_candidates")
    settings["crop_sampling"] = "fixed_grid_no_offset_augmentation"
    (folder / "config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(f"Output {folder}\n{len(dataset)} rover | {allowed.sum().item()} mappe train | "
          f"positivi media {counts.float().mean():.2f}, min {counts.min()}, max {counts.max()}", flush=True)

    start = perf_counter()
    with torch.no_grad():
        maps = encode(grid, model.extract_features, device, cfg["batch_size"], 0, "Cache mappa")
        panos = encode(dataset, model.panorama_features, device, cfg["batch_size"],
                       args.num_workers, "Cache panoramiche train")
        val_panos = encode(val_dataset, model.panorama_features, device, cfg["batch_size"],
                           args.num_workers, "Cache panoramiche val")
    cache_seconds = perf_counter() - start
    torch.save({"maps": maps, "panos": panos, "val_panos": val_panos,
                "train_ids": dataset.ids, "val_ids": val_dataset.ids,
                "grid_xy": torch.from_numpy(grid.xy), "config": settings}, folder / "features.pt")
    print(f"Feature salvate in {cache_seconds:.1f} s", flush=True)

    validation = Validation.__new__(Validation)
    validation.device, validation.grid = device, grid
    validation.rows, validation.batch_size = val_dataset.rows, cfg["batch_size"]
    validation.maps, validation.panos = maps, val_panos
    # Stessa griglia completa della validazione, con i rover effettivi di training.
    training = copy(validation)
    training.rows, training.panos = dataset.rows, panos
    train_maps = maps[allowed].to(device)
    panos, positives = panos.to(device), positives.to(device)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                                 lr=cfg["learning_rate"])
    generator = torch.Generator().manual_seed(cfg["seed"])
    best_scores, best_epoch = {}, 0
    metric = cfg["early_stopping_metric"]
    files = {"patch_accuracy_5": "best_patch.pt", "median_m": "best_distance.pt"}
    files.setdefault(metric, "best.pt")
    with (folder / "validation.csv").open("w", newline="", encoding="utf-8") as file:
        log = csv.writer(file)
        log.writerow(["epoch", "train_loss", "train_seconds", "median_m", "mean_m",
                      "patch_accuracy_1", "patch_accuracy_5", "best_epoch", "peak_cuda_mb",
                      "train_median_m", "train_mean_m", "train_patch_accuracy_1",
                      "train_patch_accuracy_5", "train_within_100m", "val_within_100m"])
        for epoch in range(1, cfg["epochs"] + 1):
            model.train()
            start = perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            total = 0.
            for ids in torch.randperm(len(dataset), generator=generator).split(cfg["batch_size"]):
                ids = ids.to(device)
                optimizer.zero_grad(set_to_none=True)
                # Le feature restano fisse; entrambe le proiezioni ricevono gradienti.
                scores = model.project_panorama(panos[ids]) @ model.project_map(train_maps).T
                loss = grid_loss(scores, positives[ids], cfg["temperature"])
                if not torch.isfinite(loss):
                    raise RuntimeError("Loss non finita")
                loss.backward()
                optimizer.step()
                total += loss.item() * len(ids)
            seconds = perf_counter() - start
            average = total / len(dataset)
            peak = torch.cuda.max_memory_allocated(device) / 1e6 if device.type == "cuda" else 0
            print(f"Epoca {epoch} | loss {average:.6f} | training {seconds:.2f} s | "
                  f"picco CUDA {peak:.1f} MB", flush=True)
            train_results = training.evaluate(model, folder / f"train_epoch_{epoch}",
                                              epoch, plots=False, split="train")
            results = validation.evaluate(model, folder / f"val_epoch_{epoch}", epoch, plots=False)
            checkpoint = dict(epoch=epoch, loss=average, config=settings,
                              model=model.state_dict(), optimizer=optimizer.state_dict(),
                              validation=results, training_metrics=train_results)
            torch.save(checkpoint, folder / "checkpoint.pt")
            for name, filename in files.items():
                score = validation_score(results, name)
                if name not in best_scores or score > best_scores[name]:
                    best_scores[name] = score
                    torch.save(checkpoint, folder / filename)
                    if name == metric:
                        best_epoch = epoch
            log.writerow([epoch, average, seconds, results["median_m"], results["mean_m"],
                          results["patch_accuracy"]["@1"], results["patch_accuracy"]["@5"],
                          best_epoch, peak, train_results["median_m"], train_results["mean_m"],
                          train_results["patch_accuracy"]["@1"], train_results["patch_accuracy"]["@5"],
                          train_results["success_rates"]["within_100m"],
                          results["success_rates"]["within_100m"]])
            file.flush()
            if cfg["patience"] and epoch - best_epoch >= cfg["patience"]:
                print(f"Arresto anticipato, epoca migliore {best_epoch}", flush=True)
                break
    print(f"Completato: {folder} | epoca migliore {best_epoch}", flush=True)


if __name__ == "__main__":
    main()
