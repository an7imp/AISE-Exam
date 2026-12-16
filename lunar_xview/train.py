"""Addestra le proiezioni sulle coppie dello split geografico salvato."""

import argparse
import csv
import json
from datetime import datetime
from itertools import islice
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader

from .config import DEFAULT_CONFIG, check_training_config, load_config
from .dataset import RoverDataset
from .loss import contrastive_loss, cosine_matrix, pair_masks
from .metrics import TOP_K
from .model import LunarModel


def prepare_model(cfg):
    check_training_config(cfg)
    torch.manual_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return LunarModel(cfg).to(device)


def validation_score(results, metric):
    """Un punteggio maggiore vince. A parità di accuratezza vince la mediana minore."""
    if metric in ("median_m", "mean_m"):
        return (-results[metric],)
    if metric == "grid_accuracy":
        accuracy = results[metric]
    else:
        k = metric.removeprefix("patch_accuracy_")
        accuracy = results["patch_accuracy"].get(f"@{k}")
        if accuracy is None:
            raise ValueError(f"Servono almeno {k} candidati per {metric}")
    return accuracy, -results["median_m"]


def train(model, dataset, cfg, max_batches=None):
    device = next(model.parameters()).device # serve per ottenere il device del modello, che può essere CPU o GPU
    workers = cfg["num_workers"]
    pin = cfg["pin_memory"] and device.type == "cuda"
    # Senza processi separati PyTorch non accetta prefetch e worker persistenti.
    persistent = workers > 0 and cfg["persistent_workers"]
    prefetch = cfg["prefetch_factor"] if workers > 0 else None
    loader = DataLoader(
        dataset, batch_size=cfg["batch_size"], shuffle=True,
        num_workers=workers, pin_memory=pin,
        persistent_workers=persistent, prefetch_factor=prefetch,
        generator=torch.Generator().manual_seed(cfg["seed"]), #generator serve per garantire la riproducibilità dello shuffle dei dati
    )
    if len(dataset) < 2:
        raise ValueError("Occorrono almeno due esempi di train")
    model.train()
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=cfg["learning_rate"]
    )

    # Ogni prova ha una sua cartella, così non si sovrascrivono i checkpoint.
    kind = "verify" if max_batches is not None else "train"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = cfg["output_dir"] / f"{kind}_{cfg['aggregation']}_{stamp}"
    folder.mkdir(parents=True)
    amp = model.mixed_precision and device.type == "cuda"
    settings = dict(cfg, device=str(device), max_batches=max_batches, split="train",
                    loss="supervised_contrastive", train_size=len(dataset),
                    max_center_y=dataset.max_center_y,
                    pin_memory=pin, persistent_workers=persistent, prefetch_factor=prefetch,
                    mixed_precision=amp,
                    data_root=str(cfg["data_root"]), output_dir=str(cfg["output_dir"]))
    (folder / "config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(f"{len(dataset)} esempi di train su {device} | {folder}", flush=True)

    print(f"Batch {cfg['batch_size']} | worker {workers} | precisione mista {amp}", flush=True)

    validation = None
    metric = cfg.get("early_stopping_metric", "median_m")
    best_scores = {}
    best_epoch = 0
    files = {"patch_accuracy_5": "best_patch.pt", "median_m": "best_distance.pt"}
    files.setdefault(metric, "best.pt")
    patience = cfg.get("patience", 0)
    if cfg.get("validate", False):
        print(f"Selezione su {metric} | patience {patience}", flush=True)
        (folder / "validation.csv").write_text(
            "epoch,train_loss,median_m,mean_m,grid_accuracy,"
            + ",".join(f"patch_accuracy_{k}" for k in TOP_K) + ",best_epoch,epochs_without_improvement\n",
            encoding="utf-8"
        )

    with (folder / "loss.csv").open("w", newline="", encoding="utf-8") as file:
        log = csv.writer(file)
        log.writerow(["epoch", "batch", "loss", "batch_seconds", "pairs_per_second",
                      "mean_positives", "multi_positive_fraction", "centered_fraction"])
        for epoch in range(1, cfg["epochs"] + 1):
            losses = []
            pairs = 0
            total_positive = multi_positive = centered = 0
            start = previous = perf_counter()
            for step, (pano, crop, xy, centers) in enumerate(islice(loader, max_batches), 1):
                if len(xy) == 1:  # L'ultimo batch potrebbe contenere solo la coppia corretta.
                    continue
                optimizer.zero_grad()
                pano = pano.to(device, non_blocking=pin)
                crop = crop.to(device, non_blocking=pin)
                positive, negative = pair_masks(xy, centers, cfg["footprint_m"])
                counts = positive.sum(1)
                n_multi = (counts > 1).sum().item()
                n_centered = (xy == centers).all(1).sum().item()
                total_positive += counts.sum().item()
                multi_positive += n_multi
                centered += n_centered
                q, m = model(pano, crop)
                scores = cosine_matrix(q, m)
                loss = contrastive_loss(scores, positive.to(device), negative.to(device), cfg["temperature"])
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Loss non finita all'epoca {epoch}, batch {step}")
                loss.backward()
                optimizer.step()

                losses.append(loss.item())
                # Il tempo comprende l'attesa dei dati e, al primo batch, l'avvio dei worker.
                now = perf_counter()
                seconds = now - previous
                previous = now
                pairs += len(xy)
                log.writerow([epoch, step, losses[-1], seconds, len(xy) / seconds,
                              counts.float().mean().item(), n_multi / len(xy), n_centered / len(xy)])
                if step == 1 or step % 20 == 0 or max_batches is not None:
                    file.flush()
                    print(f"Epoca {epoch} | batch {step} | loss {losses[-1]:.6f} | "
                          f"{seconds:.3f} s | {pairs / (now - start):.1f} coppie/s medie", flush=True)

            file.flush()
            average = sum(losses) / len(losses)
            duration = perf_counter() - start
            print(f"Epoca {epoch} | loss media {average:.6f} | "
                  f"{duration:.1f} s | {pairs / duration:.1f} coppie/s", flush=True)
            print(f"Positivi per rover {total_positive / pairs:.3f} | "
                  f"con più positivi {multi_positive / pairs:.2%} | centrati {centered / pairs:.2%}",
                  flush=True)
            checkpoint = {
                "epoch": epoch, "loss": average, "config": settings,
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            }
            torch.save(checkpoint, folder / "checkpoint.pt")

            if cfg.get("validate", False):
                if validation is None:
                    from .validate import Validation
                    # I worker del training possono essere ancora attivi su Windows.
                    validation = Validation(model, cfg, cfg["batch_size"], min(workers, 4))
                results = validation.evaluate(model, folder / f"val_epoch_{epoch}", epoch, plots=False)
                model.train()
                patches = results["patch_accuracy"]
                checkpoint["validation"] = results
                for name, filename in files.items():
                    # Griglie di prova con meno di 5 candidati non hanno una top 5.
                    if name == "patch_accuracy_5" and name != metric and "@5" not in patches:
                        continue
                    score = validation_score(results, name)
                    if name not in best_scores or score > best_scores[name]:
                        best_scores[name] = score
                        torch.save(checkpoint, folder / filename)
                        print(f"Salvato {filename} all'epoca {epoch}", flush=True)
                        if name == metric:
                            best_epoch = epoch

                waiting = epoch - best_epoch
                with (folder / "validation.csv").open("a", newline="", encoding="utf-8") as history:
                    csv.writer(history).writerow([
                        epoch, average, results["median_m"], results["mean_m"],
                        results["grid_accuracy"], *[patches.get(f"@{k}") for k in TOP_K],
                        best_epoch, waiting,
                    ])
                if patience:
                    print(f"{metric} | epoca migliore {best_epoch} | attesa {waiting}/{patience}", flush=True)
                if patience and waiting >= patience:
                    print(f"Arresto anticipato. Epoca migliore {best_epoch}", flush=True)
                    break
    return folder


def main():
    parser = argparse.ArgumentParser(description="Training ESA Lunar X-view")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--num-workers", type=int, help="Processi di caricamento per questa esecuzione")
    parser.add_argument("--validate", action=argparse.BooleanOptionalAction,
                        help="Valuta la griglia a fine epoca")
    parser.add_argument("--patience", type=int,
                        help="Epoche senza miglioramento prima dello stop (0 disattiva lo stop)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    for key in ("num_workers", "validate", "patience"):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value
    if not cfg["validate"]:
        if args.patience:
            parser.error("--patience richiede la validazione attiva")
        cfg["patience"] = 0
    dataset = RoverDataset(cfg, split="train", augment=True)
    model = prepare_model(cfg)
    train(model, dataset, cfg)


if __name__ == "__main__":
    main()
