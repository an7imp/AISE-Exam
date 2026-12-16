"""Train the pretrained TransGeo-style model on the lunar grid."""

import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from .config import check_training_config, load_config
from .grid import CandidateGrid
from .train import validation_score
from .train_finetune import (IndexedPanoramas, evaluate_epoch, mining_bank,
                             train_epoch, training_geometry)
from .transgeo_dataset import TransGeoDataset
from .transgeo_model import TransGeoModel
from .validate import encode


DEFAULT_TRANSGEO_CONFIG = Path(__file__).with_name("config_transgeo.json")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_TRANSGEO_CONFIG)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--num-workers", type=int)
    args = parser.parse_args()
    cfg = load_config(args.config)
    for key in ("batch_size", "epochs", "num_workers"):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value
        setattr(args, key, cfg[key])
    cfg["model_type"] = "transgeo"
    check_config(cfg)
    return args, cfg


def check_config(cfg):
    check_training_config(cfg)
    if cfg["validate"] is not True:
        raise ValueError("La pipeline TransGeo richiede la validazione a ogni epoca")
    if not isinstance(cfg.get("pretrained"), bool):
        raise ValueError("pretrained deve essere true o false")
    if not isinstance(cfg.get("backbone"), str) or not cfg["backbone"]:
        raise ValueError("backbone deve essere il nome di un modello timm")
    for key in ("ground_width", "ground_height", "image_batch_size",
                "eval_batch_size", "gradient_accumulation"):
        if type(cfg.get(key)) is not int or cfg[key] <= 0:
            raise ValueError(f"{key} deve essere un intero positivo")
    for key in ("panorama_trainable_blocks", "map_trainable_blocks"):
        if type(cfg.get(key)) is not int or cfg[key] < 0:
            raise ValueError(f"{key} deve essere un intero non negativo")
    if type(cfg.get("warmup_epochs")) is not int or cfg["warmup_epochs"] < 0:
        raise ValueError("warmup_epochs deve essere un intero non negativo")
    if cfg["warmup_epochs"] > cfg["epochs"] or (
        cfg["warmup_epochs"] == cfg["epochs"] and cfg["epochs"] > 1
    ):
        raise ValueError("warmup_epochs deve essere inferiore a epochs")
    drop_path = cfg["drop_path"]
    if (isinstance(drop_path, bool) or not isinstance(drop_path, (int, float))
            or not math.isfinite(drop_path) or not 0 <= drop_path < 1):
        raise ValueError("drop_path deve essere finito e tra 0 incluso e 1 escluso")
    weight_decay = cfg["weight_decay"]
    if (isinstance(weight_decay, bool) or not isinstance(weight_decay, (int, float))
            or not math.isfinite(weight_decay) or weight_decay < 0):
        raise ValueError("weight_decay deve essere non negativo e finito")
    if not isinstance(cfg["gradient_checkpointing"], bool):
        raise ValueError("gradient_checkpointing deve essere true o false")


def cosine_warmup_scheduler(optimizer, epochs, warmup_epochs):
    def multiplier(epoch):
        if epochs == 1:
            return 1.
        if warmup_epochs and epoch < warmup_epochs:
            return (epoch + 1) / (warmup_epochs + 1)
        progress = (epoch - warmup_epochs) / (epochs - warmup_epochs)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def run_training(model, cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_num_threads(1)
    model.to(device).eval()

    train_dataset = TransGeoDataset(cfg, split="train", augment=True)
    val_dataset = TransGeoDataset(cfg, split="val", panorama_only=True)
    grid = CandidateGrid(cfg, "train")
    allowed, positive = training_geometry(
        train_dataset, val_dataset, grid, cfg["footprint_m"]
    )
    if (positive.sum(1) < cfg["positives"]).any() or ((~positive).sum(1) <
                                                       cfg["random_negatives"] +
                                                       cfg["hard_negatives"]).any():
        raise ValueError("Campionamento richiesto incompatibile con la griglia")

    loader = DataLoader(
        IndexedPanoramas(train_dataset),
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg["num_workers"],
        pin_memory=device.type == "cuda",
        persistent_workers=cfg["num_workers"] > 0 and cfg["persistent_workers"],
        prefetch_factor=cfg["prefetch_factor"] if cfg["num_workers"] > 0 else None,
        generator=torch.Generator().manual_seed(cfg["seed"]),
    )
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
    )
    scheduler = cosine_warmup_scheduler(
        optimizer, cfg["epochs"], cfg["warmup_epochs"]
    )
    scaler = torch.amp.GradScaler(
        "cuda", init_scale=1024.,
        enabled=model.mixed_precision and device.type == "cuda",
    )
    generator = torch.Generator().manual_seed(cfg["seed"] + 1)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = cfg["output_dir"] / f"train_transgeo_{stamp}"
    folder.mkdir(parents=True)
    settings = dict(
        cfg,
        data_root=str(cfg["data_root"]),
        output_dir=str(cfg["output_dir"]),
        device=str(device),
        optimizer="AdamW",
        scheduler="linear_warmup_cosine",
        gradient_clip_norm=1.,
        loss="sampled_grid_forward",
        mining="random_and_epoch_bank_hard_negatives",
        train_size=len(train_dataset),
        validation_size=len(val_dataset),
        train_candidates=int(allowed.sum()),
        validation_candidates=len(grid),
        max_center_y=train_dataset.max_center_y,
        pretrained=cfg["pretrained"],
        panorama_trainable_blocks=model.panorama_trainable_blocks,
        map_trainable_blocks=model.map_trainable_blocks,
        trainable_panorama_parameters=sum(
            parameter.numel() for parameter in model.pano_encoder.parameters()
            if parameter.requires_grad
        ),
        trainable_map_parameters=sum(
            parameter.numel() for parameter in model.map_encoder.parameters()
            if parameter.requires_grad
        ),
    )
    (folder / "config.json").write_text(
        json.dumps(settings, indent=2), encoding="utf-8"
    )
    print(f"Output {folder} | {len(train_dataset)} rover | "
          f"{int(allowed.sum())} candidati train | {device}", flush=True)

    with torch.inference_mode():
        maps = encode(Subset(grid, allowed.tolist()), model.extract_features, device,
                      cfg["eval_batch_size"], 0, "Banca iniziale per mining")
        bank = mining_bank(model, maps, device, cfg["eval_batch_size"])
    del maps

    metric = cfg["early_stopping_metric"]
    best_scores, best_epoch = {}, 0
    files = {"patch_accuracy_5": "best_patch.pt", "median_m": "best_distance.pt"}
    files.setdefault(metric, "best.pt")
    with (folder / "loss.csv").open("w", newline="", encoding="utf-8") as loss_file, \
            (folder / "validation.csv").open("w", newline="", encoding="utf-8") as val_file:
        log, val_log = csv.writer(loss_file), csv.writer(val_file)
        log.writerow(["epoch", "batch", "loss", "batch_seconds", "panoramas",
                      "unique_maps", "skipped_steps"])
        val_log.writerow(["epoch", "train_loss", "learning_rate", "median_m",
                          "mean_m", "patch_accuracy_1", "patch_accuracy_5", "best_epoch"])
        for epoch in range(1, cfg["epochs"] + 1):
            stats = train_epoch(
                model, loader, grid, allowed, positive, bank, optimizer, scaler,
                generator, cfg, epoch, log,
                gradient_accumulation=cfg["gradient_accumulation"],
            )
            loss_file.flush()
            train_results, results, bank = evaluate_epoch(
                model, train_dataset, val_dataset, grid, allowed, cfg, folder, epoch
            )
            score = validation_score(results, metric)
            if metric not in best_scores or score > best_scores[metric]:
                best_scores[metric] = score
                best_epoch = epoch
                best_file = files[metric]
            else:
                best_file = None

            checkpoint = dict(
                epoch=epoch,
                loss=stats["loss"],
                config=settings,
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                scaler=scaler.state_dict(),
                validation=results,
                training_metrics=train_results,
                best_epoch=best_epoch,
            )
            torch.save(checkpoint, folder / "checkpoint.pt")
            for name, filename in files.items():
                if name == metric and best_file == filename:
                    torch.save(checkpoint, folder / filename)
                elif name != metric:
                    score = validation_score(results, name)
                    if name not in best_scores or score > best_scores[name]:
                        best_scores[name] = score
                        torch.save(checkpoint, folder / filename)

            val_log.writerow([
                epoch, stats["loss"], optimizer.param_groups[0]["lr"],
                results["median_m"], results["mean_m"],
                results["patch_accuracy"]["@1"],
                results["patch_accuracy"].get("@5"),
                best_epoch,
            ])
            val_file.flush()
            print(f"Epoca {epoch}/{cfg['epochs']} | loss {stats['loss']:.5f} | "
                  f"val median {results['median_m']:.1f} m | best {best_epoch}",
                  flush=True)
            scheduler.step()
            if cfg["patience"] and epoch - best_epoch >= cfg["patience"]:
                print(f"Arresto anticipato, epoca migliore {best_epoch}", flush=True)
                break
    print(f"Completato: {folder}", flush=True)
    return folder


def main():
    _, cfg = parse_args()
    torch.manual_seed(cfg["seed"])
    model = TransGeoModel(cfg)
    run_training(model, cfg)


if __name__ == "__main__":
    main()
