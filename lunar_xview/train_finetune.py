"""Fine-tuning parziale di DINO con positivi e negativi campionati dalla griglia."""

import argparse
import csv
import json
import math
from copy import copy
from datetime import datetime
from itertools import islice
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader, Dataset, Subset

from .config import DEFAULT_CONFIG, check_training_config, load_config
from .dataset import RoverDataset
from .grid import CandidateGrid
from .model import LunarModel
from .train import validation_score
from .train_grid import grid_loss
from .validate import Validation, encode


class FineTuneModel(LunarModel):
    """Stesse chiavi dei checkpoint originali; sblocca solo la coda del ViT."""

    def __init__(self, cfg, trainable_blocks=2, image_batch_size=32, pretrained=True):
        super().__init__(cfg, pretrained=pretrained)
        if not hasattr(self.encoder, "blocks") or not hasattr(self.encoder, "norm"):
            raise ValueError("Il fine-tuning richiede un ViT con blocks e norm")
        if not 0 <= trainable_blocks <= len(self.encoder.blocks):
            raise ValueError(f"trainable_blocks deve essere fra 0 e {len(self.encoder.blocks)}")
        if image_batch_size < 1:
            raise ValueError("image_batch_size deve essere positivo")
        self.trainable_blocks = trainable_blocks
        self.image_batch_size = image_batch_size
        if trainable_blocks:
            for block in self.encoder.blocks[-trainable_blocks:]:
                block.requires_grad_(True)
            self.encoder.norm.requires_grad_(True)

    def train(self, mode=True):
        super().train(mode)  # LunarModel mantiene l'encoder congelato in eval.
        if self.trainable_blocks:
            for block in self.encoder.blocks[-self.trainable_blocks:]:
                block.train(mode)
            self.encoder.norm.train(mode)
        return self

    def extract_features(self, images):
        # Limita il singolo forward, non la somma delle attivazioni per backward.
        return torch.cat([super(FineTuneModel, self).extract_features(part)
                          for part in images.split(self.image_batch_size)])


class IndexedPanoramas(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return index, self.dataset[index]


def training_geometry(dataset, val_dataset, grid, footprint):
    """Stesso margine geografico di train_grid, anche per il mining."""
    allowed = torch.from_numpy(grid.xy[:, 1] <= dataset.max_center_y).nonzero().flatten()
    centers = torch.from_numpy(grid.xy)[allowed]
    xy = torch.tensor([(r["x"], r["y"]) for r in dataset.rows], dtype=torch.float64)
    positive = (xy[:, None] - centers[None]).abs().amax(2) <= footprint / 2
    if not len(allowed) or not positive.any(1).all():
        raise ValueError("Griglia di training senza copertura di tutti i rover")
    first_val_y = min(r["y"] for r in val_dataset.rows)
    first_val_center = min(y for _, y in grid.xy if y >= first_val_y - footprint / 2)
    if centers[:, 1].max().item() + footprint + grid.g.gy > first_val_center:
        raise ValueError("Manca il margine geografico fra train e validazione")
    return allowed, positive


def sample_candidates(scores, positive, n_positive, n_random, n_hard, generator):
    """Indici locali nella griglia ammessa, un insieme distinto per panoramica.

    I negativi difficili hanno similarita massima nella banca di mining, esclusi
    tutti i positivi e i negativi casuali gia scelti. Nessun campionamento ripetuto.
    """
    if n_positive < 1 or min(n_random, n_hard) < 0 or n_random + n_hard < 1:
        raise ValueError("Servono almeno un positivo e un negativo")
    if scores.shape != positive.shape or not torch.isfinite(scores).all():
        raise ValueError("Punteggi di mining non validi")
    samples = []
    for row, mask in zip(scores.cpu(), positive.cpu()):
        pos = mask.nonzero().flatten()
        neg = (~mask).nonzero().flatten()
        if len(pos) < n_positive or len(neg) < n_random + n_hard:
            raise ValueError("Candidati insufficienti per il campionamento richiesto")
        pos = pos[torch.randperm(len(pos), generator=generator)[:n_positive]]
        random = neg[torch.randperm(len(neg), generator=generator)[:n_random]]
        eligible = ~mask.clone()
        eligible[random] = False
        hard = row.masked_fill(~eligible, -torch.inf).argsort(descending=True, stable=True)[:n_hard]
        samples.append(torch.cat((pos, random, hard)))
    selected = torch.stack(samples)
    unique, inverse = selected.unique(sorted=True, return_inverse=True)
    return unique, inverse, positive.cpu().gather(1, selected)


@torch.inference_mode()
def mining_bank(model, maps, device, batch_size):
    return torch.cat([model.project_map(part.to(device))
                      for part in maps.split(batch_size)])


@torch.inference_mode()
def evaluate_epoch(model, dataset, val_dataset, grid, allowed, cfg, folder, epoch):
    """Ricalcola tutte le feature con i pesi correnti, senza riusare quelle vecchie."""
    model.eval()
    device = next(model.parameters()).device
    size, workers = cfg["eval_batch_size"], cfg["num_workers"]
    validation = Validation.__new__(Validation)
    validation.device, validation.grid = device, grid
    validation.batch_size, validation.rows = size, val_dataset.rows
    validation.maps = encode(grid, model.extract_features, device, size, 0, "Mappa aggiornata")
    validation.panos = encode(val_dataset, model.panorama_features, device, size, workers, "Val")
    results = validation.evaluate(model, folder / f"val_epoch_{epoch}", epoch, plots=False)
    training = copy(validation)
    training.rows = dataset.rows
    training.panos = encode(dataset, model.panorama_features, device, size, workers, "Train")
    train_results = training.evaluate(model, folder / f"train_epoch_{epoch}",
                                      epoch, plots=False, split="train")
    bank = mining_bank(model, validation.maps[allowed], device, size)
    return train_results, results, bank


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train_epoch(model, loader, grid, allowed, positive, bank, optimizer, scaler,
                generator, cfg, epoch, log, max_steps=None, warmup_steps=0,
                gradient_accumulation=1, gradient_clip_norm=1.):
    if gradient_accumulation < 1:
        raise ValueError("gradient_accumulation deve essere positivo")
    if not math.isfinite(gradient_clip_norm) or gradient_clip_norm <= 0:
        raise ValueError("gradient_clip_norm deve essere positivo e finito")
    device = next(model.parameters()).device
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    synchronize(device)
    start = previous = perf_counter()
    total_loss, examples, skipped = 0., 0, 0
    optimizer_steps = 0
    total_steps = len(loader) if max_steps is None else min(max_steps, len(loader))
    optimizer.zero_grad(set_to_none=True)
    measured_seconds = []
    for step, (ids, panorama) in enumerate(islice(loader, max_steps), 1):
        if step > 1 and (step - 1) % gradient_accumulation == 0:
            optimizer.zero_grad(set_to_none=True)
        q = model.encode_panorama(panorama.to(device, non_blocking=True))
        # La banca puo essere vecchia di un'epoca: serve SOLO a scegliere gli ID.
        with torch.no_grad():
            scores = (q.detach() @ bank.T).cpu()
        unique, inverse, mask = sample_candidates(
            scores, positive[ids], cfg["positives"], cfg["random_negatives"],
            cfg["hard_negatives"], generator)
        crops = torch.stack([grid[i] for i in allowed[unique].tolist()]).to(device)
        maps = model.encode_map(crops)  # Forward corrente, con gradienti su entrambi i rami.
        selected_scores = (q @ maps.T).gather(1, inverse.to(device))
        loss = grid_loss(selected_scores, mask.to(device), cfg["temperature"])
        if not torch.isfinite(loss):
            raise RuntimeError(f"Loss non finita: epoca {epoch}, batch {step}")
        group_start = ((step - 1) // gradient_accumulation) * gradient_accumulation
        group_size = min(gradient_accumulation, total_steps - group_start)
        scaler.scale(loss / group_size).backward()
        if step % gradient_accumulation == 0 or step == total_steps:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], gradient_clip_norm
            )
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped += int(scaler.get_scale() < old_scale)
            optimizer_steps += 1
        value = loss.item()
        total_loss += value * len(ids)
        examples += len(ids)
        # Sincronizzazione esplicita: il benchmark include davvero il lavoro CUDA.
        synchronize(device)
        now = perf_counter()
        seconds = now - previous
        previous = now
        if step > warmup_steps:
            measured_seconds.append(seconds)
        log.writerow([epoch, step, value, seconds, len(ids), len(unique), skipped])
        if step == 1 or step % 20 == 0 or max_steps is not None:
            print(f"Epoca {epoch} | batch {step}/{len(loader)} | loss {value:.5f} | "
                  f"{seconds:.2f} s | {len(unique)} ritagli distinti", flush=True)
    if not examples:
        raise ValueError("Nessun batch di training")
    if skipped == optimizer_steps:
        raise RuntimeError("Tutti gli aggiornamenti saltati per gradienti non finiti")
    return dict(loss=total_loss / examples, train_seconds=perf_counter() - start,
                peak_cuda_mb=(torch.cuda.max_memory_allocated(device) / 1e6
                              if device.type == "cuda" else 0.),
                skipped_steps=skipped, optimizer_steps=optimizer_steps,
                measured_steps=len(measured_seconds),
                mean_step_seconds=(sum(measured_seconds) / len(measured_seconds)
                                   if measured_seconds else None))


def argument_parser(description=__doc__, dino=True):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    if dino:
        parser.add_argument("--encoder-checkpoint", type=Path,
                            help="Carica solo DINO; proiezioni nuove, nessun resume")
        parser.add_argument("--trainable-blocks", type=int, default=2,
                            help="Ultimi blocchi DINO allenabili; 0 per il controllo congelato")
    parser.add_argument("--batch-size", type=int, default=8, help="Panoramiche per aggiornamento")
    parser.add_argument("--image-batch-size", type=int, default=32, help="Immagini per forward dell'encoder")
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--positives", type=int, default=4, help="Positivi per panoramica")
    parser.add_argument("--random-negatives", type=int, default=8)
    parser.add_argument("--hard-negatives", type=int, default=8)
    parser.add_argument("--encoder-lr", type=float, default=1e-5)
    parser.add_argument("--projection-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--benchmark-steps", type=int, default=0,
                        help="Misura N passi dopo il warmup, senza validazione o checkpoint")
    parser.add_argument("--benchmark-warmup", type=int, default=3)
    return parser


def check_args(parser, args):
    if min(getattr(args, "trainable_blocks", 0), args.random_negatives, args.hard_negatives,
           args.benchmark_steps, args.benchmark_warmup) < 0:
        parser.error("Conteggi di blocchi, negativi e passi non possono essere negativi")
    if min(args.image_batch_size, args.eval_batch_size, args.positives) < 1:
        parser.error("Dimensioni dei batch e numero di positivi devono essere positivi")
    if args.random_negatives + args.hard_negatives < 1:
        parser.error("Occorre almeno un negativo per panoramica")
    if not math.isfinite(args.encoder_lr) or args.encoder_lr <= 0:
        parser.error("encoder-lr deve essere positivo e finito")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("weight-decay deve essere non negativo e finito")
    return args


def parse_args():
    parser = argument_parser()
    return check_args(parser, parser.parse_args())


def main():
    args = parse_args()
    cfg = load_config(args.config)
    for key in ("batch_size", "num_workers", "epochs", "patience", "eval_batch_size",
                "trainable_blocks", "image_batch_size", "positives", "random_negatives",
                "hard_negatives", "encoder_lr", "weight_decay"):
        cfg[key] = getattr(args, key)
    cfg.update(learning_rate=args.projection_lr, validate=True,
               early_stopping_metric="patch_accuracy_5")
    check_training_config(cfg)
    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_num_threads(1)
    model = FineTuneModel(cfg, args.trainable_blocks, args.image_batch_size,
                          pretrained=args.encoder_checkpoint is None)
    if args.encoder_checkpoint is not None:
        source = torch.load(args.encoder_checkpoint, map_location="cpu", weights_only=True)
        if source["config"]["encoder"] != cfg["encoder"]:
            raise ValueError("Encoder del checkpoint diverso dalla configurazione")
        model.encoder.load_state_dict({k.removeprefix("encoder."): v
                                       for k, v in source["model"].items()
                                       if k.startswith("encoder.")})
        del source
    run_training(model, cfg, args)


def run_training(model, cfg, args, run_name="finetune", run_detail=None, metadata=None):
    """Loop condiviso: i modelli forniscono feature separate per mappe e panoramiche."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_num_threads(1)
    model.to(device).eval()
    dataset = RoverDataset(cfg, split="train", augment=True)
    dataset.panorama_only, dataset.augment = True, False
    val_dataset = RoverDataset(cfg, split="val", panorama_only=True)
    grid = CandidateGrid(cfg, "train")
    allowed, positive = training_geometry(dataset, val_dataset, grid, cfg["footprint_m"])
    if (positive.sum(1) < args.positives).any() or ((~positive).sum(1) <
                                                args.random_negatives + args.hard_negatives).any():
        raise ValueError("Campionamento richiesto incompatibile con la griglia")
    loader = DataLoader(IndexedPanoramas(dataset), batch_size=cfg["batch_size"],
                        shuffle=True, num_workers=cfg["num_workers"],
                        pin_memory=device.type == "cuda", persistent_workers=False,
                        generator=torch.Generator().manual_seed(cfg["seed"]))
    steps = args.benchmark_steps + args.benchmark_warmup if args.benchmark_steps else None
    if steps is not None and steps > len(loader):
        raise ValueError("Benchmark e warmup superano il numero di batch di un'epoca")
    groups = [{"params": list(model.pano_projection.parameters()) +
                         list(model.map_projection.parameters()), "lr": args.projection_lr}]
    projection_ids = {id(p) for p in groups[0]["params"]}
    encoder_params = [p for p in model.parameters() if p.requires_grad and id(p) not in projection_ids]
    if encoder_params:
        groups.append({"params": encoder_params, "lr": args.encoder_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.,
                                  enabled=model.mixed_precision and device.type == "cuda")
    generator = torch.Generator().manual_seed(cfg["seed"] + 1)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    kind = f"benchmark_{run_name}" if steps is not None else f"train_{run_name}"
    if run_detail is None:
        run_detail = f"{args.trainable_blocks}blocks"
    folder = cfg["output_dir"] / f"{kind}_{cfg['aggregation']}_{run_detail}_{stamp}"
    folder.mkdir(parents=True)
    settings = dict(cfg, data_root=str(cfg["data_root"]), output_dir=str(cfg["output_dir"]),
                    device=str(device), optimizer="AdamW", gradient_clip_norm=1.,
                    train_size=len(dataset), validation_size=len(val_dataset),
                    train_candidates=len(allowed), validation_candidates=len(grid),
                    max_center_y=dataset.max_center_y, loss="sampled_grid_forward",
                    mining="epoch_bank_only_for_selection_fresh_features_in_loss",
                    trainable_encoder_parameters=sum(p.numel() for p in encoder_params),
                    projections_initialized_from_scratch=True,
                    encoder_checkpoint=(str(args.encoder_checkpoint.resolve())
                                        if getattr(args, "encoder_checkpoint", None) is not None else None),
                    benchmark_steps=args.benchmark_steps, benchmark_warmup=args.benchmark_warmup)
    if hasattr(args, "trainable_blocks"):
        settings["trainable_final_norm"] = bool(args.trainable_blocks)
    settings.update(metadata or {})
    (folder / "config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(f"Output {folder}\n{len(dataset)} rover | {len(allowed)} candidati train | "
          f"{settings['trainable_encoder_parameters']:,} parametri encoder allenabili", flush=True)
    prepare_start = perf_counter()
    with torch.inference_mode():
        features = encode(Subset(grid, allowed.tolist()), model.extract_features, device,
                          cfg["eval_batch_size"], 0, "Banca iniziale per mining")
        bank = mining_bank(model, features, device, cfg["eval_batch_size"])
    del features
    synchronize(device)
    preparation_seconds = perf_counter() - prepare_start
    best_scores, best_epoch = {}, 0
    files = {"patch_accuracy_5": "best_patch.pt", "median_m": "best_distance.pt"}
    with (folder / "loss.csv").open("w", newline="", encoding="utf-8") as loss_file, \
            (folder / "validation.csv").open("w", newline="", encoding="utf-8") as val_file:
        log, val_log = csv.writer(loss_file), csv.writer(val_file)
        log.writerow(["epoch", "batch", "loss", "batch_seconds", "panoramas", "unique_maps", "skipped_steps"])
        val_log.writerow(["epoch", "train_loss", "train_seconds", "evaluation_seconds", "peak_cuda_mb",
                          "skipped_steps", "median_m", "mean_m", "patch_accuracy_1", "patch_accuracy_5",
                          "train_median_m", "train_mean_m", "train_patch_accuracy_1", "train_patch_accuracy_5",
                          "train_within_100m", "val_within_100m", "best_epoch"])
        for epoch in range(1, cfg["epochs"] + 1):
            stats = train_epoch(model, loader, grid, allowed, positive, bank, optimizer,
                                scaler, generator, cfg, epoch, log, steps,
                                args.benchmark_warmup if steps is not None else 0)
            loss_file.flush()
            if steps is not None:
                report = dict(stats, preparation_seconds=preparation_seconds,
                              warmup_steps=args.benchmark_warmup, batches_per_epoch=len(loader),
                              estimated_training_epoch_seconds=stats["mean_step_seconds"] * len(loader),
                              excludes="evaluation, checkpoint saving and initial mining bank")
                (folder / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
                print(json.dumps(report, indent=2), flush=True)
                print("Benchmark completato; nessun checkpoint salvato.", flush=True)
                return
            start = perf_counter()
            train_results, results, bank = evaluate_epoch(
                model, dataset, val_dataset, grid, allowed, cfg, folder, epoch)
            evaluation_seconds = perf_counter() - start
            improved = []
            for name in files:
                score = validation_score(results, name)
                if name not in best_scores or score > best_scores[name]:
                    best_scores[name] = score
                    improved.append(name)
                    if name == "patch_accuracy_5":
                        best_epoch = epoch
            checkpoint = dict(epoch=epoch, loss=stats["loss"], config=settings,
                              model=model.state_dict(), optimizer=optimizer.state_dict(),
                              scaler=scaler.state_dict(), validation=results,
                              training_metrics=train_results, best_epoch=best_epoch)
            torch.save(checkpoint, folder / "checkpoint.pt")
            for name in improved:
                torch.save(checkpoint, folder / files[name])
            val_log.writerow([epoch, stats["loss"], stats["train_seconds"], evaluation_seconds,
                              stats["peak_cuda_mb"], stats["skipped_steps"], results["median_m"],
                              results["mean_m"], results["patch_accuracy"]["@1"], results["patch_accuracy"]["@5"],
                              train_results["median_m"], train_results["mean_m"],
                              train_results["patch_accuracy"]["@1"], train_results["patch_accuracy"]["@5"],
                              train_results["success_rates"]["within_100m"],
                              results["success_rates"]["within_100m"], best_epoch])
            val_file.flush()
            print(f"Epoca {epoch} | training {stats['train_seconds']:.1f} s | "
                  f"valutazione {evaluation_seconds:.1f} s | "
                  f"picco CUDA {stats['peak_cuda_mb']:.0f} MB | migliore {best_epoch}", flush=True)
            if cfg["patience"] and epoch - best_epoch >= cfg["patience"]:
                print(f"Arresto anticipato, epoca migliore {best_epoch}", flush=True)
                break
    print(f"Completato: {folder}", flush=True)


if __name__ == "__main__":
    main()
