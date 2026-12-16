"""Parametri condivisi. I percorsi nel JSON sono relativi al file stesso."""

import json
import math
from pathlib import Path

from torchvision.transforms import Compose, Normalize, ToTensor

from .metrics import TOP_K

# Percorsi della configurazione e dello starter ESA.
DEFAULT_CONFIG = Path(__file__).with_name("config.json")
STARTER = DEFAULT_CONFIG.parents[1] / "lunar-x-view-starter-kit"

# Stessa normalizzazione RGB della baseline, per entrambe le viste.
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
to_tensor = Compose([ToTensor(), Normalize(MEAN, STD)])


def load_config(path=DEFAULT_CONFIG):
    # Lettura del JSON e risoluzione dei percorsi rispetto alla sua cartella.
    path = Path(path).resolve()
    cfg = json.loads(path.read_text(encoding="utf-8"))
    for key in ("data_root", "output_dir"):
        cfg[key] = (path.parent / cfg[key]).resolve()

    # Controllo della cartella di output per proteggere i dati e lo starter.
    if any(cfg["output_dir"].is_relative_to(root) for root in (STARTER, cfg["data_root"])):
        raise ValueError("Scegli una cartella di output esterna ai dati e allo starter")

    # Verifica della quota di validazione, del passo e del lato dei ritagli.
    if not 0 < cfg["val_fraction"] < 1:
        raise ValueError("val_fraction deve essere fra 0 e 1")
    for key in ("stride_m", "footprint_m"):
        if not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"{key} deve essere positivo e finito")

    # Anche i vecchi JSON con un solo lato per i settori quadrati restano validi.
    cfg.setdefault("sectors", 8)
    cfg.setdefault("sector_width", cfg.get("sector_size", 160))
    cfg.setdefault("sector_height", cfg.get("sector_size", 128))
    for key in ("map_size", "sectors", "sector_width", "sector_height"):
        if not isinstance(cfg[key], int) or cfg[key] <= 0:
            raise ValueError(f"{key} deve essere un intero positivo")
    # I file delle prove precedenti usavano un solo processo e precisione FP32.
    cfg.setdefault("num_workers", 0)
    cfg.setdefault("pin_memory", False)
    cfg.setdefault("persistent_workers", False)
    cfg.setdefault("prefetch_factor", 2)
    cfg.setdefault("mixed_precision", False)
    cfg.setdefault("validate", False)
    cfg.setdefault("early_stopping_metric", "median_m")
    cfg.setdefault("patience", 0)
    cfg.setdefault("centered_probability", 1.0)
    cfg.setdefault("max_offset_m", 0)
    if not 0 <= cfg["centered_probability"] <= 1:
        raise ValueError("centered_probability deve essere tra 0 e 1")
    if not 0 <= cfg["max_offset_m"] <= cfg["footprint_m"] / 2:
        raise ValueError("max_offset_m deve essere tra zero e metà del lato")
    return cfg


def check_training_config(cfg):
    if cfg["aggregation"] not in ("concat", "mean"):
        raise ValueError("Scegli concat o mean per aggregation")
    for key in ("embedding_dim", "batch_size", "epochs"):
        if not isinstance(cfg[key], int) or cfg[key] <= 0:
            raise ValueError(f"{key} deve essere un intero positivo")
    if cfg["batch_size"] < 2:
        raise ValueError("La loss contrastiva richiede almeno due coppie")
    if type(cfg["num_workers"]) is not int or cfg["num_workers"] < 0:
        raise ValueError("num_workers deve essere un intero non negativo")
    if cfg["num_workers"] > 0:
        if type(cfg["prefetch_factor"]) is not int or cfg["prefetch_factor"] < 1:
            raise ValueError("prefetch_factor deve essere un intero positivo")
    if type(cfg["patience"]) is not int or cfg["patience"] < 0:
        raise ValueError("patience deve essere un intero non negativo")
    metrics = ["median_m", "mean_m", "grid_accuracy"] + [f"patch_accuracy_{k}" for k in TOP_K]
    if cfg["early_stopping_metric"] not in metrics:
        raise ValueError(f"early_stopping_metric deve essere una tra {', '.join(metrics)}")
    for key in ("pin_memory", "persistent_workers", "mixed_precision", "validate"):
        if not isinstance(cfg[key], bool):
            raise ValueError(f"{key} deve essere true o false")
    for key in ("learning_rate", "temperature"):
        if not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"{key} deve essere positivo e finito")
