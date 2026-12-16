"""Coppie panoramica-ritaglio e suddivisione geografica del train."""

import csv
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from PIL import Image
from torch.utils.data import Dataset

from .config import load_config, to_tensor
from .grid import LunarMap, geometry


def load_panorama(path, cfg):
    """Dividi la panoramica in settori verticali come nella baseline ESA."""
    with Image.open(path) as source:
        image = source.convert("RGB")
    count = cfg["sectors"]
    size = (cfg["sector_width"], cfg["sector_height"])
    if count > image.width:
        raise ValueError("Il numero di settori supera la larghezza della panoramica")

    # Estrazione dei settori da sinistra a destra, ridimensionamento e normalizzazione RGB.
    sectors = []
    for i in range(count):
        left = round(i * image.width / count)
        right = round((i + 1) * image.width / count)
        sector = image.crop((left, 0, right, image.height))
        sectors.append(to_tensor(sector.resize(size, Image.Resampling.BILINEAR)))

    # Un unico tensore con dimensioni (settori, canali, altezza, larghezza).
    return torch.stack(sectors)


def load_labels(folder, g):
    """Associa ogni etichetta al nome esatto del PNG, estensione compresa."""
    # Indice dei file PNG per nome, così l'ordine dei file può differire da quello del CSV.
    files = list((folder / "panoramas").rglob("*.png"))
    lookup = {path.name: path for path in files}

    # Lettura delle coordinate in metri e controllo di duplicati e limiti della mappa.
    labels = {}
    with (folder / "labels.csv").open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            name = row["panorama_id"]
            x, y = float(row["x"]), float(row["y"])
            if name in labels or not (g.xmin <= x <= g.xmax and g.ymin <= y <= g.ymax):
                raise ValueError(f"Etichetta duplicata o coordinate non valide per {name}")
            labels[name] = {"panorama_id": name, "x": x, "y": y}

    # Controllo della corrispondenza uno a uno tra immagini ed etichette.
    if not labels or len(files) != len(lookup) or lookup.keys() != labels.keys():
        raise ValueError("I nomi dei PNG e gli ID del CSV devono corrispondere uno a uno")
    return lookup, labels


class RoverDataset(Dataset):
    """Senza split usa tutte le etichette. Con 'train' o 'val' usa gli ID salvati."""

    def __init__(self, cfg=None, split=None, panorama_only=False, augment=False):
        # Con RoverDataset('train') o RoverDataset('val') il primo argomento indica lo split.
        if isinstance(cfg, str):
            split, cfg = cfg, None
        self.cfg = cfg or load_config()
        self.panorama_only = panorama_only
        self.augment = augment
        if augment and (split != "train" or panorama_only):
            raise ValueError("Gli spostamenti richiedono le coppie dello split train")

        # Entrambi gli split usano la mappa di train, che ha le posizioni note.
        self.map = LunarMap(self.cfg, "train")
        self.g = self.map.g
        self.path = self.map.path
        folder = self.cfg["data_root"] / "train"
        self.lookup, labels = load_labels(folder, self.g)

        # L'impronta del CSV e i parametri permettono di riconoscere uno split obsoleto.
        self.split_path = self.cfg["output_dir"] / "splits.json"
        self.settings = {
            "labels_sha256": hashlib.sha256((folder / "labels.csv").read_bytes()).hexdigest(),
            "val_fraction": self.cfg["val_fraction"],
            "footprint_m": self.cfg["footprint_m"],
        }

        # Selezione di tutti gli esempi oppure dei soli ID salvati per lo split richiesto.
        self.ids = tuple(labels)
        if split is not None:
            if split not in ("train", "val"):
                raise ValueError("Split atteso: train o val")
            saved = json.loads(self.split_path.read_text(encoding="utf-8"))
            if saved["settings"] != self.settings:
                raise ValueError("Etichette o parametri cambiati. Rigenera splits.json")
            self.ids = tuple(saved[split])
            if augment:
                # Anche i quadrati decentrati che contengono un rover di val vanno protetti.
                side = self.cfg["footprint_m"]
                centers = geometry.axis_grid(self.g.ymin + self.g.gy / 2,
                                             self.g.ymax - self.g.gy / 2, self.cfg["stride_m"])
                first_val = min(y for y in centers if y >= saved["val_y_min"] - side / 2)
                # Un pixel di margine per gli arrotondamenti di LunarMap.crop.
                self.max_center_y = first_val - side - self.g.gy
                self.ids = tuple(name for name in self.ids if labels[name]["y"] <= self.max_center_y)
        self.rows = [labels[name] for name in self.ids]

    def __len__(self):
        return len(self.ids)

    def sample_center(self, x, y):
        """Estrae un nuovo centro a ogni lettura. PyTorch inizializza il seed dei worker."""
        prob = self.cfg["centered_probability"]
        offset = self.cfg["max_offset_m"]
        if offset == 0 or torch.rand(()).item() < prob:
            return x, y
        # Campioniamo solo nell'intervallo ammesso, senza accumulare centri sul bordo.
        left = max(x - offset, self.g.xmin)
        right = min(x + offset, self.g.xmax)
        bottom = max(y - offset, self.g.ymin)
        top = min(y + offset, self.max_center_y)
        u, v = torch.rand(2).tolist()
        return left + u * (right - left), bottom + v * (top - bottom)

    def __getitem__(self, index):
        # Preparazione di un esempio su richiesta, quando PyTorch accede a dataset[index].
        row = self.rows[index]
        x, y = row["x"], row["y"]
        panorama = load_panorama(self.lookup[row["panorama_id"]], self.cfg)

        if self.panorama_only:
            return panorama

        if self.augment:
            center = self.sample_center(x, y)
            crop = self.map.crop(*center)
            return panorama, crop, torch.tensor([x, y], dtype=torch.float64), torch.tensor(center, dtype=torch.float64)

        crop = self.map.crop(x, y)
        return panorama, crop, torch.tensor([x, y], dtype=torch.float32)

    def save_splits(self):
        """La fascia di separazione è larga quanto un ritaglio."""
        if len(self) != len(self.lookup):
            raise ValueError("Lo split richiede il dataset completo")

        # Split geografico lungo l'asse y secondo la regola ESA.
        # La validazione inizia a cut. La fascia gap separa i ritagli di train da quelli di validazione.
        train, val, gap, cut = geometry.split_records(
            self.rows, self.cfg["footprint_m"], self.cfg["val_fraction"]
        )

        # Raccolta degli ID dei tre gruppi e della soglia y per riprodurre lo split.
        result = {"settings": self.settings, "val_y_min": cut}
        for key, group in (("train", train), ("val", val), ("buffer", gap)):
            result[key] = [row["panorama_id"] for row in group]

        # Scrittura su file temporaneo per sostituire splits.json solo a salvataggio completato.
        folder = self.split_path.parent
        folder.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=folder, delete=False) as file:
            temporary = Path(file.name)
        try:
            temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            temporary.replace(self.split_path)
        finally:
            temporary.unlink(missing_ok=True)
        return result
