"""Coordinate in metri, ritagli e centri candidati."""

import json
from functools import cached_property
from importlib import import_module
from math import ceil, floor

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import pad

from .config import load_config, to_tensor

# Il nome della cartella ESA contiene trattini. Importiamo solo la geometria.
geometry = import_module("lunar-x-view-starter-kit.geometry")


class LunarMap:
    def __init__(self, cfg, part):
        if part not in ("train", "test"):
            raise ValueError("Mappa attesa: train o test")
        self.cfg = cfg

        # Lettura dei limiti in metri e delle dimensioni in pixel della mappa scelta.
        folder = cfg["data_root"] / part / "map"
        self.path = folder / "map.png"
        metadata = json.loads((folder / f"{part}_map_metadata.json").read_text())
        with Image.open(self.path) as source:
            self.g = geometry.Geometry(
                **metadata["bounds_metres"], width=source.width, height=source.height
            )
        self.g.validate()

    @cached_property
    def image(self):
        """Carica la mappa in memoria al primo ritaglio."""
        with Image.open(self.path) as source:
            return source.convert("RGB")

    def crop(self, x, y):
        """Ritaglio centrato in (x, y), anche se parte del quadrato esce dalla mappa."""
        # Conversione del quadrato centrato in (x, y) dai metri ai bordi in pixel.
        left, top, right, bottom = self.g.crop_box(x, y, self.cfg["footprint_m"])

        # Prendiamo i pixel disponibili e replichiamo i bordi dove manca terreno.
        x0, y0 = floor(left), floor(top)
        x1, y1 = ceil(right), ceil(bottom)
        width, height = self.image.size
        window = self.image.crop((max(x0, 0), max(y0, 0), min(x1, width), min(y1, height)))

        # Calcolo dei pixel mancanti a sinistra, in alto, a destra e in basso.
        margins = [max(-x0, 0), max(-y0, 0), max(x1 - width, 0), max(y1 - height, 0)]
        if any(margins):
            window = pad(window, margins, padding_mode="edge")

        # Recuperiamo i limiti frazionari per evitare di spostare il centro.
        box = (left - x0, top - y0, right - x0, bottom - y0)
        size = self.cfg["map_size"]
        return to_tensor(window.resize((size, size), Image.Resampling.BILINEAR, box=box))


class CandidateGrid(Dataset):
    """xy[i] contiene le coordinate del centro, grid[i] il relativo ritaglio."""

    def __init__(self, cfg=None, part="train"):
        # Con CandidateGrid('test') il primo argomento seleziona la mappa.
        if isinstance(cfg, str):
            part, cfg = cfg, None
        self.cfg = cfg or load_config()
        self.map = LunarMap(self.cfg, part)
        self.g = self.map.g
        self.path = self.map.path

        # Generazione dei centri in metri. ESA include anche i centri dei pixel estremi.
        self.xy = np.asarray(geometry.grid(self.g, self.cfg["stride_m"]))
        # ESA ordina i centri per y crescente, poi per x lungo ogni riga.
        self.columns = int(np.count_nonzero(self.xy[:, 1] == self.xy[0, 1]))
        self.rows = len(self.xy) // self.columns

    def __len__(self):
        return len(self.xy)

    def __getitem__(self, index):
        # Il ritaglio viene estratto solo quando si richiede grid[index].
        return self.map.crop(*self.xy[index])

    def nearest(self, x, y):
        # Distanza euclidea in metri da ogni centro e indice del candidato più vicino.
        distances = np.linalg.norm(self.xy - (x, y), axis=1)
        index = int(distances.argmin())
        return index, float(distances[index])
