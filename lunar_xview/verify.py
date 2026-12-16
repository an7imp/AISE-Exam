"""Run from the project root with python -m lunar_xview.verify."""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .config import DEFAULT_CONFIG, STARTER, load_config
from .dataset import RoverDataset
from .grid import CandidateGrid
from .plots import plot_example, plot_grid

# baseline.py importa geometry e validate_submission dalla cartella dello starter.
sys.path.insert(0, str(STARTER))
try:
    import baseline as esa
finally:
    sys.path.pop(0)


def check_example(dataset, index):
    # Verifica della corrispondenza tra nome del file, etichetta e coordinate restituite.
    name = dataset.ids[index]
    row = dataset.rows[index]
    sectors, crop, xy = dataset[index]
    expected = (row["x"], row["y"])
    if dataset.lookup[name].name != name or row["panorama_id"] != name:
        raise ValueError(f"ID mismatch for {name}")
    torch.testing.assert_close(xy, torch.tensor(expected, dtype=torch.float32))

    # La baseline accetta solo settori quadrati. Controlliamo i rettangoli
    # sul PNG originale usando la normalizzazione di riferimento ESA.
    cfg = dataset.cfg
    count = cfg["sectors"]
    size = (cfg["sector_width"], cfg["sector_height"])
    with Image.open(dataset.lookup[name]) as source:
        image = source.convert("RGB")
    assert sectors.shape == (count, 3, size[1], size[0])
    borders = [round(i * image.width / count) for i in range(count + 1)]
    for i, (left, right) in enumerate(zip(borders, borders[1:])):
        sector = image.crop((left, 0, right, image.height))
        reference = esa.tensor(sector.resize(size, Image.Resampling.BILINEAR))
        torch.testing.assert_close(sectors[i], reference)
    torch.testing.assert_close(crop, esa.patch(dataset.map.image, dataset.g, *expected, cfg))

    # Conversione da metri a pixel e ritorno per controllare che la posizione coincida.
    pixel = dataset.g.pixel(*expected)
    np.testing.assert_allclose(dataset.g.xy(*pixel), expected, atol=1e-8, rtol=0)
    print(f"OK  {name}  (x, y) = {expected} m")
    return expected


def check_corner(grid):
    """Check the top-left candidate, including the replicated upper-left margin."""
    # Il primo centro dell'ultima riga della griglia corrisponde al pixel in alto a sinistra.
    index = (grid.rows - 1) * grid.columns
    g, cfg = grid.g, grid.cfg
    x, y = grid.xy[index]
    np.testing.assert_allclose((x, y), (g.xmin + g.gx / 2, g.ymax - g.gy / 2))
    np.testing.assert_allclose(g.pixel(x, y), (0, 0), atol=1e-8)

    # Controllo del centro del ritaglio e della lunghezza dei lati in metri.
    left, top, right, bottom = g.crop_box(x, y, cfg["footprint_m"])
    np.testing.assert_allclose(((left + right) / 2, (top + bottom) / 2), (0.5, 0.5))
    np.testing.assert_allclose(
        ((right - left) * g.gx, (bottom - top) * g.gy), cfg["footprint_m"]
    )
    crop = grid[index]
    size = cfg["map_size"]
    if tuple(crop.shape) != (3, size, size):
        raise ValueError("Unexpected corner crop size")
    # Controllo che la zona riempita replichi il pixel originale dell'angolo.
    if left < -1 and top < -1 and size >= 8:
        corner = esa.tensor(grid.map.image.crop((0, 0, 1, 1)))
        margin = crop[:, :size // 4, :size // 4]
        torch.testing.assert_close(margin, corner.expand_as(margin))


def main():
    # Lettura della configurazione e dell'ID della panoramica da terminale.
    parser = argparse.ArgumentParser(description="Verifica dati ESA Lunar X-view")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--panorama-id", help="Nome esatto del PNG, inclusa l'estensione")
    args = parser.parse_args()
    cfg = load_config(args.config)
    dataset = RoverDataset(cfg)
    name = args.panorama_id or dataset.ids[0]
    if name not in dataset.lookup:
        parser.error(f"ID assente dalle etichette: {name}")

    # Ricerca dell'indice della panoramica selezionata a partire dal nome del file.
    selected = dataset.ids.index(name)

    # Split del dataset e salvataggio degli ID di train, validazione e buffer.
    # Il buffer esclude una fascia di terreno per evitare sovrapposizioni tra i ritagli dei due gruppi.
    splits = dataset.save_splits()
    print(f"{len(dataset)} ID verificati. Train {len(splits['train'])}, "
          f"validazione {len(splits['val'])}, fascia esclusa {len(splits['buffer'])}")
    print(dataset.split_path)

    # Verifica dell'esempio scelto e di un esempio per ciascuno split ricaricato.
    xy = check_example(dataset, selected)
    for part in ("train", "val"):
        subset = RoverDataset(cfg, split=part)
        if list(subset.ids) != splits[part]:
            raise ValueError(f"Saved IDs differ for {part}")
        check_example(subset, len(subset) // 2)

    # Controllo delle dimensioni della griglia e dei ritagli al bordo su entrambe le mappe.
    train = CandidateGrid(cfg, "train")
    for part, grid in (("train", train), ("test", CandidateGrid(cfg, "test"))):
        check_corner(grid)
        print(f"{part:5}  {grid.rows} righe x {grid.columns} colonne = "
              f"{len(grid)} candidati. OK centro e bordo in alto a sinistra")

    # Verifica della distanza minima con un secondo calcolo su tutti i candidati.
    nearest, distance = train.nearest(*xy)
    cx, cy = train.xy[nearest]
    expected = min(math.dist(xy, point) for point in train.xy)
    np.testing.assert_allclose(distance, expected)
    print(f"{name}  candidato train ({cx:g}, {cy:g}) m, distanza {distance:.3f} m")

    # Salvataggio delle figure del rover e della griglia in formato PNG.
    for suffix, figure in (
        ("rover", plot_example(dataset, selected)),
        ("griglia", plot_grid(train, xy)),
    ):
        path = cfg["output_dir"] / f"{Path(name).stem}_{suffix}.png"
        figure.savefig(path, dpi=160)
        print(path)


if __name__ == "__main__":
    main()
