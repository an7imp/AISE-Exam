"""Prepara le griglie e lo split, poi salva le due figure dell'esempio scelto."""

import argparse
from pathlib import Path

from .config import DEFAULT_CONFIG, load_config
from .dataset import RoverDataset
from .grid import CandidateGrid
from .plots import plot_example, plot_grid


def main():
    # Lettura dei parametri da terminale e caricamento della configurazione.
    parser = argparse.ArgumentParser(description="Preparazione dati ESA Lunar X-view")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--panorama-id", help="Nome esatto del PNG, inclusa l'estensione")
    args = parser.parse_args()
    cfg = load_config(args.config)

    # Scelta della panoramica tramite ID e lettura delle coordinate reali in metri.
    dataset = RoverDataset(cfg)
    name = args.panorama_id or dataset.ids[0]
    if name not in dataset.lookup:
        parser.error(f"ID assente dalle etichette: {name}")
    index = dataset.ids.index(name)
    row = dataset.rows[index]
    xy = row["x"], row["y"]

    # Split geografico del dataset e salvataggio degli ID di train, validazione e fascia esclusa.
    splits = dataset.save_splits()
    print(f"{len(dataset)} ID verificati. Train {len(splits['train'])}, "
          f"validazione {len(splits['val'])}, fascia esclusa {len(splits['buffer'])}")
    print(dataset.split_path)

    # Creazione delle griglie di train e test e conteggio dei centri candidati.
    train = CandidateGrid(cfg, "train")
    test = CandidateGrid(cfg, "test")
    for part, grid in (("train", train), ("test", test)):
        print(f"{part:5}  {grid.rows} righe x {grid.columns} colonne = {len(grid)} candidati")

    # Ricerca del centro più vicino alla posizione reale sulla mappa di train.
    #andiamo a cercare il centro più vicino alla posizione reale del rover sulla mappa di train
    nearest, distance = train.nearest(*xy) # asterisco serve per passare le due coordinate come argomenti separati
    cx, cy = train.xy[nearest]
    print(f"{name}  rover {xy} m, candidato ({cx:g}, {cy:g}) m, distanza {distance:.3f} m")

    # Salvataggio delle due figure con il nome della panoramica scelta.
    for suffix, figure in (("rover", plot_example(dataset, index)), ("griglia", plot_grid(train, xy))):
        path = cfg["output_dir"] / f"{Path(name).stem}_{suffix}.png"
        figure.savefig(path, dpi=160)
        print(path)
    return dataset, index, train, test


if __name__ == "__main__":
    main()
