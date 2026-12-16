"""Grafici della validazione in coordinate lunari, con y crescente verso l'alto."""

from pathlib import Path

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter, ScalarFormatter

from .loss import cosine_matrix
from .plots import CYAN, GOLD, INK, RED, _overview, _square


def error_plots(folder, errors, oracle):
    fig = Figure(figsize=(9, 4.8), layout="constrained")
    ax = fig.subplots()
    ax.hist(errors, bins=60, color="#156575", edgecolor="white", log=True)
    for value, label, color in [(np.median(errors), "Mediana", "#cf501f"),
                                (np.mean(errors), "Media", INK)]:
        ax.axvline(value, label=f"{label}  {value:.1f} m", color=color, lw=2)
    ax.set(title=f"Errori di localizzazione su {len(errors)} panoramiche",
           xlabel="Errore (m)", ylabel="Numero di panoramiche (scala logaritmica)")
    ax.legend()
    fig.savefig(folder / "error_histogram.png", dpi=150)

    fig = Figure(figsize=(9, 4.8), layout="constrained")
    ax = fig.subplots()
    y = np.arange(1, len(errors) + 1) / len(errors)
    for values, label, color in [(errors, "Modello", "#156575"),
                                 (oracle, "Centro più vicino", "#cf501f")]:
        ax.step(np.r_[0, np.sort(values), max(100, errors.max() * 1.05)], np.r_[0, y, 1],
                where="post", label=label, color=color, lw=2)
    ax.set_xscale("symlog", linthresh=100)
    ticks = [0, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 20000]
    ax.set_xticks([x for x in ticks if x <= errors.max() * 1.1])
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set(title="Quota di panoramiche localizzate entro ciascuna distanza",
           xlabel="Distanza (m, scala logaritmica oltre 100 m)", ylabel="Quota cumulata",
           xlim=(0, max(100, errors.max() * 1.05)), ylim=(0, 1.03))
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")
    fig.savefig(folder / "error_cdf.png", dpi=150)


def markers(ax, truth, pred, size):
    ax.scatter(*truth.T, marker="o", s=size, color=CYAN, edgecolors=INK,
               linewidths=0.5, label="Rover", zorder=4)
    ax.scatter(*pred.T, marker="X", s=size * 1.5, color=RED, edgecolors="white",
               linewidths=0.6, label="Previsione", zorder=5)


def prediction_map(folder, grid, truth, pred):
    fig = Figure(figsize=(10, 8), layout="constrained")
    left, right = fig.subplots(1, 2, width_ratios=(1, 1.45))
    # Accanto alla mappa completa mostriamo un campione riproducibile, più leggibile.
    sample = np.random.default_rng(42).choice(len(truth), min(50, len(truth)), replace=False)
    for ax, ids, title, size in [(left, slice(None), "Mappa completa", 4),
                                 (right, sample, f"Zona di validazione · {len(sample)} esempi", 27)]:
        _overview(ax, grid.path, grid.g)
        segments = np.stack([truth[ids], pred[ids]], axis=1)
        ax.add_collection(LineCollection(segments, colors=GOLD, linewidths=0.8,
                                         alpha=0.25 if ax is left else 0.9))
        markers(ax, truth[ids], pred[ids], size)
        ax.set(title=title, xlabel="x (m)", ylabel="y (m)")
    right.set_ylim(max(grid.g.ymin, truth[:, 1].min() - grid.cfg["footprint_m"]), grid.g.ymax)
    right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    fig.savefig(folder / "predictions_map.png", dpi=150)


def area_examples(folder, grid, columns, truth, pred):
    # Un esempio reale per ciascun esito presente nello split.
    cell, patch = columns["correct_cell"], columns["correct_patch"]
    cases = [("Cella corretta", cell), ("Solo ritaglio corretto", patch & ~cell),
             ("Fuori dal ritaglio", ~patch)]
    cases = [(label, np.flatnonzero(mask)) for label, mask in cases if mask.any()]
    fig = Figure(figsize=(4.5 * len(cases), 5.2), layout="constrained")
    axes = fig.subplots(1, len(cases), squeeze=False)[0]
    side = grid.cfg["footprint_m"]
    for ax, (title, ids) in zip(axes, cases):
        i = ids[0]
        if not patch[i]:
            # Scegli un errore visibile alla scala del ritaglio.
            i = ids[np.abs(columns["error_m"][ids] - 0.75 * side).argmin()]
        x, y = pred[i]
        _overview(ax, grid.path, grid.g)
        _square(ax, pred[i], side, GOLD, lw=2)
        # I confini passano a metà strada fra i centri vicini.
        bounds = []
        for axis, coord, low, high in [(0, x, grid.g.xmin, grid.g.xmax),
                                       (1, y, grid.g.ymin, grid.g.ymax)]:
            centers = np.unique(grid.xy[:, axis])
            edges = np.r_[low, (centers[:-1] + centers[1:]) / 2, high]
            j = np.searchsorted(centers, coord)
            bounds.extend(edges[j:j+2])
        l, r, b, t = bounds
        ax.add_patch(Rectangle((l, b), r-l, t-b, fill=False, edgecolor="white", lw=1.5))
        markers(ax, truth[i], pred[i], 55)
        radius = max(side * 0.59, np.max(np.abs(truth[i] - pred[i])) * 1.12)
        ax.set(xlim=(x-radius, x+radius), ylim=(y-radius, y+radius), xlabel="x (m)",
               title=f"{title}\n{columns['panorama_id'][i]}  ·  {columns['error_m'][i]:.1f} m")
    axes[0].set_ylabel("y (m)")
    fig.suptitle("Cella e ritaglio del primo candidato", color=INK, fontsize=15)
    fig.supxlabel("Bianco = cella   •   Giallo = ritaglio   •   Punto azzurro = rover   •   Croce = previsione",
                  fontsize=10)
    fig.savefig(folder / "area_examples.png", dpi=150)


def heatmap(path, grid, values, truth, pred, error):
    fig = Figure(figsize=(10, 8), layout="constrained")
    left, right = fig.subplots(1, 2, width_ratios=(1, 1.45))
    shape = (grid.rows, grid.columns)
    x, y = grid.xy.T.reshape(2, *shape)
    side = grid.cfg["footprint_m"]
    for ax, title in [(left, "Similarità coseno"), (right, "Area selezionata")]:
        if ax is left:
            mesh = ax.pcolormesh(x, y, values.reshape(shape), shading="nearest", cmap="viridis")
            fig.colorbar(mesh, ax=ax, orientation="horizontal", pad=0.08)
        else:
            _overview(ax, grid.path, grid.g)
            radius = max(side * 0.75, np.abs(pred - truth).max() * 0.6 + side / 2)
            cx, cy = (pred + truth) / 2
            ax.set(xlim=(cx - radius, cx + radius), ylim=(cy - radius, cy + radius))
        _square(ax, pred, side, GOLD, lw=1.6)
        markers(ax, truth, pred, 65)
        ax.set(title=title, xlabel="x (m)", ylabel="y (m)", aspect="equal")
    right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    fig.suptitle(f"{path.name}   ·   errore {error:.1f} m   ·   quadrato giallo {side:g} m di lato",
                 color=INK, fontsize=14)
    fig.savefig(path, dpi=150)


def plot_validation(folder, grid, columns, panos, maps, panorama_id=None):
    truth = np.column_stack((columns["x_real"], columns["y_real"]))
    pred = np.column_stack((columns["x_pred"], columns["y_pred"]))
    errors = columns["error_m"]
    error_plots(folder, errors, columns["oracle_error_m"])
    prediction_map(folder, grid, truth, pred)
    area_examples(folder, grid, columns, truth, pred)

    # Tre esempi con errori vicini al 10°, 50° e 90° percentile.
    selected = [int(np.argmin(abs(errors - np.percentile(errors, p)))) for p in (10, 50, 90)]
    if panorama_id:
        selected.append(columns["panorama_id"].index(panorama_id))
    directory = folder / "heatmaps"
    directory.mkdir(exist_ok=True)
    for i in dict.fromkeys(selected):
        values = cosine_matrix(panos[i:i+1], maps)[0].cpu().numpy()
        name = Path(columns["panorama_id"][i]).name
        heatmap(directory / name, grid, values, truth[i], pred[i], errors[i])
