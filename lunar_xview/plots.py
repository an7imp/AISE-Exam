"""Figure in coordinate metriche, con asse y verso alto."""

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

from .config import MEAN, STD

INK = "#162e40"
GOLD = "#ffca41"
CYAN = "#60ebff"
RED = "#ff5366"


def _layout(title, subtitle, right_title, height):
    # Struttura comune alle figure, con la mappa a sinistra e il dettaglio a destra.
    fig = Figure(figsize=(11, height), facecolor="#f5f7fa")
    fig.text(0.06, 1 - 0.43 / height, title, size=19, weight="bold", color=INK)
    fig.text(0.06, 1 - 0.77 / height, subtitle, size=11, color="#395468")
    overview = fig.add_axes([0.06, 1 - 7.25 / height, 0.29, 5.85 / height])
    detail = fig.add_axes([0.39, 1 - 7.25 / height, 0.56, 5.85 / height])
    for ax, label in ((overview, "Mappa completa"), (detail, right_title)):
        ax.set_title(label, fontsize=11, weight="bold", loc="left", color=INK, pad=9)
        ax.set(xlabel="x (m)", ylabel="y (m)", facecolor=INK)
        ax.tick_params(labelsize=9, colors=INK)
        ax.ticklabel_format(style="plain", useOffset=False)
        ax.set_aspect("equal")
    return fig, overview, detail


def _overview(ax, path, g):
    # Riduzione della risoluzione per la visualizzazione mantenendo gli assi in metri.
    with Image.open(path) as source:
        source.thumbnail((1000, 1600))
        ax.imshow(source.convert("RGB"), origin="upper", extent=(g.xmin, g.xmax, g.ymin, g.ymax))
    ax.set_autoscale_on(False)


def _square(ax, xy, side, color, **kwargs):
    # Dal centro del ritaglio ricaviamo l'angolo inferiore sinistro richiesto da Matplotlib.
    corner = np.asarray(xy) - side / 2
    ax.add_patch(Rectangle(corner, side, side, fill=False, edgecolor=color, **kwargs))


def _rover(ax, xy):
    # Il contorno scuro rende visibile la croce del rover anche sul terreno chiaro.
    for color, width in ((INK, 4), (RED, 2.3)):
        ax.plot(*xy, marker="+", ms=13, mew=width, color=color, clip_on=False, zorder=6)


def plot_example(dataset, index):
    """Panoramica originale e ritaglio del dataset riconvertito in RGB."""
    row = dataset.rows[index]
    name = row["panorama_id"]
    x, y = row["x"], row["y"]
    side = dataset.cfg["footprint_m"]
    fig, overview, detail = _layout(
        f"Posizione del rover  ·  {name}",
        f"x = {x:.3f} m     y = {y:.3f} m",
        f"Ritaglio centrato sul rover  ·  {side:g} m di lato",
        9.65,
    )

    # Posizione reale del rover e contorno del ritaglio sulla mappa completa.
    _overview(overview, dataset.path, dataset.g)
    _square(overview, (x, y), side, GOLD, lw=1.6)
    _rover(overview, (x, y))

    # Conversione del tensore normalizzato in un'immagine RGB per il pannello di dettaglio.
    _, crop, _ = dataset[index]
    rgb = crop.permute(1, 2, 0) * crop.new_tensor(STD) + crop.new_tensor(MEAN)
    rgb = rgb.clamp(0, 1).numpy()
    half = side / 2
    detail.imshow(rgb, extent=(x - half, x + half, y - half, y + half), origin="upper")
    _rover(detail, (x, y))

    # Visualizzazione della panoramica originale a 360° sotto le due mappe.
    pano_ax = fig.add_axes([0.06, 0.034, 0.88, 0.116])
    with Image.open(dataset.lookup[name]) as source:
        source.thumbnail((2400, 600))
        pano_ax.imshow(source.convert("RGB"))
    pano_ax.set_title("Panoramica a 360°", fontsize=11, weight="bold", loc="left", color=INK)
    pano_ax.set_axis_off()
    return fig


def _neighbours(grid, index):
    """Preferisci vicini diagonali per distinguere tutti i lati dei quadrati."""
    # Conversione dell'indice in riga e colonna per cercare due vicini entro la griglia.
    row, col = divmod(index, grid.columns)
    neighbours = []
    for dr, dc in ((1, 1), (-1, -1), (-1, 1), (1, -1), (0, 1), (0, -1), (1, 0), (-1, 0)):
        if 0 <= row + dr < grid.rows and 0 <= col + dc < grid.columns:
            neighbours.append(grid.xy[(row + dr) * grid.columns + col + dc])
        if len(neighbours) == 2:
            break
    return neighbours


def _zoom(detail, grid, centre, radius):
    cx, cy = centre
    g = grid.g
    # Mostriamo solo il terreno disponibile entro i limiti della mappa.
    with Image.open(grid.path) as source:
        left, top, right, bottom = g.crop_box(cx, cy, 2 * radius)
        x0, y0 = max(0, int(left)), max(0, int(top))
        x1, y1 = min(g.width, int(np.ceil(right))), min(g.height, int(np.ceil(bottom)))

        # L'asse y cresce verso l'alto, mentre le righe dell'immagine crescono verso il basso.
        extent = (
            g.xmin + x0 * g.gx,
            g.xmin + x1 * g.gx,
            g.ymax - y1 * g.gy,
            g.ymax - y0 * g.gy,
        )
        detail.imshow(source.crop((x0, y0, x1, y1)).convert("RGB"), extent=extent, origin="upper")
    detail.set(xlim=(cx - radius, cx + radius), ylim=(cy - radius, cy + radius))

    # Selezione dei soli centri visibili nell'ingrandimento.
    local = grid.xy[np.max(np.abs(grid.xy - centre), axis=1) < radius]
    detail.scatter(*local.T, s=13, color=CYAN, edgecolors=INK, linewidths=0.5)


def plot_grid(grid, xy):
    """Griglia completa e tre ritagli sovrapposti vicino al rover."""
    index, distance = grid.nearest(*xy)
    centre = grid.xy[index]
    side, step = grid.cfg["footprint_m"], grid.cfg["stride_m"]
    fig, overview, detail = _layout(
        "Griglia dei candidati",
        f"Passo {step:g} m     •     Lato {side:g} m     •     Distanza minima {distance:.2f} m",
        f"Centro più vicino  ·  ({centre[0]:g}, {centre[1]:g}) m",
        8.55,
    )

    # Sovrapposizione di tutti i centri candidati alla mappa completa.
    _overview(overview, grid.path, grid.g)
    overview.scatter(*grid.xy.T, s=1.1, color=CYAN, linewidths=0, alpha=0.8)

    # Dettaglio dei ritagli sovrapposti. Il quadrato giallo indica il candidato più vicino.
    _zoom(detail, grid, centre, side * 0.59 + step)
    for point in _neighbours(grid, index):
        _square(detail, point, side, CYAN, ls="--", lw=1.7)
    _square(detail, centre, side, GOLD, lw=2.3)

    # Confronto fra il centro scelto e la posizione reale del rover in entrambi i pannelli.
    for ax in (overview, detail):
        ax.plot(*centre, marker="o", ms=12, mfc="none", mec=INK, mew=4, clip_on=False)
        ax.plot(*centre, marker="o", ms=12, mfc="none", mec=GOLD, mew=2.4, clip_on=False)
        _rover(ax, xy)
    handles = [
        Line2D([], [], marker="+", ls="", mew=2, ms=11, color=RED, label="Rover"),
        Line2D([], [], marker="o", mfc="none", color="#ba7a00", label="Centro più vicino e ritaglio"),
        Line2D([], [], marker=".", ls="--", color="#008294", label="Altri centri e ritagli vicini"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.025))
    return fig
