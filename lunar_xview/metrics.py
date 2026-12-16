"""Metriche di localizzazione. Le distanze sono in metri e i tassi tra 0 e 1."""

import numpy as np


THRESHOLDS = (50, 100, 250, 500, 1000)
TOP_K = (1, 3, 5, 10)
RECALL_RADIUS = 100


def localization_metrics(rows, grid, indices):
    """Ogni riga di indices contiene i candidati ordinati per similarità decrescente."""
    truth = np.array([(row["x"], row["y"]) for row in rows])
    centers = grid.xy[indices]
    delta = np.abs(centers - truth[:, None, :])
    distances = np.linalg.norm(delta, axis=2)
    errors = distances[:, 0]

    # Il centro più vicino definisce la cella, anche sul bordo irregolare della griglia.
    nearest, oracle = zip(*(grid.nearest(x, y) for x, y in truth))
    correct = indices[:, 0] == nearest
    # Il ritaglio è quadrato. Ogni asse deve rispettare il limite, estremi inclusi.
    inside = delta.max(axis=2) <= grid.cfg["footprint_m"] / 2

    metrics = {
        "n": len(rows),
        "candidates": len(grid),
        "stride_m": grid.cfg["stride_m"],
        "footprint_m": grid.cfg["footprint_m"],
        "mean_m": float(errors.mean()),
        "median_m": float(np.median(errors)),
        "percentiles_m": {str(p): float(np.percentile(errors, p)) for p in (75, 90, 95, 99)},
        "grid_oracle_mean_m": float(np.mean(oracle)),
        "grid_oracle_max_m": float(np.max(oracle)),
        "grid_accuracy": float(correct.mean()),
        "success_rates": {f"within_{r}m": float((errors <= r).mean()) for r in THRESHOLDS},
        "patch_accuracy": {},
        "retrieval_recall": {},
    }
    columns = {
        "panorama_id": [row["panorama_id"] for row in rows],
        "x_real": truth[:, 0], "y_real": truth[:, 1],
        "x_pred": centers[:, 0, 0], "y_pred": centers[:, 0, 1],
        "error_m": errors, "oracle_error_m": oracle,
        "real_index": nearest, "predicted_index": indices[:, 0],
        "correct_cell": correct, "correct_patch": inside[:, 0],
    }
    for k in TOP_K:
        if k > indices.shape[1]:
            continue
        hit = inside[:, :k].any(axis=1)
        recall = (distances[:, :k] <= RECALL_RADIUS).any(axis=1)
        metrics["patch_accuracy"][f"@{k}"] = float(hit.mean())
        metrics["retrieval_recall"][f"R@{k}_within_{RECALL_RADIUS}m"] = float(recall.mean())
        if k > 1:
            columns[f"correct_patch_top{k}"] = hit
        columns[f"recall_top{k}_{RECALL_RADIUS}m"] = recall
    return metrics, columns


def print_metrics(metrics, label="Validazione"):
    print(f"{label} su {metrics['n']} panoramiche e {metrics['candidates']} candidati")
    print(f"Errore medio {metrics['mean_m']:.2f} m | mediana {metrics['median_m']:.2f} m | "
          f"P90 {metrics['percentiles_m']['90']:.2f} m")
    print(f"Errore minimo della griglia, media {metrics['grid_oracle_mean_m']:.2f} m "
          f"e massimo {metrics['grid_oracle_max_m']:.2f} m")
    print(f"Grid Accuracy    {metrics['grid_accuracy']:.2%}")
    for key, value in metrics["patch_accuracy"].items():
        print(f"Patch Accuracy{key:<4} {value:.2%}")
    for key, value in metrics["success_rates"].items():
        print(f"Accuracy entro {key.split('_')[1]:>5}  {value:.2%}")
    for key, value in metrics["retrieval_recall"].items():
        print(f"{key:20}  {value:.2%}")
