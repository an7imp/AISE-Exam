"""Confronto fra tutte le panoramiche e tutti i ritagli del batch."""

import torch


def cosine_matrix(panorama, crops):
    # Le proiezioni di LunarModel restituiscono già vettori di norma uno.
    return panorama @ crops.T


def pair_masks(rover_xy, center_xy, footprint_m):
    """Riga i = rover i, colonna j = ritaglio j. I bordi sono inclusi."""
    delta = (rover_xy[:, None] - center_xy[None, :]).abs()
    positive = delta.amax(dim=2) <= footprint_m / 2
    # Per i negativi confrontiamo i due quadrati effettivamente estratti.
    separation = (center_xy[:, None] - center_xy[None, :]).abs()
    negative = (separation.amax(dim=2) >= footprint_m) & ~positive
    return positive, negative


def contrastive_loss(scores, positive, negative, temperature):
    """Supervised Contrastive Loss simmetrica con più positivi per riga."""
    logits = scores / temperature
    valid = positive | negative

    def one_direction(values, matches, allowed):
        # La coppia di partenza è sempre positiva, anche dopo lo spostamento.
        normalizer = torch.logsumexp(values.masked_fill(~allowed, -torch.inf), dim=1)
        mean_positive = values.masked_fill(~matches, 0).sum(1) / matches.sum(1)
        return (normalizer - mean_positive).mean()

    forward = one_direction(logits, positive, valid)
    backward = one_direction(logits.T, positive.T, valid.T)
    return (forward + backward) / 2
