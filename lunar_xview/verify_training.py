"""Prova entrambi i tipi di aggregazione su due batch reali di train."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from .config import DEFAULT_CONFIG, load_config
from .dataset import RoverDataset
from .grid import CandidateGrid
from .loss import contrastive_loss, cosine_matrix, pair_masks
from .train import prepare_model, train
from .verify import check_example


def check_distances(cfg):
    # Il primo rover è sul bordo del secondo ritaglio. Il contrario non vale.
    xy = torch.tensor([[0., 0.], [6., 0.], [10., 0.]])
    centers = torch.tensor([[0., 0.], [5., 5.], [10., 0.]])
    pos, neg = pair_masks(xy, centers, 10)
    assert pos.tolist() == [[True, True, False], [False, True, True], [False, True, True]]
    assert neg.tolist() == [[False, False, True], [False, False, False], [True, False, False]]
    scores = torch.tensor([[.4, .1, .2], [.9, .3, .1], [.2, .5, .3]], requires_grad=True)
    loss = contrastive_loss(scores, pos, neg, cfg["temperature"])
    # Calcolo esplicito, riga per riga e colonna per colonna.
    terms = []
    for axis in (0, 1):
        probs = (scores / cfg["temperature"]).masked_fill(~(pos | neg), -torch.inf).log_softmax(axis)
        terms.append(-(probs.masked_fill(~pos, 0).sum(axis) / pos.sum(axis)).mean())
    torch.testing.assert_close(loss, (terms[0] + terms[1]) / 2)
    loss.backward()
    assert torch.isfinite(scores.grad).all() and scores.grad[1, 0] == 0
    print("OK maschere asimmetriche, loss bidirezionale e gradiente delle coppie ignorate")


def check_crops(dataset):
    cfg = dataset.cfg
    torch.manual_seed(cfg["seed"])
    xy = torch.tensor([(r["x"], r["y"]) for r in dataset.rows], dtype=torch.float64)
    centers = torch.tensor([dataset.sample_center(r["x"], r["y"]) for r in dataset.rows],
                           dtype=torch.float64)
    assert (centers - xy).abs().max() <= cfg["max_offset_m"]
    assert centers[:, 1].max() <= dataset.max_center_y
    # Confrontiamo i bordi in pixel, compreso l'arrotondamento del ritaglio.
    val = RoverDataset(cfg, split="val", panorama_only=True)
    assert set(dataset.ids).isdisjoint(val.ids)
    grid = CandidateGrid(cfg)
    side = cfg["footprint_m"]
    first_y = min(r["y"] for r in val.rows)
    first_center = min(y for _, y in grid.xy if y + side / 2 >= first_y)
    train_top = math.floor(grid.g.crop_box(0, dataset.max_center_y, side)[1])
    val_bottom = math.ceil(grid.g.crop_box(0, first_center, side)[3])
    assert train_top >= val_bottom
    _, crop, rover, center = dataset[0]
    torch.testing.assert_close(rover, xy[0])
    torch.testing.assert_close(crop, dataset.map.crop(*center.tolist()))
    print(f"{len(dataset)} rover | ritagli centrati {(centers == xy).all(1).float().mean():.2%}")


def check_run(dataset, cfg):
    model = prepare_model(cfg)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    inputs = []
    features = []

    # Osserviamo i tensori che attraversano davvero l'encoder condiviso.
    def record_encoder(module, args, output):
        assert not module.training and not output.requires_grad
        assert torch.is_autocast_enabled("cuda") == (cfg["mixed_precision"] and args[0].is_cuda)
        inputs.append(tuple(args[0].shape))
        features.append(output.float())

    @torch.no_grad()
    def check_embedding(module, args, output):
        pano, crop = args
        q, m = output
        b, s = len(pano), cfg["sectors"]
        h, w, size = cfg["sector_height"], cfg["sector_width"], cfg["map_size"]
        assert tuple(pano.shape) == (b, s, 3, h, w)
        assert inputs[-2:] == [(b * s, 3, h, w), (b, 3, size, size)]
        assert q.dtype == m.dtype == torch.float32
        assert q.shape == m.shape == (b, cfg["embedding_dim"])
        sectors = features[0].reshape(b, s, module.encoder.num_features)
        if cfg["aggregation"] == "concat":
            expected = torch.cat(sectors.unbind(dim=1), dim=1)
        else:
            expected = sectors.mean(dim=1)
        torch.testing.assert_close(q, F.normalize(module.pano_projection(expected), dim=1))
        torch.testing.assert_close(m, F.normalize(module.map_projection(features[1]), dim=1))
        scores = cosine_matrix(q, m)
        assert scores.shape == (b, b)
        torch.testing.assert_close(scores, F.cosine_similarity(q[:, None], m[None, :], dim=2))
        if len(inputs) == 2:
            print(f"Ingressi encoder {inputs} | aggregazione {tuple(expected.shape)}")
            print(f"Embedding {tuple(q.shape)}, {tuple(m.shape)} | coseno {tuple(scores.shape)}")
        features.clear()

    model.encoder.register_forward_hook(record_encoder)
    model.register_forward_hook(check_embedding)
    folder = train(model, dataset, cfg, max_batches=2)
    assert len(inputs) == 4
    for name, p in model.named_parameters():
        if name.startswith("encoder."):
            assert not p.requires_grad and p.grad is None and torch.equal(p, before[name])
        elif name.endswith(".weight"):
            change = (p.detach() - before[name]).abs().max().item()
            assert 0 < change < float("inf")
            print(f"{name} | variazione massima {change:.8f}")

    checkpoint = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert checkpoint["config"] == json.loads((folder / "config.json").read_text(encoding="utf-8"))
    model.load_state_dict(checkpoint["model"])
    print("OK encoder congelato, proiezioni aggiornate e checkpoint ricaricato")


def main():
    parser = argparse.ArgumentParser(description="Verifica training ESA Lunar X-view")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    cfg = load_config(parser.parse_args().config)
    check_example(RoverDataset(cfg, split="train"), 0)
    dataset = RoverDataset(cfg, split="train", augment=True)
    check_crops(dataset)
    check_distances(cfg)
    for aggregation in ("concat", "mean"):
        print(f"Verifica {cfg['encoder']} con {aggregation}", flush=True)
        check_run(dataset, dict(cfg, aggregation=aggregation, epochs=1, validate=False, patience=0))


if __name__ == "__main__":
    main()
