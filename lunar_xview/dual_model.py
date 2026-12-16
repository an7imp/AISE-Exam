"""Due encoder CNN indipendenti, con modello e stadi scelti per ciascuna vista."""

from copy import deepcopy

import timm
import torch
from torch import nn
from torch.nn import functional as F

from .config import MEAN, STD


ENCODER = "efficientnet_b0.ra_in1k"
STAGES = ("stem", "0", "1", "2", "3", "4", "5", "6", "head")


def parse_stages(value, available=STAGES):
    if isinstance(value, str):
        names = [name.strip() for name in value.split(",")]
    else:
        names = [str(name) for name in value]
    if names == ["all"]:
        return list(available)
    if names == ["none"] or names == []:
        return []
    if len(names) == 1 and names[0].startswith("last:"):
        count = names[0].removeprefix("last:")
        numbered = [name for name in available if name.isdigit()]
        if not count.isdigit() or not 0 <= int(count) <= len(numbered):
            raise ValueError(f"last:N richiede N fra 0 e {len(numbered)}")
        return numbered[-int(count):] + ["head"] if int(count) else []
    if len(set(names)) != len(names) or any(name not in available for name in names):
        raise ValueError(f"Stadi validi: {','.join(available)} oppure last:N, all o none")
    return [name for name in available if name in names]


def stage_modules(encoder):
    def modules(*names):
        return tuple(getattr(encoder, name) for name in names if hasattr(encoder, name))

    if all(hasattr(encoder, name) for name in ("conv_stem", "blocks", "conv_head")):
        return {"stem": modules("conv_stem", "bn1", "act1"),
                **{str(i): (block,) for i, block in enumerate(encoder.blocks)},
                "head": modules("conv_head", "bn2", "norm_head", "act2")}
    if all(hasattr(encoder, name) for name in ("conv1", "layer1", "layer2", "layer3", "layer4")):
        return {"stem": modules("conv1", "bn1", "act1", "maxpool"),
                **{str(i): (getattr(encoder, f"layer{i + 1}"),) for i in range(4)},
                "head": ()}  # ResNet non ha una testa encoder allenabile dopo layer4.
    raise ValueError("Famiglia encoder non supportata: usa EfficientNet, MobileNet o ResNet timm")


def build_branch(name, weights, pretrained):
    encoder = timm.create_model(name, pretrained=pretrained and weights is None, num_classes=0)
    params = encoder.pretrained_cfg
    if tuple(params["mean"]) != MEAN or tuple(params["std"]) != STD:
        raise ValueError(f"{name} richiede una normalizzazione diversa da quella del dataset")
    stage_modules(encoder)
    if pretrained and weights is not None:
        encoder.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    return encoder


def embedding_features(encoder):
    # MobileNet puo proiettare num_features in una testa piu larga prima del pooling finale.
    return getattr(encoder, "head_hidden_size", encoder.num_features)


class DualEncoderModel(nn.Module):
    def __init__(self, cfg, pretrained=True):
        super().__init__()
        self.aggregation = cfg["aggregation"]
        self.mixed_precision = cfg.get("mixed_precision", False)
        self.image_batch_size = cfg.get("image_batch_size", 32)
        if self.image_batch_size < 1:
            raise ValueError("image_batch_size deve essere positivo")
        pano_name = cfg.get("panorama_encoder", cfg.get("encoder", ENCODER))
        map_name = cfg.get("map_encoder", cfg.get("encoder", ENCODER))
        pano_weights, map_weights = cfg.get("panorama_weights"), cfg.get("map_weights")
        self.pano_encoder = build_branch(pano_name, pano_weights, pretrained)
        # Stessa inizializzazione, storage e gradienti completamente indipendenti.
        if pano_name == map_name and (not pretrained or pano_weights == map_weights):
            self.map_encoder = deepcopy(self.pano_encoder)
        else:
            self.map_encoder = build_branch(map_name, map_weights, pretrained)
        self.panorama_stages = parse_stages(cfg.get("panorama_stages", "last:1"),
                                            stage_modules(self.pano_encoder))
        self.map_stages = parse_stages(cfg.get("map_stages", "last:1"), stage_modules(self.map_encoder))
        for encoder, selected in ((self.pano_encoder, self.panorama_stages),
                                  (self.map_encoder, self.map_stages)):
            encoder.requires_grad_(False)
            for name in selected:
                for module in stage_modules(encoder)[name]:
                    module.requires_grad_(True)
        pano_features, map_features = embedding_features(self.pano_encoder), embedding_features(self.map_encoder)
        pano_dim = pano_features * cfg["sectors"] if self.aggregation == "concat" else pano_features
        self.pano_projection = nn.Linear(pano_dim, cfg["embedding_dim"])
        self.map_projection = nn.Linear(map_features, cfg["embedding_dim"])
        self.train(False)

    def train(self, mode=True):
        super().train(mode)
        for encoder, selected in ((self.pano_encoder, self.panorama_stages),
                                  (self.map_encoder, self.map_stages)):
            encoder.eval()
            for name in selected:
                for module in stage_modules(encoder)[name]:
                    module.train(mode)
            # Statistiche BN fisse anche negli stadi allenabili: batch piccoli e
            # mining/evaluation devono usare lo stesso comportamento. I parametri
            # affine di BN restano allenabili soltanto negli stadi selezionati.
            for module in encoder.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()
        return self

    def _features(self, encoder, images):
        use_amp = self.mixed_precision and images.is_cuda
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            features = torch.cat([encoder(part) for part in images.split(self.image_batch_size)])
        return features.float()

    def extract_features(self, images):
        """Interfaccia del validatore: questa funzione codifica sempre le mappe."""
        return self._features(self.map_encoder, images)

    def panorama_features(self, panorama):
        batch, sectors = panorama.shape[:2]
        features = self._features(self.pano_encoder, panorama.flatten(0, 1)).reshape(batch, sectors, -1)
        return features.flatten(1) if self.aggregation == "concat" else features.mean(1)

    def project_panorama(self, features):
        return F.normalize(self.pano_projection(features), dim=1)

    def project_map(self, features):
        return F.normalize(self.map_projection(features), dim=1)

    def encode_panorama(self, panorama):
        return self.project_panorama(self.panorama_features(panorama))

    def encode_map(self, images):
        return self.project_map(self.extract_features(images))

    def forward(self, panorama, maps):
        return self.encode_panorama(panorama), self.encode_map(maps)
