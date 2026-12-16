"""Un solo encoder congelato e due proiezioni allenabili."""

import timm
import torch
from torch import nn
from torch.nn import functional as F

from .config import MEAN, STD


def build_encoder(cfg, pretrained=True):
    name = cfg["encoder"]
    options = {}
    if name.startswith("vit_"):
        options["dynamic_img_size"] = True
        if "dinov3" in name:
            options["global_pool"] = "token"  # Usa il token CLS di DINOv3.

    encoder = timm.create_model(name, pretrained=pretrained, num_classes=0, **options)
    # Le immagini di RoverDataset sono già normalizzate. Nessun altro resize.
    params = encoder.pretrained_cfg
    if tuple(params["mean"]) != MEAN or tuple(params["std"]) != STD:
        raise ValueError(f"{name} richiede una normalizzazione RGB diversa")
    return encoder.requires_grad_(False).eval() # Congela i parametri dell'encoder e ritorna il modello in modalità eval, così non aggiorna le statistiche di batchnorm.


class LunarModel(nn.Module):
    def __init__(self, cfg, pretrained=True):
        super().__init__()
        self.encoder = build_encoder(cfg, pretrained)
        self.mixed_precision = cfg.get("mixed_precision", False)
        self.aggregation = cfg["aggregation"]
        features = self.encoder.num_features # Numero di feature restituite dall'encoder, ovvero la dimensione del vettore di embedding prima della proiezione finale.
        pano_dim = features * cfg["sectors"] if self.aggregation == "concat" else features
        self.pano_projection = nn.Linear(pano_dim, cfg["embedding_dim"])
        self.map_projection = nn.Linear(features, cfg["embedding_dim"])

    def train(self, mode=True):
        # Anche durante il training le statistiche dell'encoder devono restare fisse.
        super().train(mode)
        self.encoder.eval()
        return self

    def extract_features(self, images):
        # Solo l'encoder congelato usa la precisione mista su CUDA.
        use_amp = self.mixed_precision and images.is_cuda
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            features = self.encoder(images)
        return features.float()  # Proiezioni e loss rimangono in FP32.

    def panorama_features(self, panorama):
        batch, sectors = panorama.shape[:2]
        # (B, 8, 3, H, W) -> (B * 8, 3, H, W) -> (B, 8, features)
        embeddings = self.extract_features(panorama.flatten(0, 1)).reshape(batch, sectors, -1)
        if self.aggregation == "concat":
            features = embeddings.flatten(1)  # Mantiene l'ordine da sinistra a destra.
        else:
            features = embeddings.mean(dim=1)
        return features

    def project_panorama(self, features):
        return F.normalize(self.pano_projection(features), dim=1)

    def project_map(self, features):
        return F.normalize(self.map_projection(features), dim=1)

    def encode_panorama(self, panorama):
        return self.project_panorama(self.panorama_features(panorama))

    def encode_map(self, crop):
        return self.project_map(self.extract_features(crop))

    def forward(self, panorama, crop):
        return self.encode_panorama(panorama), self.encode_map(crop)
