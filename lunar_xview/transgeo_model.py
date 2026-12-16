"""Two ViT-S/16 branches for full-panorama cross-view retrieval."""

import timm
import torch
from torch import nn
from torch.nn import functional as F


BACKBONE = "deit_small_distilled_patch16_224"


def build_encoder(cfg, pretrained):
    encoder = timm.create_model(
        cfg.get("backbone", BACKBONE),
        pretrained=pretrained,
        num_classes=cfg["embedding_dim"],
        dynamic_img_size=True,
        drop_path_rate=cfg["drop_path"],
    )
    if cfg["gradient_checkpointing"]:
        checkpointing = getattr(encoder, "set_grad_checkpointing", None)
        if checkpointing is None:
            raise ValueError("Il backbone scelto non supporta gradient checkpointing")
        checkpointing(enable=True)
    return encoder


class TransGeoModel(nn.Module):
    def __init__(self, cfg, pretrained=None):
        super().__init__()
        if pretrained is None:
            pretrained = cfg["pretrained"]
        if not isinstance(pretrained, bool):
            raise ValueError("pretrained deve essere true o false")
        self.mixed_precision = cfg["mixed_precision"]
        self.image_batch_size = cfg["image_batch_size"]
        self.pano_encoder = build_encoder(cfg, pretrained)
        self.map_encoder = build_encoder(cfg, pretrained)
        self.panorama_trainable_blocks = cfg.get(
            "panorama_trainable_blocks", len(self.pano_encoder.blocks)
        )
        self.map_trainable_blocks = cfg.get(
            "map_trainable_blocks", len(self.map_encoder.blocks)
        )
        self._configure_encoder(self.pano_encoder, self.panorama_trainable_blocks)
        self._configure_encoder(self.map_encoder, self.map_trainable_blocks)

    @staticmethod
    def _configure_encoder(encoder, trainable_blocks):
        blocks = getattr(encoder, "blocks", None)
        if blocks is None or type(trainable_blocks) is not int:
            raise ValueError("Servono un DeiT con blocks e un conteggio intero di blocchi")
        if not 0 <= trainable_blocks <= len(blocks):
            raise ValueError(f"trainable_blocks deve essere fra 0 e {len(blocks)}")
        if not hasattr(encoder, "norm") or not hasattr(encoder, "head"):
            raise ValueError("Il backbone deve esporre norm e head DeiT")

        encoder.requires_grad_(False)
        if trainable_blocks == len(blocks):
            encoder.requires_grad_(True)
        elif trainable_blocks:
            for block in blocks[-trainable_blocks:]:
                block.requires_grad_(True)
            encoder.norm.requires_grad_(True)
        for name in ("head", "head_dist"):
            head = getattr(encoder, name, None)
            if isinstance(head, nn.Module):
                head.requires_grad_(True)

    def train(self, mode=True):
        super().train(mode)
        for encoder, trainable_blocks in (
            (self.pano_encoder, self.panorama_trainable_blocks),
            (self.map_encoder, self.map_trainable_blocks),
        ):
            if trainable_blocks == len(encoder.blocks):
                encoder.train(mode)
            else:
                encoder.eval()
                if trainable_blocks:
                    for block in encoder.blocks[-trainable_blocks:]:
                        block.train(mode)
                    encoder.norm.train(mode)
                encoder.head.train(mode)
                head_dist = getattr(encoder, "head_dist", None)
                if isinstance(head_dist, nn.Module):
                    head_dist.train(mode)
        return self

    def _features(self, encoder, images):
        use_amp = self.mixed_precision and images.is_cuda
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            features = torch.cat(
                [encoder(part) for part in images.split(self.image_batch_size)]
            )
        return features.float()

    def extract_features(self, images):
        return self._features(self.map_encoder, images)

    def panorama_features(self, panorama):
        return self._features(self.pano_encoder, panorama)

    def project_panorama(self, features):
        return F.normalize(features, dim=1)

    def project_map(self, features):
        return F.normalize(features, dim=1)

    def encode_panorama(self, panorama):
        return self.project_panorama(self.panorama_features(panorama))

    def encode_map(self, images):
        return self.project_map(self.extract_features(images))

    def forward(self, panorama, maps):
        return self.encode_panorama(panorama), self.encode_map(maps)
