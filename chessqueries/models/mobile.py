"""MobileNet feature maps feeding the shared ChessQueries decoder."""

from enum import StrEnum
import math

import timm
import torch
from torch import nn

from chessqueries.models.chessqueries_model import ChessQueriesModel, HeadType, OrientationMode


class MobileEncoder(StrEnum):
    MEDIUM = "mobilenetv4_conv_medium.e250_r384_in12k_ft_in1k"


def sine_position(height: int, width: int, dim: int) -> torch.Tensor:
    if min(height, width, dim) < 1 or dim % 4:
        raise ValueError("Positive spatial dimensions and a width divisible by four are required")
    y, x = torch.meshgrid(torch.arange(height) + 0.5, torch.arange(width) + 0.5, indexing="ij")
    scale = 10000 ** (torch.arange(dim // 4) / (dim // 4))
    py = y.flatten()[:, None] / height * (2 * math.pi) / scale
    px = x.flatten()[:, None] / width * (2 * math.pi) / scale
    return torch.cat((py.sin(), py.cos(), px.sin(), px.cos()), dim=-1)[None]


class MobileChessQueriesModel(ChessQueriesModel):
    def __init__(
        self, encoder_name: str = MobileEncoder.MEDIUM, *, pretrained: bool = False,
        decoder_width: int = 256,
        freeze_encoder: bool = False, decoder_layers: int = 4, nheads: int = 8,
        aux_heads: bool = False, drop_path_rate: float = 0.0,
        head_type: str = HeadType.QUERY, orientation_mode: str = OrientationMode.NONE,
    ) -> None:
        nn.Module.__init__(self)
        self.head_type = HeadType(head_type)
        self.orientation_mode = OrientationMode(orientation_mode)
        if (self.head_type is not HeadType.QUERY
                or self.orientation_mode != OrientationMode.NONE
                or decoder_width < 8 or decoder_width % 4 or decoder_width % nheads):
            raise ValueError("ChessQ Nano requires a board-only square-query decoder")
        self.encoder = timm.create_model(
            MobileEncoder(encoder_name).value, features_only=True, out_indices=(3, 4),
            pretrained=pretrained, drop_path_rate=drop_path_rate,
        )
        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            self.encoder.requires_grad_(False)
        self.memory_proj = nn.ModuleList(
            nn.Conv2d(channels, decoder_width, 1) for channels in self.encoder.feature_info.channels()
        )
        self.level_emb = nn.Embedding(2, decoder_width)
        self.initialize_heads(decoder_width, decoder_layers, nheads, aux_heads)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if self.freeze_encoder:
            self.encoder.eval()
            with torch.no_grad():
                features = self.encoder(x)
        else:
            features = self.encoder(x)
        memory = []
        for index, (feature, projection) in enumerate(zip(features, self.memory_proj, strict=True)):
            projected = projection(feature)
            position = sine_position(*projected.shape[-2:], projected.shape[1]).to(projected)
            memory.append(projected.flatten(2).transpose(1, 2) + position
                          + self.level_emb.weight[index].to(projected.dtype))
        return torch.cat(memory, dim=1)
