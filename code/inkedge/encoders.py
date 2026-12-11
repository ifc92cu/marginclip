from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor, nn


class BiopsyTokens:
    def __init__(self, location: Path, maximum_length: int = 48) -> None:
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(str(location), local_files_only=True)
        self.maximum_length = maximum_length
        if self.tokenizer.pad_token_id != 0:
            raise ValueError("The biomedical tokenizer must use zero padding")

    def encode(self, sentence: str) -> list[int]:
        return list(self.tokenizer.encode(sentence, truncation=True, max_length=self.maximum_length))


class BiomedicalSentences(nn.Module):
    def __init__(self, location: Path) -> None:
        super().__init__()
        from transformers import AutoModel

        self.bert = AutoModel.from_pretrained(str(location), local_files_only=True)
        if self.bert.config.hidden_size != 768:
            raise ValueError("Table S4 specifies 768-dimensional sentences")
        self.requires_grad_(False)

    def forward(self, tokens: Tensor, attention: Tensor) -> Tensor:
        self.bert.eval()
        with torch.no_grad():
            result = self.bert(input_ids=tokens, attention_mask=attention)
            return cast(Tensor, result.last_hidden_state[:, 0])


def uni_architecture() -> nn.Module:
    import timm
    from timm.layers.mlp import SwiGLUPacked

    model = timm.create_model(
        "vit_giant_patch14_224",
        pretrained=False,
        img_size=224,
        patch_size=14,
        depth=24,
        num_heads=24,
        init_values=1e-5,
        embed_dim=1536,
        mlp_ratio=2.66667 * 2,
        num_classes=0,
        no_embed_class=True,
        mlp_layer=SwiGLUPacked,
        act_layer=nn.SiLU,
        reg_tokens=8,
        dynamic_img_size=True,
    )
    return model


def uni_tiles(location: Path, frozen: bool) -> nn.Module:
    model = uni_architecture()
    weights: Any = torch.load(location, map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    model.requires_grad_(False)
    if not frozen:
        for block in list(cast(nn.Sequential, model.blocks).children())[-8:]:
            block.requires_grad_(True)
    return model


def convolutional_tiles() -> nn.Module:
    from torchvision.models import resnet50

    encoder = resnet50(weights=None)
    encoder.fc = nn.Identity()
    return cast(nn.Module, encoder)
