import torch
import torch.nn as nn
from QUASAR.custom_backbone.vit_backbone import MAEViTBackbone


class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lm):
        ctx.lm = lm
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lm * grad_output, None


class DANN(nn.Module):
    def __init__(self, ckpt_path: str, num_classes: int = 5, pretrain: bool = True):
        super().__init__()
        self.mae        = MAEViTBackbone(ckpt_path)
        self.num_classes = num_classes
        self.pretrain   = pretrain
        self.head = nn.Sequential(
            nn.LayerNorm(768), nn.Linear(768, 512), nn.GELU(),
            nn.Dropout(0.2),   nn.Linear(512, num_classes),
        )
        self.discriminator = nn.Sequential(
            nn.LayerNorm(768), nn.Linear(768, 512), nn.GELU(),
            nn.Dropout(0.2),   nn.Linear(512, 2),
        )

    def forward(self, x: torch.Tensor):
        v_y = self.mae(x)
        if self.pretrain:
            return self.head(v_y)
        d_y = GRL.apply(v_y, 1.0)
        return self.head(v_y), self.discriminator(d_y)
