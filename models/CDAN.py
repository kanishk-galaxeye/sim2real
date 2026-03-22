import torch 
import torch.nn as nn
from QUASAR.custom_backbone.vit_backbone import MAEViTBackbone
import torch.nn.functional as F

class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lm):
        ctx.lm =lm
        return x.view_as(x)
    
    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lm *grad_output, None
    

class CDAN(nn.Module):
    def __init__(self, ckpt_path:str, num_classes: int =5, pretrain: bool =True):
        super().__init__()
        self.mae = MAEViTBackbone(ckpt_path)
        self.num_classes = num_classes
        self.pretrain = pretrain
        self.head = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 512),
                                  nn.GELU(), nn.Dropout(0.2), nn.Linear(512, self.num_classes))
        self.discriminator = nn.Sequential(nn.LayerNorm(768*self.num_classes), nn.Linear(self.num_classes*768,768 ),
                                           nn.Linear(768, 512), nn.GELU(), nn.Dropout(0.2),
                                           nn.Linear(512, 2))
        

    def forward(self, x:torch.Tensor):
        feat = self.mae(x)
        if self.pretrain:
            return self.head(feat)
        cls_logit = self.head(feat)
        cls_softmax = F.softmax(cls_logit, dim = 1) 
        outer  = cls_softmax.unsqueeze(-1)*feat.unsqueeze(1) #final (B, cls, emb) feat shape (B,1, emb) ,cls - [B, cls, 1]
        outer = outer.view(outer.size(0), -1)
        outer = GRL.apply(outer, 1.0)
        domain_logit = self.discriminator(outer)
        return cls_logit , domain_logit