
import torch.nn as nn
from QUASAR.custom_backbone.vit_backbone import MAEViTBackbone
import torch.nn.functional as F
import torch 





class SupCon(nn.Module):
    def __init__(self, ckpt_path:str, num_classes:int=5):
        super().__init__()
        self.ckpt_path = ckpt_path
        self.num_classes = num_classes
        self.mae = MAEViTBackbone(self.ckpt_path)
        self.proj = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 512), nn.GELU(), nn.Linear(512, 128))
        self.head = nn.Sequential( nn.LayerNorm(768),nn.Linear(768, 256), nn.GELU(),nn.Dropout(0.3) ,nn.Linear(256,num_classes))
    
    def forward(self, x:torch.Tensor):
        y  = self.mae(x)
        zi = self.proj(y)
        logit = self.head(y)
        return F.normalize(zi, dim=1), logit
    

# loss function    
def class_mask(cls_labels):
    classes = cls_labels.unique()
    mask = torch.zeros(classes.size()[0], cls_labels.size()[0],device=cls_labels.device)
    for cls in range(cls_labels.unique().size(0)):
        mask[cls,:] = cls_labels == classes[cls]
    return mask   
def suploss(zi, labels,temp = 1):

    outer = (zi@zi.T )/temp#(batch, batch)
    diag_mask = torch.eye(zi.size(0), device=zi.device, dtype=torch.bool)
    # outer = torch.exp(outer) * (1 - diag_mask)  # zero diagonal without in-place op
    outer = outer.masked_fill(diag_mask, float('-inf'))
    outer = outer - outer.max(dim=1, keepdim=True).values  # log-sum-exp trick
    outer = torch.exp(outer)
    outer = outer.masked_fill(diag_mask, 0.0)
    positive_mask = (labels.unsqueeze(1) == labels.unsqueeze(0)).float()
    positive_mask.fill_diagonal_(0)
    pi = positive_mask.sum(1)
    positives  = outer*positive_mask # will keep only (zizj of +ve pairs)
    softmax_denom = outer.sum(1)
    softmax = (positives.T/softmax_denom).T
    log_mask = softmax != 0
    softmax = torch.where(log_mask, torch.log(softmax.clamp(min=1e-12)), torch.zeros_like(softmax))
    clr = softmax.sum(1)
    sup = clr / (pi + 1e-12)
    valid = pi > 0
    if not valid.any():
      return torch.tensor(0.0, device=zi.device)   
    return -sup[valid].mean()
  
def weighted_suploss(zi, labels, temp=1, weight_mask=None):
    outer = (zi@zi.T)/temp
    diag_mask = torch.eye(zi.size(0), device=zi.device, dtype=torch.bool)
    outer = outer.masked_fill(diag_mask, float('-inf'))
    outer = outer - outer.max(dim=1, keepdim=True).values
    outer = torch.exp(outer)
    outer = outer.masked_fill(diag_mask, 0.0)
    positive_mask = (labels.unsqueeze(1) == labels.unsqueeze(0)).float()
    positive_mask.fill_diagonal_(0)

    if weight_mask is not None:
        positive_mask = positive_mask * weight_mask  # weight the positive pairs

    pi = positive_mask.sum(1)          # sum of weights (was: count of positives)
    positives = outer * positive_mask
    softmax_denom = outer.sum(1)
    softmax = (positives.T / softmax_denom).T
    log_mask = softmax != 0
    softmax = torch.where(log_mask, torch.log(softmax.clamp(min=1e-12)), torch.zeros_like(softmax))
    clr = softmax.sum(1)
    sup = clr / (pi + 1e-12)
    valid = pi > 0
    if not valid.any():
        return torch.tensor(0.0, device=zi.device)
    return -sup[valid].mean()




def supcon_loss_grok(z, labels, temperature=0.07):
    z = z / z.norm(dim=1, keepdim=True)           # assume not yet normalized
    sim = torch.mm(z, z.t()) / temperature        # (B,B)

    # subtract max for numerical stability (before masking)
    sim = sim - sim.max(dim=1, keepdim=True)[0]

    exp_sim = torch.exp(sim)
    mask_diag = torch.eye(z.size(0), device=z.device, dtype=torch.bool)
    exp_sim = exp_sim.masked_fill(mask_diag, 0.0)   # or keep -inf → exp=0

    pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
    pos_mask = pos_mask - mask_diag.float()         # remove self
    pos_count = pos_mask.sum(1).clamp(min=1)        # avoid div by zero

    pos = exp_sim * pos_mask                        # zero out negatives
    pos_sum = pos.sum(1)

    denom = exp_sim.sum(1)                          # includes all except self

    log_prob = torch.log(pos_sum.clamp(min=1e-12) / denom.clamp(min=1e-12))
    loss_per_anchor = -log_prob                     # now negative

    # average only anchors that have positives
    valid = pos_count > 1                           # >1 because we removed self
    if not valid.any():
        return torch.tensor(0.0, device=z.device)

    # most common: mean over anchors, weighted equally
    return loss_per_anchor[valid].mean()