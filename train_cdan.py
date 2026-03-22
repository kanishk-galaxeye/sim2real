import os 
import numpy as np 
import torch
import torch.optim as optim
import torch.nn as nn 
import torch.nn.functional as F
from itertools import cycle

from torchvision import transforms
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import confusion_matrix
import yaml
from torch.amp import autocast, GradScaler
from data_transform import LoadUint16TIff, customVal
from models.DANN import DANN
from models.CDAN import CDAN


exp_notes = """
**Goal:**
First implementation of CDAN. Best result from DAN - 69%, finetune on real labelled images  - 62%


**Note**
- Added unlabelled images into one label (not done previously)

**Hypothesis:**
< what do you expect? >

**Notes / observations (fill after run):**
< >
"""

# ── Paths ───────────────────────────────────────────────────────────────────
HYP_PATH    = "hyp.yaml"
WEIGHTS     = "QUASAR/mae512-169-0.0949.ckpt"

TRAIN_SIM   = "aug_train/sim"
TRAIN_REAL  = "aug_train/real"
TRAIN_UNLAB = "aug_train/unlabelled"

VAL_REAL    = "aug_val/real"

CLASS_NAMES = ['bomber', 'civilian', 'helicopter', 'transporter', "unknown"]


#_____________________________

def run_one_epoch(sim_loader, real_loader, unlab_loader,
                  model, optimizer, scaler,device, no_steps,
                  label_smoothing, training=True):
    """
    Combined train pass: sim + real (cycled) + unlab (cycled).
    cls loss/acc computed on labeled samples only (sim + real, ignoring unlab label=-1).
    d loss/acc computed on all samples.
    """
    cls_running_loss   = 0.0
    d_running_loss     = 0.0
    total_running_loss = 0.0
    correct_cls = correct_d = total_cls = total_d = 0
    all_pred, all_labels_out = [], []
    step = 0

    real_iter  = cycle(real_loader)
    unlab_iter = cycle(unlab_loader)

    for sim_pair, real_pair, unlab_pair in zip(sim_loader, real_iter, unlab_iter):

        if training:
            optimizer.zero_grad()

        images     = torch.cat([sim_pair[0],  real_pair[0],  unlab_pair[0]])
        cls_labels = torch.cat([sim_pair[1],  real_pair[1],  unlab_pair[1]])
        d_labels   = torch.cat([sim_pair[-1], real_pair[-1], unlab_pair[-1]])

        images, cls_labels, d_labels = (images.to(device),
                                        cls_labels.to(device),
                                        d_labels.to(device))
        with autocast("cuda"):

            cls_logits, d_logits = model(images)

            cls_loss_val = F.cross_entropy(cls_logits, cls_labels,
                                        ignore_index=-1,
                                        label_smoothing=label_smoothing)
            d_loss_val   = F.cross_entropy(d_logits, d_labels)

            p     = step / no_steps
            lamda = 2 / (1 + np.exp(-10 * p)) - 1
            loss  = cls_loss_val + lamda * d_loss_val

        if training:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        step += 1

        labeled_mask = cls_labels != -1
        n_labeled    = labeled_mask.sum().item()

        cls_running_loss   += cls_loss_val.item() * n_labeled
        d_running_loss     += d_loss_val.item()   * images.size(0)
        total_running_loss += loss.item()          * images.size(0)

        _, cls_predicted = torch.max(cls_logits, 1)
        _, d_predicted   = torch.max(d_logits,   1)

        correct_cls += (cls_predicted[labeled_mask] == cls_labels[labeled_mask]).sum().item()
        correct_d   += (d_predicted == d_labels).sum().item()
        total_cls   += n_labeled
        total_d     += d_labels.size(0)

        all_pred.append(cls_predicted[labeled_mask].cpu().numpy())
        all_labels_out.append(cls_labels[labeled_mask].cpu().numpy())

    all_pred       = np.concatenate(all_pred)
    all_labels_out = np.concatenate(all_labels_out)
    cm = confusion_matrix(all_labels_out, all_pred,
                          labels=list(range(len(CLASS_NAMES))))

    return {
        "cls_loss":   cls_running_loss   / max(total_cls, 1),
        "d_loss":     d_running_loss     / max(total_d,   1),
        "total_loss": total_running_loss / max(total_d,   1),
        "cls_acc":    100 * correct_cls  / max(total_cls, 1),
        "d_acc":      100 * correct_d    / max(total_d,   1),
        "cm":         cm,
    }


#________________________________________________________---


def run_val_epoch(real_loader, model, device, label_smoothing):
    """
    Validation on real labelled data only.
    Both cls and d metrics are computed on real images exclusively.
    """
    cls_running_loss = d_running_loss = 0.0
    correct_cls = correct_d = total_cls = 0
    all_pred, all_labels_out = [], []

    for images, cls_labels, d_labels in real_loader:
        images, cls_labels, d_labels = (images.to(device),
                                        cls_labels.to(device),
                                        d_labels.to(device))
        
        with autocast("cuda"):

            cls_logits, d_logits = model(images)

            cls_loss_val = F.cross_entropy(cls_logits, cls_labels,
                                        label_smoothing=label_smoothing)
            d_loss_val   = F.cross_entropy(d_logits, d_labels)

            _, cls_predicted = torch.max(cls_logits, 1)
            _, d_predicted   = torch.max(d_logits,   1)

        correct_cls      += (cls_predicted == cls_labels).sum().item()
        correct_d        += (d_predicted == d_labels).sum().item()
        total_cls        += cls_labels.size(0)
        cls_running_loss += cls_loss_val.item() * cls_labels.size(0)
        d_running_loss   += d_loss_val.item()   * cls_labels.size(0)

        all_pred.append(cls_predicted.cpu().numpy())
        all_labels_out.append(cls_labels.cpu().numpy())

    all_pred       = np.concatenate(all_pred)
    all_labels_out = np.concatenate(all_labels_out)
    cm = confusion_matrix(all_labels_out, all_pred,
                          labels=list(range(len(CLASS_NAMES))))

    return {
        "cls_loss": cls_running_loss / max(total_cls, 1),
        "cls_acc":  100 * correct_cls / max(total_cls, 1),
        "d_loss":   d_running_loss   / max(total_cls, 1),
        "d_acc":    100 * correct_d  / max(total_cls, 1),
        "cm":       cm,
    }



def main():
    # ── Config ────────────────────────────────────────────────────────────
    with open(HYP_PATH) as f:
        cfg = yaml.safe_load(f)

    cfg['learning_rate'] = float(cfg['learning_rate'])
    cfg['score_delta']   = float(cfg['score_delta'])

    learning_rate  = cfg['learning_rate']
    batch_size     = cfg['batch_size']
    num_classes    = cfg['num_classes']
    num_epochs     = cfg['num_epochs']
    label_smoothing = cfg['loss_label_smoothening']
    weight_decay   = cfg['loss_weight_decay']
    alpha          = cfg['ema_weight']
    w_acc          = cfg['val_acc_weight']
    w_loss         = cfg['vall_loss_weight']
    patience       = cfg['patience']
    warmup_epochs  = cfg['warmup_epochs']
    delta          = cfg['score_delta']

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Transforms ────────────────────────────────────────────────────────
    sim_transform = transforms.Compose([
        LoadUint16TIff(gamma=1, minp=2, maxp=98, img_size=128, rand_int=True,  clip=False),
        transforms.Normalize(mean=0.5, std=2),
    ])
    real_transform = transforms.Compose([
        LoadUint16TIff(gamma=1, minp=2, maxp=98, img_size=128, rand_int=False, clip=True),
        transforms.Normalize(mean=0.5, std=2),
    ])

    # ── Datasets & loaders ────────────────────────────────────────────────
    sim_dataset   = customVal(root_dir=TRAIN_SIM,   class_transform=sim_transform,  dom_label=0)
    real_dataset  = customVal(root_dir=TRAIN_REAL,  class_transform=real_transform)
    unlab_dataset = customVal(root_dir=TRAIN_UNLAB, class_transform=real_transform,
                              change_label=True, label=num_classes - 1)

    sim_loader   = DataLoader(sim_dataset,   batch_size=16, shuffle=True)
    real_loader  = DataLoader(real_dataset,  batch_size=8,  shuffle=True)
    unlab_loader = DataLoader(unlab_dataset, batch_size=8,  shuffle=True)

    val_real_dataset = customVal(root_dir=VAL_REAL, class_transform=real_transform)
    val_real_loader  = DataLoader(val_real_dataset, batch_size=16, shuffle=False)

    no_steps = np.ceil(len(sim_dataset.data.imgs) / 16)

    # ── Model & optimizer ─────────────────────────────────────────────────
    model = CDAN(ckpt_path=WEIGHTS, num_classes=num_classes, pretrain=False)
    model.to(device)

    optimizer = optim.AdamW(
        [{"params": model.head.parameters(),          "lr": learning_rate},
         {"params": model.discriminator.parameters(), "lr": learning_rate}],
        weight_decay=weight_decay,
    )

    # ── Logging ───────────────────────────────────────────────────────────
    checkpoint_name = f"CDAN_{num_epochs}ep_bs{batch_size}_lr{learning_rate}"
    checkpoint_dir  = "checkpoints_CDAN"
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, checkpoint_name)

    writer = SummaryWriter(f"CDAN_runs/{checkpoint_name}")
    writer.add_text("Experiment/notes", exp_notes, 0)
    scaler = GradScaler("cuda")
    # ── Training state ────────────────────────────────────────────────────
    best_score             = -1e9
    best_val_acc           = 0.0
    best_epoch             = 0
    ema_acc                = 0.0
    epochs_no_improve      = 0
    backbone_unfreeze_done = {1: False, 2: False}

    # ── Epoch loop ────────────────────────────────────────────────────────
    for epoch in range(num_epochs):

        # -- Gradual backbone unfreezing --
        if epoch == 8 and not backbone_unfreeze_done[1]:
            for p in model.mae.vit.blocks[-1].parameters(): p.requires_grad = True
            for p in model.mae.vit.norm.parameters():       p.requires_grad = True
            optimizer.add_param_group({"params": model.mae.vit.blocks[-1].parameters(), "lr": learning_rate / 10})
            optimizer.add_param_group({"params": model.mae.vit.norm.parameters(),        "lr": learning_rate})
            backbone_unfreeze_done[1] = True
            writer.add_text("Events/backbone", "Unfroze blocks[-1] + norm", epoch)
            print(f"[Epoch {epoch}] Unfroze blocks[-1] + norm")

        if epoch == 12 and not backbone_unfreeze_done[2]:
            for p in model.mae.vit.blocks[-2].parameters(): p.requires_grad = True
            optimizer.add_param_group({"params": model.mae.vit.blocks[-2].parameters(), "lr": learning_rate / 10})
            backbone_unfreeze_done[2] = True
            writer.add_text("Events/backbone", "Unfroze blocks[-2]", epoch)
            print(f"[Epoch {epoch}] Unfroze blocks[-2]")

        # -- Train --
        model.train()
        tr = run_one_epoch(sim_loader, real_loader, unlab_loader,
                           model, optimizer,scaler,  device, no_steps,
                           label_smoothing, training=True)

        writer.add_scalar("Train/cls_loss",   tr["cls_loss"],   epoch)
        writer.add_scalar("Train/d_loss",     tr["d_loss"],     epoch)
        writer.add_scalar("Train/total_loss", tr["total_loss"], epoch)
        writer.add_scalar("Train/cls_acc",    tr["cls_acc"],    epoch)
        writer.add_scalar("Train/d_acc",      tr["d_acc"],      epoch)

        # -- Validate --
        model.eval()
        with torch.no_grad():
            va = run_val_epoch(val_real_loader, model, device, label_smoothing)

        if epoch == 0:
            ema_acc = va["cls_acc"]
        else:
            ema_acc = alpha * va["cls_acc"] + (1 - alpha) * ema_acc

        score = w_acc * ema_acc - w_loss * va["cls_loss"]

        writer.add_scalar("Val/cls_loss", va["cls_loss"], epoch)
        writer.add_scalar("Val/cls_acc",  va["cls_acc"],  epoch)
        writer.add_scalar("Val/d_loss",   va["d_loss"],   epoch)
        writer.add_scalar("Val/d_acc",    va["d_acc"],    epoch)
        writer.add_scalar("Val/ema_acc",  ema_acc,        epoch)
        writer.add_scalar("Val/score",    score,          epoch)

        # -- Per-class TPR / FPR --
        cm       = va["cm"]
        total_cm = cm.sum()
        for i, name in enumerate(CLASS_NAMES):
            TP = cm[i, i]
            FN = cm[i, :].sum() - TP
            FP = cm[:, i].sum() - TP
            TN = total_cm - (TP + FN + FP)
            TPR = TP / (TP + FN) if (TP + FN) > 0 else 0.0
            FPR = FP / (FP + TN) if (FP + TN) > 0 else 0.0
            writer.add_scalar(f"TPR/{name}", TPR * 100, epoch)
            writer.add_scalar(f"FPR/{name}", FPR * 100, epoch)

        # -- Print --
        print(f"\nEpoch [{epoch+1}/{num_epochs}]")
        print(f"  Train | cls_loss: {tr['cls_loss']:.4f}  d_loss: {tr['d_loss']:.4f}  "
              f"cls_acc: {tr['cls_acc']:.2f}%  d_acc: {tr['d_acc']:.2f}%")
        print(f"  Val   | cls_loss: {va['cls_loss']:.4f}  d_loss: {va['d_loss']:.4f}  "
              f"cls_acc: {va['cls_acc']:.2f}%  d_acc: {va['d_acc']:.2f}%  "
              f"ema_acc: {ema_acc:.2f}%  score: {score:.4f}")
        for i, name in enumerate(CLASS_NAMES):
            TP = cm[i,i]; FN = cm[i,:].sum()-TP; FP = cm[:,i].sum()-TP; TN = total_cm-(TP+FN+FP)
            TPR = TP/(TP+FN) if (TP+FN)>0 else 0.0
            FPR = FP/(FP+TN) if (FP+TN)>0 else 0.0
            print(f"    {name:12s}  TPR={TPR:.3f}  FPR={FPR:.3f}")

        # -- Checkpoint & early stopping --
        if epoch >= warmup_epochs:
            if score > best_score + delta:
                best_score        = score
                best_val_acc      = va["cls_acc"]
                best_epoch        = epoch
                epochs_no_improve = 0
                torch.save(model.state_dict(), checkpoint_path)
                writer.add_text("Events/checkpoint",
                                f"Saved at epoch {epoch} — val_acc={best_val_acc:.2f}%  score={score:.4f}",
                                epoch)
                print(f"  [Saved] epoch={epoch}  val_acc={best_val_acc:.2f}%  score={score:.4f}")
            else:
                epochs_no_improve += 1

        if epochs_no_improve >= patience:
            writer.add_text("Events/training", f"Early stopped at epoch {epoch}", epoch)
            print(f"\nEarly stopping at epoch {epoch}")
            break

    # ── Final hparam log ──────────────────────────────────────────────────
    writer.add_hparams(
        {
            "lr":              learning_rate,
            "batch_size":      batch_size,
            "num_epochs":      num_epochs,
            "warmup_epochs":   warmup_epochs,
            "patience":        patience,
            "ema_weight":      alpha,
            "w_acc":           w_acc,
            "w_loss":          w_loss,
            "score_delta":     delta,
            "label_smoothing": label_smoothing,
            "weight_decay":    weight_decay,
        },
        {"hparam/best_val_acc": best_val_acc,
         "hparam/best_score":   best_score},
    )
    writer.close()
    print(f"\nTraining complete.  Best epoch: {best_epoch}  "
          f"best_val_acc: {best_val_acc:.2f}%  score: {best_score:.4f}")


if __name__ == "__main__":
    main()
