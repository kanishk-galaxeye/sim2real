import os
import datetime
import numpy as np
from collections import Counter
import torch
import torch.optim as optim
import torch.nn.functional as F
from itertools import cycle

import matplotlib.pyplot as plt
from torchvision import transforms
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import confusion_matrix
import yaml
from torch.amp import autocast, GradScaler
from data_transform import LoadUint16TIff, customVal
from models.SUPCON import SupCon, suploss, weighted_suploss


def log_confusion_matrix(writer, cm_array, class_names, epoch, tag="CM/val"):
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(cm_array, interpolation='nearest', cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)
    ticks = range(len(class_names))
    ax.set_xticks(ticks);  ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.set_yticklabels(class_names)
    thresh = cm_array.max() / 2
    for i in range(cm_array.shape[0]):
        for j in range(cm_array.shape[1]):
            ax.text(j, i, str(cm_array[i, j]), ha='center', va='center',
                    color='white' if cm_array[i, j] > thresh else 'black')
    ax.set_ylabel('True label')
    ax.set_xlabel('Predicted label')
    fig.tight_layout()
    writer.add_figure(tag, fig, epoch)
    plt.close(fig)



exp_notes = """
**Goal:**
Unfreezing last 2 blocks
no unlabel data
**Note**
- Added unlabelled images into one label
- Backbone is unfreezed.
- kept the validation stochastic
**Hypothesis:**
- It should give one prototype embedding for each class. Classifcation would be done based on the closest 
distance between the target and these prototype embeddings 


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





def run_one_epoch( real_loader,unlab_loader,sim_loader,
                  model, temp, optimizer, scaler, device,
                  label_smoothing, lamda, training=True):
    """
    Combined train pass: sim + real (cycled) + unlab (cycled).
    total_loss = supcon_loss + lamda * ce_loss
    Unknown class (label=num_classes-1) included in both losses and accuracy.
    """
    total = 0
    running_total_loss  = 0.0
    running_supcon_loss = 0.0
    running_ce_loss     = 0.0
    correct_cls = total_cls = 0

    real_iter  = cycle(real_loader)
    unlab_iter = cycle(unlab_loader)

    for real_pair, unlab_pair, sim_pair in zip(real_iter, unlab_iter, sim_loader):

        if training:
            optimizer.zero_grad()

        # images     = torch.cat([sim_pair[0], real_pair[0]])
        # cls_labels = torch.cat([sim_pair[1], real_pair[1]])
        images = torch.cat([real_pair[0], unlab_pair[0], sim_pair[0]])
        cls_labels = torch.cat([real_pair[1], unlab_pair[1], sim_pair[1]])
        dom_labels = torch.cat([real_pair[-1], unlab_pair[-1], sim_pair[-1]])
        images, cls_labels, dom_labels = images.to(device), cls_labels.to(device), dom_labels.to(device)

        with autocast("cuda"):
            embeddings, logits = model(images)
            sup_loss = suploss(embeddings, cls_labels, temp)
            cls_loss = F.cross_entropy(logits, cls_labels, ignore_index=-1, label_smoothing=label_smoothing)
            loss     = sup_loss + lamda * cls_loss

        if training:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        _, preds    = torch.max(logits, 1)
        correct_cls += (preds == cls_labels).sum().item()
        total_cls   += cls_labels.size(0)

        total               += images.size(0)
        running_total_loss  += loss.item()     * images.size(0)
        running_supcon_loss += sup_loss.item() * images.size(0)
        running_ce_loss     += cls_loss.item() * images.size(0)

    n = max(total, 1)
    return {
        "loss":        running_total_loss  / n,
        "supcon_loss": running_supcon_loss / n,
        "ce_loss":     running_ce_loss     / n,
        "cls_acc":     100 * correct_cls   / max(total_cls, 1),
    }

def run_weighted_epoch(sim_loader, real_loader,unlab_loader, model, temp, optimizer, 
                       scaler, device, label_smoothing, lamda, training=True):
    total = 0 
    running_total_loss = 0.0
    running_supcon_loss = 0.0
    running_ce_loss = 0.0
    correct_cls = total_cls = 0
    real_iter = cycle(real_loader)
    unlab_iter = cycle(unlab_loader)
    for sim_pair, real_pair, unlab_pair in zip(sim_loader, real_iter, unlab_iter): #, unlab_iter
        if training:
            optimizer.zero_grad()
        images = torch.cat([sim_pair[0], real_pair[0],unlab_pair[0] ])#, 
        cls_labels = torch.cat([sim_pair[1], real_pair[1], unlab_pair[1]]) # 
        domain_labels = torch.cat([sim_pair[-1], real_pair[-1]]) # , unlab_pair[-1]
        images, cls_labels, domain_labels = images.to(device), cls_labels.to(device), domain_labels.to(device)
        n = cls_labels.size(0)

        # # --- domain weight ---
        w_rr, w_rs, w_ss = 0.8, 1.0, 0
        d = domain_labels
        rr = (d.unsqueeze(1) == 1) & (d.unsqueeze(0) == 1)   # real-real
        ss = (d.unsqueeze(1) == 0) & (d.unsqueeze(0) == 0)   # sim-sim
        domain_w = torch.full((n, n), w_rs, device=device)   # default: mixed
        domain_w[rr] = w_rr
        domain_w[ss] = w_ss
        # class_w = torch.tensor([1.0, 1.0, 1.0, 2.0, 1.0], device=device)
  # bomber=1x, civilian=2x, helicopter=1x, transporter=2x, unknown=1x
        # anchor_w = class_w[cls_labels].unsqueeze(1).expand(n, n)

        # weight_mask = domain_w * anchor_w
        with autocast("cuda"):
            embeddings, logits = model(images)
            sup_loss = weighted_suploss(embeddings, cls_labels, temp, domain_w)
            cls_loss = F.cross_entropy(logits, cls_labels, ignore_index=-1, label_smoothing=label_smoothing)

            # With domain weighting (reduction='none' → per-sample → weight → average):                                                                                                                                                                             
            # ce_domain_w = torch.where(domain_labels == 1, 1.5, 1.0).to(device)                                                                                                                                                                                    
            # cls_loss = F.cross_entropy(logits, cls_labels, ignore_index=-1,                                                                                                                                                                                         
            #                             label_smoothing=label_smoothing, reduction='none')  # shape: (N,)                                                                                                                                                            
            # cls_loss = (cls_loss * ce_domain_w).mean()  
                        
            
            
            loss     = sup_loss + lamda * cls_loss

        if training:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        _, preds    = torch.max(logits, 1)
        correct_cls += (preds == cls_labels).sum().item()
        total_cls   += cls_labels.size(0)

        total               += images.size(0)
        running_total_loss  += loss.item()     * images.size(0)
        running_supcon_loss += sup_loss.item() * images.size(0)
        running_ce_loss     += cls_loss.item() * images.size(0)

    n = max(total, 1)
    return {
        "loss":        running_total_loss  / n,
        "supcon_loss": running_supcon_loss / n,
        "ce_loss":     running_ce_loss     / n,
        "cls_acc":     100 * correct_cls   / max(total_cls, 1),
    }
  
    

def run_val_epoch(real_loader, temperature, model, device, label_smoothing, lamda, stop=None):
    """
    Validation on real labelled data only.
    Returns supcon loss, CE loss, accuracy, confusion matrix, and embeddings.
    `stop` limits number of batches (used for quick sim embedding snapshots).
    """
    supcon_running_loss = 0.0
    ce_running_loss     = 0.0
    correct_cls = total_cls = 0
    running_total_loss = 0
    all_emb, all_lbl, all_pred = [], [], []

    for step, (images, cls_labels, _) in enumerate(real_loader):
        images, cls_labels = images.to(device), cls_labels.to(device)

        with autocast("cuda"):
            embeddings, logits = model(images)
            sc_loss            = suploss(embeddings, cls_labels, temperature)
            ce_loss            = F.cross_entropy(logits, cls_labels, label_smoothing=label_smoothing)
            _, predictions     = torch.max(logits, 1)
            loss = sc_loss + lamda*ce_loss
        all_emb.append(embeddings.cpu())
        all_lbl.append(cls_labels.cpu().numpy())
        all_pred.append(predictions.cpu().numpy())

        correct_cls         += (predictions == cls_labels).sum().item()
        total_cls           += cls_labels.size(0)
        supcon_running_loss += sc_loss.item() * images.size(0)
        ce_running_loss     += ce_loss.item() * images.size(0)
        running_total_loss  += loss.item()    * images.size(0) 
        if stop is not None and step + 1 >= stop:
            break

    all_lbl  = np.concatenate(all_lbl)
    all_pred = np.concatenate(all_pred)
    cm       = confusion_matrix(all_lbl, all_pred, labels=list(range(len(CLASS_NAMES))))
    print("Prediction distribution:", np.bincount(all_pred, minlength=len(CLASS_NAMES)))                                                                                                                                                                     
    print("True label distribution:", np.bincount(all_lbl, minlength=len(CLASS_NAMES)))  
    return {
        "embeddings":  all_emb,
        "loss": running_total_loss/max(total_cls, 1),
        "supcon_loss": supcon_running_loss / max(total_cls, 1),
        "ce_loss":     ce_running_loss     / max(total_cls, 1),
        "cls_acc":     100 * correct_cls   / max(total_cls, 1),
        "cls_labels":  all_lbl.tolist(),
        "cm":          cm,
    }

          

 

# collect embeddings from val set every 10 epochs

def main():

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
    temp           = cfg['temperature']
    lamda          = cfg['lamda']
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


    # ── Logging ───────────────────────────────────────────────────────────
    ts1 = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_name = f"nonegative_supcon_temp{temp}_bs{batch_size}_lr{learning_rate}"
    checkpoint_dir  = "Nonegative_supcon_21March_weights"
    os.makedirs(checkpoint_dir, exist_ok=True)

    writer = SummaryWriter(f"supcon_runs/{checkpoint_name}_{ts1}")
    writer.add_text("Experiment/notes", exp_notes, 0)
    scaler = GradScaler("cuda")


    # ── Transforms ────────────────────────────────────────────────────────
    sim_transform = transforms.Compose([
        LoadUint16TIff(gamma=1, minp=2, maxp=98, img_size=128, rand_int=True,  clip=False),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.Normalize(mean=0.5, std=2),
    ])
    real_transform = transforms.Compose([
        LoadUint16TIff(gamma=1, minp=2, maxp=98, img_size=128, rand_int=True, clip=True),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.Normalize(mean=0.5, std=2),
    ])
    val_transform = transforms.Compose([
        LoadUint16TIff(gamma=1, minp=2, maxp=98, img_size=128, rand_int=False, clip=True),
        transforms.Normalize(mean=0.5, std=2),
    ])
    # from torch.utils.data import WeightedRandomSampler
    # ── Datasets & loaders ────────────────────────────────────────────────
    sim_dataset   = customVal(root_dir=TRAIN_SIM,   class_transform=sim_transform,  dom_label=0)
    real_dataset  = customVal(root_dir=TRAIN_REAL,  class_transform=real_transform)
    unlab_dataset = customVal(root_dir=TRAIN_UNLAB, class_transform=real_transform,
                              change_label=True, label=num_classes - 1)
    # labels = [real_dataset[i][1] for i in range(len(real_dataset))]
    # class_counts = torch.bincount(torch.tensor(labels))
    # class_weights = 1.0 / class_counts.float()
    # sample_weights = class_weights[torch.tensor(labels)]
    # sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
    sim_loader   = DataLoader(sim_dataset,   batch_size=32, shuffle=True)
    real_loader  = DataLoader(real_dataset,  batch_size=32,  shuffle=True)
    unlab_loader = DataLoader(unlab_dataset, batch_size=32,  shuffle=True)

    val_real_dataset = customVal(root_dir=VAL_REAL, class_transform=real_transform)
    val_real_loader  = DataLoader(val_real_dataset, batch_size=64, shuffle=True)

   

    # ── Model & optimizer ─────────────────────────────────────────────────
    model = SupCon(ckpt_path=WEIGHTS, num_classes=num_classes)
    model.to(device)
    optimizer = optim.AdamW(
        [{"params": model.proj.parameters(), "lr": learning_rate},
         {"params": model.head.parameters(), "lr": learning_rate}],
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=1e-6
    )

 
    # ── Training state ────────────────────────────────────────────────────

    best_epoch             = 0
    # best_val_loss          = float('inf')
    best_val_acc           = 0.0
    # ema_loss               = 0.0
    epochs_no_improve      = 0
    backbone_unfreeze_done = {1: False, 2: False,3:False}
    
    # ── Epoch loop ────────────────────────────────────────────────────────
    for epoch in range(num_epochs):

        # -- Gradual backbone unfreezing --
        if epoch == 12 and not backbone_unfreeze_done[1]:
            for p in model.mae.vit.blocks[-1].parameters(): p.requires_grad = True
            for p in model.mae.vit.norm.parameters():       p.requires_grad = True
            optimizer.add_param_group({"params": model.mae.vit.blocks[-1].parameters(), "lr": learning_rate/10})
            optimizer.add_param_group({"params": model.mae.vit.norm.parameters(),        "lr": learning_rate/10})
            backbone_unfreeze_done[1] = True
            writer.add_text("Events/backbone", "Unfroze blocks[-1] + norm", epoch)
            print(f"[Epoch {epoch}] Unfroze blocks[-1] + norm")

        if epoch == 16 and not backbone_unfreeze_done[2]:
            for p in model.mae.vit.blocks[-2].parameters(): p.requires_grad = True

            optimizer.add_param_group({"params": model.mae.vit.blocks[-2].parameters(), "lr": learning_rate/50})
            backbone_unfreeze_done[2] = True
            writer.add_text("Events/backbone", "Unfroze blocks[-2]", epoch)
            print(f"[Epoch {epoch}] Unfroze blocks[-2]")
        # if epoch == 24 and not backbone_unfreeze_done[3]:
        #     for p in model.mae.vit.blocks[-3].parameters(): p.requires_grad = True

        #     optimizer.add_param_group({"params": model.mae.vit.blocks[-3].parameters(), "lr": learning_rate})
        #     backbone_unfreeze_done[3] = True
        #     writer.add_text("Events/backbone", "Unfroze blocks[-3]", epoch)
        #     print(f"[Epoch {epoch}] Unfroze blocks[-3]")

        # -- Train --
        model.train()
        tr = run_one_epoch( real_loader,unlab_loader,sim_loader, 
                           model, temp, optimizer, scaler, device,
                           label_smoothing, lamda, training=True)
        # tr = run_weighted_epoch(sim_loader, real_loader, 
        #     model, temp, optimizer, scaler, device, label_smoothing, lamda, training=True)
        # -- Validate --
        model.eval()
        with torch.no_grad():
            va = run_val_epoch(val_real_loader, temp, model, device, label_smoothing, lamda)
            cls_acc = va['cls_acc']
        if epoch % 10 == 0:
            all_lbl = [CLASS_NAMES[l] for l in va['cls_labels']]
            print(f"[Projector] Logging {torch.cat(va['embeddings']).shape[0]} val embeddings")
            print(f"[Projector] Label counts: {Counter(all_lbl)}")
            writer.add_embedding(torch.cat(va['embeddings']), metadata=all_lbl,
                                 global_step=epoch, tag=f"val_ep{epoch}")
            torch.cuda.empty_cache()

            # with torch.no_grad():
            #     sim = run_val_epoch(val_real_loader, temp, model, device, label_smoothing, lamda, stop=5)
            # sim_labels = [CLASS_NAMES[l] for l in sim['cls_labels']]
            # writer.add_embedding(torch.cat(sim['embeddings']), metadata=sim_labels,
            #                      global_step=epoch, tag=f"sim_ep{epoch}")
            # torch.cuda.empty_cache()
        # -- EMA on val loss --
        # if epoch == 0:
        #     ema_loss = va["loss"]
        # else:
        #     ema_loss = alpha * va["loss"] + (1 - alpha) * ema_loss

        # -- TensorBoard: train --
        writer.add_scalar("Train/loss",        tr["loss"],        epoch)
        writer.add_scalar("Train/supcon_loss", tr["supcon_loss"], epoch)
        writer.add_scalar("Train/ce_loss",     tr["ce_loss"],     epoch)
        writer.add_scalar("Train/cls_acc",     tr["cls_acc"],     epoch)

        # -- TensorBoard: val --
        writer.add_scalar("Val/loss",        va["loss"],        epoch)
        writer.add_scalar("Val/supcon_loss", va["supcon_loss"], epoch)
        writer.add_scalar("Val/ce_loss",     va["ce_loss"],     epoch)
        writer.add_scalar("Val/cls_acc",     va["cls_acc"],     epoch)
        # writer.add_scalar("Val/ema_loss",    ema_loss,          epoch)

        # -- TPR / FPR per class from confusion matrix --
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

        # -- Confusion matrix image --
        log_confusion_matrix(writer, cm, CLASS_NAMES, epoch, tag="CM/val")

        # -- Print --
        print(f"\nEpoch [{epoch+1}/{num_epochs}]")
        print(f"  Train | loss: {tr['loss']:.4f}  supcon: {tr['supcon_loss']:.4f}  "
              f"ce: {tr['ce_loss']:.4f}  acc: {tr['cls_acc']:.2f}%")
        print(f"  Val   | loss: {va['loss']:.4f}  supcon: {va['supcon_loss']:.4f}  "
              f"ce: {va['ce_loss']:.4f}  acc: {va['cls_acc']:.2f}%")
        for i, name in enumerate(CLASS_NAMES):
            TP = cm[i, i]; FN = cm[i, :].sum() - TP
            FP = cm[:, i].sum() - TP; TN = total_cm - (TP + FN + FP)
            TPR = TP / (TP + FN) if (TP + FN) > 0 else 0.0
            FPR = FP / (FP + TN) if (FP + TN) > 0 else 0.0
            print(f"    {name:12s}  TPR={TPR:.3f}  FPR={FPR:.3f}")
     
        scheduler.step()
        writer.add_scalar("Train/lr", scheduler.get_last_lr()[0], epoch)

        # -- Checkpoint & early stopping --
        if epoch >= warmup_epochs:
            if cls_acc > best_val_acc+ delta:
                best_epoch        = epoch
                best_val_acc      = cls_acc
                epochs_no_improve = 0
                # ts       = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                ckpt_name = os.path.join(checkpoint_dir, f"{checkpoint_name}_epoch_{epoch}_{ts1}_acc{best_val_acc:.2f}.pt")
                torch.save(model.state_dict(), ckpt_name)
                writer.add_text("Events/checkpoint",
                                f"Saved at epoch {epoch} — val_loss={best_val_acc:.4f}",
                                epoch)
                print(f"  [Saved] {ckpt_name}")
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
        {"hparam/best_val_acc": best_val_acc},
    )
    writer.close()
    print(f"\nTraining complete.  Best epoch: {best_epoch}  "
          f"best_val_acc: {best_val_acc:.2f}%")


if __name__ == "__main__":
    main()