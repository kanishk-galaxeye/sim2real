"""
create_embeddings.py
--------------------
Compute per-class prototype embeddings from real labelled (+ unlabelled)
data using one of four methods:

  1. mean            – plain L2-normalised mean (baseline)
  2. confidence      – weighted by the model's softmax confidence for
                       the correct class
  3. soft_assignment – iterative cosine-similarity re-weighting
                       (1-2 rounds of soft k-means)
  4. medoid          – the actual embedding with highest avg similarity
                       to all others in the class

Flags:
  --tta              average embeddings over 4 flip variants per image
                     (original, hflip, vflip, hflip+vflip) before
                     adding to the class pool
  --unlab_dir        path to unlabelled (background) data — used to
                     build the unknown-class prototype
  --conf_threshold   exclude embeddings below this max-softmax confidence
                     (removes mixed-cluster samples)

Usage:
  python create_embeddings.py \
      --weights  best_supcon_weight/checkpoint.pt \
      --data_dir aug_train/real \
      --unlab_dir aug_train/unlabelled \
      --method   medoid \
      --tta \
      --conf_threshold 0.6 \
      --out      prototypes.pt \
      --evaluate
"""

import os
import argparse
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torchvision import transforms
from torch.utils.data import DataLoader

from data_transform import LoadUint16TIff, customVal
from models.SUPCON import SupCon

MAE_WEIGHTS = "QUASAR/mae512-169-0.0949.ckpt"
CLASS_NAMES = ["bomber", "civilian", "helicopter", "transporter", "unknown"]


# ── Model ─────────────────────────────────────────────────────────────────────

def load_model(weights_path: str, num_classes: int, device: str) -> SupCon:
    model = SupCon(MAE_WEIGHTS, num_classes)
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


# ── TTA helper ────────────────────────────────────────────────────────────────

def tta_embeddings(model, images, device):
    """
    For a batch of images (B, C, H, W), compute embeddings for all 4
    deterministic flip variants and return their mean.

    Variants: original | hflip | vflip | hflip+vflip
    Returns: (B, 128) L2-normalised mean embedding
    """
    views = [
        images,
        TF.hflip(images),
        TF.vflip(images),
        TF.hflip(TF.vflip(images)),
    ]
    embs = []
    for v in views:
        e, _ = model(v.to(device))     # (B, 128) already L2-normed
        embs.append(e.cpu())
    # stack → (4, B, 128), mean over views → (B, 128), re-normalise
    mean_emb = torch.stack(embs).mean(0)
    return F.normalize(mean_emb, dim=1)


# ── Embedding collection ──────────────────────────────────────────────────────

def collect_embeddings(model, data_dirs, unlab_dirs, num_classes,
                       device, use_tta=False, conf_threshold=0.0):
    """
    Collect embeddings per class from labelled dirs + unknown from unlab_dirs.

    Returns:
        emb_store  : dict {class_idx: Tensor(N, 128)}
        conf_store : dict {class_idx: Tensor(N,)}
    """
    val_transform = transforms.Compose([
        LoadUint16TIff(gamma=1, minp=2, maxp=98, img_size=128,
                       rand_int=False, clip=True),
        transforms.Normalize(mean=0.5, std=2),
    ])

    unknown_cls = num_classes - 1
    emb_store   = {i: [] for i in range(num_classes)}
    conf_store  = {i: [] for i in range(num_classes)}

    model.eval()
    with torch.no_grad():

        # ── labelled real data (known classes) ────────────────────────────
        for root_dir in data_dirs:
            dataset = customVal(root_dir=root_dir, class_transform=val_transform)
            loader  = DataLoader(dataset, batch_size=32, shuffle=False,
                                 num_workers=4)
            for images, labels, _ in loader:
                if use_tta:
                    emb = tta_embeddings(model, images, device)
                    _, logits = model(images.to(device))
                else:
                    images = images.to(device)
                    emb, logits = model(images)
                    emb = emb.cpu()

                probs = torch.softmax(logits.cpu(), dim=1)

                for e, l, p in zip(emb, labels, probs):
                    cls      = l.item()
                    max_conf = p.max().item()
                    if cls < unknown_cls and max_conf >= conf_threshold:
                        emb_store[cls].append(e)
                        conf_store[cls].append(p[cls].item())

        # ── unlabelled data (unknown / background class) ───────────────────
        for root_dir in unlab_dirs:
            dataset = customVal(root_dir=root_dir, class_transform=val_transform,
                                change_label=True, label=unknown_cls)
            loader  = DataLoader(dataset, batch_size=32, shuffle=False,
                                 num_workers=4)
            for images, labels, _ in loader:
                if use_tta:
                    emb = tta_embeddings(model, images, device)
                    _, logits = model(images.to(device))
                else:
                    images = images.to(device)
                    emb, logits = model(images)
                    emb = emb.cpu()

                probs = torch.softmax(logits.cpu(), dim=1)

                for e, l, p in zip(emb, labels, probs):
                    emb_store[unknown_cls].append(e)
                    conf_store[unknown_cls].append(p[unknown_cls].item())

    # stack lists → tensors, skip empty classes
    embeddings_per_class  = {i: torch.stack(emb_store[i])
                              for i in emb_store if emb_store[i]}
    confidences_per_class = {i: torch.tensor(conf_store[i])
                              for i in conf_store if conf_store[i]}

    print(f"\n  {'Class':<14} {'N':>5}  {'mean conf':>9}  {'TTA'}")
    for i, embs in sorted(embeddings_per_class.items()):
        name = CLASS_NAMES[i] if i < len(CLASS_NAMES) else str(i)
        conf = confidences_per_class[i].mean().item()
        print(f"  {name:<14} {embs.shape[0]:>5}  {conf:>9.3f}  {use_tta}")

    return embeddings_per_class, confidences_per_class


# ── Cosine similarity matrix ───────────────────────────────────────────────────

def print_similarity_matrix(embeddings_per_class, class_names):
    """
    Prints a num_classes × num_classes cosine similarity matrix.

    Diagonal   (i == j) : mean pairwise cosine similarity within class i
                          → cluster tightness (higher = tighter cluster)
    Off-diagonal (i != j): mean cosine similarity between all embeddings
                          of class i and all embeddings of class j
                          → class separation (lower = better separated)
    """
    sorted_cls = sorted(embeddings_per_class.keys())
    n          = len(sorted_cls)
    matrix     = torch.zeros(n, n)

    for row, ci in enumerate(sorted_cls):
        ei = embeddings_per_class[ci]          # (Ni, 128)
        for col, cj in enumerate(sorted_cls):
            ej = embeddings_per_class[cj]      # (Nj, 128)
            sim = ei @ ej.T                    # (Ni, Nj)
            if ci == cj:
                # intra-class: exclude self-similarity (diagonal of sim block)
                mask = ~torch.eye(sim.shape[0], dtype=torch.bool)
                matrix[row, col] = sim[mask].mean()
            else:
                matrix[row, col] = sim.mean()

    names = [class_names[i] if i < len(class_names) else str(i)
             for i in sorted_cls]
    col_w = 10

    print("\n── Cosine Similarity Matrix ──")
    print(f"  diagonal   = intra-class similarity  (↑ tight cluster)")
    print(f"  off-diag   = inter-class similarity  (↓ better separation)\n")

    # header
    header = f"  {'':14}" + "".join(f"{n:>{col_w}}" for n in names)
    print(header)
    print("  " + "─" * (14 + col_w * n))

    for row, name in enumerate(names):
        row_str = f"  {name:<14}"
        for col in range(n):
            val  = matrix[row, col].item()
            cell = f"{val:>{col_w}.3f}"
            row_str += cell
        print(row_str)

    print()


# ── Prototype methods ──────────────────────────────────────────────────────────

def proto_mean(embeddings_per_class, **_):
    """Plain L2-normalised mean — baseline."""
    prototypes = []
    for i in sorted(embeddings_per_class):
        proto = F.normalize(embeddings_per_class[i].mean(0), dim=0)
        prototypes.append(proto)
    return torch.stack(prototypes)


def proto_confidence(embeddings_per_class, confidences_per_class, **_):
    """
    Weighted mean — weight = softmax confidence for the correct class.
    High confidence → near cluster centre → high weight.
    Low confidence  → outlier / ambiguous  → low weight.
    Unknown class uses max-softmax confidence (no 'correct class' defined).
    """
    prototypes = []
    for i in sorted(embeddings_per_class):
        embs = embeddings_per_class[i]
        w    = confidences_per_class[i]
        w    = w / w.sum()
        proto = F.normalize((embs * w.unsqueeze(1)).sum(0), dim=0)
        prototypes.append(proto)
    return torch.stack(prototypes)


def proto_soft_assignment(embeddings_per_class, iterations=2, **_):
    """
    Iterative cosine-similarity re-weighting (soft k-means, 1 cluster).
    Each round: weight by cosine sim to current prototype → recompute.
    Converges in 1-2 iterations for well-separated clusters.
    """
    prototypes = []
    for i in sorted(embeddings_per_class):
        embs  = embeddings_per_class[i]
        proto = F.normalize(embs.mean(0), dim=0)

        for _ in range(iterations):
            sims  = (embs @ proto).clamp(min=0)
            w     = sims / sims.sum()
            proto = F.normalize((embs * w.unsqueeze(1)).sum(0), dim=0)

        prototypes.append(proto)
    return torch.stack(prototypes)


def proto_medoid(embeddings_per_class, **_):
    """
    Pick the actual embedding with the highest average cosine similarity
    to every other embedding in the class — the most central real sample.

    With TTA enabled, each 'embedding' is already the mean of 4 flip
    variants, so the medoid is the most central TTA-averaged sample.
    No constructed vectors — always a real (averaged) data point.
    """
    prototypes = []
    for i in sorted(embeddings_per_class):
        embs       = embeddings_per_class[i]          # (N, 128)
        sim_matrix = embs @ embs.T                    # (N, N)
        medoid_idx = sim_matrix.mean(1).argmax()
        prototypes.append(embs[medoid_idx])
    return torch.stack(prototypes)


METHODS = {
    "mean":            proto_mean,
    "confidence":      proto_confidence,
    "soft_assignment": proto_soft_assignment,
    "medoid":          proto_medoid,
}


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate_prototypes(prototypes, embeddings_per_class, class_names):
    """
    Nearest-prototype accuracy on the data used to build the prototypes.
    Sanity check: if accuracy is low here, prototypes are poor.
    """
    sorted_classes = sorted(embeddings_per_class)
    print("\n── Prototype self-evaluation ──")
    total_correct = total_n = 0

    for true_cls in sorted_classes:
        embs    = embeddings_per_class[true_cls]
        sims    = embs @ prototypes.T
        preds   = sims.argmax(dim=1)
        # remap argmax index back to original class index
        pred_cls = torch.tensor(sorted_classes)[preds]
        correct  = (pred_cls == true_cls).sum().item()
        n        = embs.shape[0]
        total_correct += correct
        total_n       += n
        name = class_names[true_cls] if true_cls < len(class_names) else str(true_cls)
        print(f"  {name:<14} {correct:>4}/{n:<4}  ({100*correct/n:.1f}%)")

    print(f"  {'Overall':<14} {total_correct:>4}/{total_n:<4}  "
          f"({100*total_correct/total_n:.1f}%)")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Compute prototype embeddings")
    parser.add_argument("--weights",        required=True,
                        help="Path to SupCon checkpoint")
    parser.add_argument("--data_dir",       required=True, nargs="+",
                        help="Labelled real data dirs (known classes)")
    parser.add_argument("--unlab_dir",      nargs="+", default=[],
                        help="Unlabelled dirs for unknown/background prototype")
    parser.add_argument("--method",         default="medoid",
                        choices=list(METHODS),
                        help="Prototype computation method")
    parser.add_argument("--out",            default="prototypes.pt",
                        help="Output .pt file path")
    parser.add_argument("--num_classes",    type=int, default=5,
                        help="Total classes including unknown")
    parser.add_argument("--iterations",     type=int, default=2,
                        help="Iterations for soft_assignment method")
    parser.add_argument("--conf_threshold", type=float, default=0.6,
                        help="Min max-softmax confidence to include a sample")
    parser.add_argument("--tta",            action="store_true",
                        help="Use test-time augmentation (4 flip variants)")
    parser.add_argument("--evaluate",       action="store_true",
                        help="Run self-evaluation after computing prototypes")
    parser.add_argument("--all_methods",    action="store_true",
                        help="Compute all methods and save separately")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device         : {device}")
    print(f"Weights        : {args.weights}")
    print(f"Data dirs      : {args.data_dir}")
    print(f"Unlabelled dirs: {args.unlab_dir}")
    print(f"TTA            : {args.tta}")
    print(f"Conf threshold : {args.conf_threshold}")

    model = load_model(args.weights, args.num_classes, device)

    print("\nCollecting embeddings...")
    emb_store, conf_store = collect_embeddings(
        model         = model,
        data_dirs     = args.data_dir,
        unlab_dirs    = args.unlab_dir,
        num_classes   = args.num_classes,
        device        = device,
        use_tta       = args.tta,
        conf_threshold= args.conf_threshold,
    )

    class_names = CLASS_NAMES[:args.num_classes]
    print_similarity_matrix(emb_store, class_names)
    methods_to_run = list(METHODS.keys()) if args.all_methods else [args.method]

    for method_name in methods_to_run:
        print(f"\nComputing prototypes — method: {method_name}")
        fn         = METHODS[method_name]
        prototypes = fn(
            embeddings_per_class  = emb_store,
            confidences_per_class = conf_store,
            iterations            = args.iterations,
        )
        print(f"  Shape: {prototypes.shape}")

        # inter-class cosine similarity (lower = better separation)
        n          = prototypes.shape[0]
        sim_matrix = prototypes @ prototypes.T
        off_diag   = sim_matrix[~torch.eye(n, dtype=torch.bool)].abs()
        print(f"  Inter-class cosine sim  "
              f"mean={off_diag.mean():.3f}  max={off_diag.max():.3f}")

        if args.evaluate:
            evaluate_prototypes(prototypes, emb_store, class_names)

        out_path = args.out if not args.all_methods else \
                   os.path.splitext(args.out)[0] + f"_{method_name}.pt"

        torch.save({
            "prototypes":       prototypes,
            "class_names":      class_names,
            "sorted_classes":   sorted(emb_store.keys()),
            "method":           method_name,
            "tta":              args.tta,
            "conf_threshold":   args.conf_threshold,
            "weights":          args.weights,
        }, out_path)
        print(f"  Saved → {out_path}")


if __name__ == "__main__":
    main()
