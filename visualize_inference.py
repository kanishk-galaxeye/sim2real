import os
import glob
import json
import torch
from torchvision import transforms
from models.SUPCON import SupCon
from data_transform import LoadUint16TIff
import rasterio
from pyproj import Transformer
best  = "Nonegative_supcon_21March_weights/nonegative_supcon_temp0.1_bs64_lr0.005_epoch_1_20260321_123139_acc61.48.pt"
# ── Config ────────────────────────────────────────────────────────────────────
MAE_WEIGHTS  = "QUASAR/mae512-169-0.0949.ckpt"
WEIGHTS      =  "Nonegative_supcon_21March_weights/nonegative_supcon_temp0.1_bs64_lr0.005_epoch_7_20260321_132451_acc69.65.pt"
EMBED_FILE   = None    # path to .pt file with saved prototypes — leave empty to use linear head
ROOT_DIR     = "blind_data/blind_class"
NUM_CLASSES  = 5
DEVICE       = "cuda"
OUTPUT_FILE  = "predictions2.geojson"
CLASS_NAMES  = ['bomber', 'civilian', 'helicopter', 'transporter', "unknown"]


# ── Model ─────────────────────────────────────────────────────────────────────
def load_model(weights_path, num_classes, device):
    model = SupCon(MAE_WEIGHTS, num_classes)
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def load_prototypes(embed_file, device):
    """Load saved prototypes from a .pt file produced by create_embeddings.py."""
    state          = torch.load(embed_file, map_location=device)
    prototypes     = state["prototypes"].to(device)
    class_names    = state["class_names"]
    sorted_classes = state.get("sorted_classes", list(range(len(class_names))))
    return prototypes, class_names, sorted_classes


# ── Preprocessing ─────────────────────────────────────────────────────────────
def preprocess(image_path):
    transform = transforms.Compose([
        LoadUint16TIff(gamma=1, minp=2, maxp=98, img_size=128, rand_int=False, clip=True),
        transforms.Normalize(mean=0.5, std=2),
    ])
    return transform(image_path).unsqueeze(0)


# ── Prediction ────────────────────────────────────────────────────────────────
def predict_linear(model, image_tensor, device):
    """Classify using the linear classification head."""
    image_tensor = image_tensor.to(device)
    with torch.no_grad():
        _, logits  = model(image_tensor)
        probs      = torch.softmax(logits, dim=1)
        pred_idx   = probs.argmax(dim=1).item()
        confidence = probs[0, pred_idx].item()
    return pred_idx, confidence


def predict_prototype(model, image_tensor, prototypes, sorted_classes, device):
    """Classify by nearest prototype (cosine similarity)."""
    image_tensor = image_tensor.to(device)
    with torch.no_grad():
        emb, _     = model(image_tensor)          # already L2-normalized
        sims       = emb @ prototypes.T            # (1, num_prototypes)
        row_idx    = sims.argmax(dim=1).item()
        confidence = sims[0, row_idx].item()       # cosine similarity as confidence
    return sorted_classes[row_idx], confidence


# ── GeoJSON ───────────────────────────────────────────────────────────────────
def get_centroid_wgs84(image_path):
    """Return (lon, lat) centroid of a GeoTIFF patch in WGS84."""
    with rasterio.open(image_path) as src:
        b   = src.bounds
        cx  = (b.left + b.right)  / 2
        cy  = (b.bottom + b.top)  / 2
        crs = src.crs
    if crs.to_epsg() != 4326:
        transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        cx, cy = transformer.transform(cx, cy)
    return cx, cy


def make_feature(image_path, pred_class, true_class, confidence):
    lon, lat = get_centroid_wgs84(image_path)
    return {
        "type": "Feature",
        "geometry": {
            "type": "Point",
            "coordinates": [lon, lat]
        },
        "properties": {
            "filename":   os.path.basename(image_path),
            "true_class": true_class,
            "pred_class": pred_class,
            "correct":    pred_class == true_class,
            "confidence": round(confidence, 4),
        }
    }


# ── Main pipeline ─────────────────────────────────────────────────────────────
if __name__ == "__main__":

    model = load_model(WEIGHTS, NUM_CLASSES, DEVICE)

    # load prototypes if EMBED_FILE is set, else use linear head
    prototypes     = None
    sorted_classes = list(range(len(CLASS_NAMES)))
    if EMBED_FILE is not None:
        prototypes, CLASS_NAMES, sorted_classes = load_prototypes(EMBED_FILE, DEVICE)
        print(f"Using prototype classification  ({len(CLASS_NAMES)} classes)")
    else:
        print("Using linear head classification")

    features      = []
    total_correct = 0
    total_images  = 0

    for true_class in sorted(os.listdir(ROOT_DIR)):
        sub_path    = os.path.join(ROOT_DIR, true_class)
        if not os.path.isdir(sub_path):
            continue
        image_paths = glob.glob(sub_path + "/*.tif")

        correct = 0
        for image_path in image_paths:
            image_tensor = preprocess(image_path)

            if prototypes is not None:
                pred_idx, confidence = predict_prototype(model, image_tensor, prototypes, sorted_classes, DEVICE)
            else:
                pred_idx, confidence = predict_linear(model, image_tensor, DEVICE)

            pred_class = CLASS_NAMES[pred_idx]

            if pred_class == true_class:
                correct += 1

            features.append(make_feature(image_path, pred_class, true_class, confidence))

        total_correct += correct
        total_images  += len(image_paths)

        print(f"  {true_class:15s}  {correct}/{len(image_paths)}  "
              f"({correct/max(len(image_paths),1)*100:.1f}%)")

    # ── Save GeoJSON ──────────────────────────────────────────────────────────
    geojson = {"type": "FeatureCollection", "features": features}
    with open(OUTPUT_FILE, "w") as f:
        json.dump(geojson, f, indent=2)

    overall = total_correct / max(total_images, 1) * 100
    print(f"\nOverall: {total_correct}/{total_images}  ({overall:.2f}%)")
    print(f"Saved {len(features)} predictions → {OUTPUT_FILE}")
