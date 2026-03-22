import torch
from torchvision import models
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from torch.amp import autocast
from data_transform import conditional_resize_pad, offset_crop, PercentileNormalize, RayleighMatchTensor, LoadUint16TIff
import random
from models.SUPCON import SupCon
num_classes = 3
weights = "/media/sphere/744c0eb8-a6d5-469f-9d27-449a9eef9aa1/home/admin123/Kanishk/classification/checkpoint/sim_cls_83.pth"


def load_model(weights, num_classes, device = 'cuda'):
    model = models.mobilenet_v3_small(weights = None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    weights = torch.load(weights, map_location=device)
    model.load_state_dict(weights)
    model.to(device)
    model.eval()
    return model

MAE_WEIGHTS = "QUASAR/mae512-169-0.0949.ckpt"

def supcon_model(trained_weights, num_classes, device = "cuda"):
    model = SupCon(MAE_WEIGHTS, num_classes)
    state = torch.load(trained_weights, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model
 


def preprocess_image(image_path, image_type = 'real'):
    image = image_path
    transform = None
    if image_type == 'real':
        transform = transforms.Compose([
            LoadUint16TIff(gamma=1, minp=2, maxp=98, img_size=128, clip=True, rand_int=False),
            transforms.Normalize(mean=0.5, std=2)
        ])
    else:
        transform = transforms.Compose([
            transforms.Lambda(offset_crop),
            transforms.ToTensor(),
            transforms.Normalize([0.5,0.5,0.5],[0.25,0.25,0.25])

        ])
    # ipdb.set_trace()
    return transform(image).unsqueeze(0)


def predict(model, image_tensor, device = "cuda", topk =num_classes):
    image_tensor = image_tensor.to(device)
    with torch.no_grad():
        _, output = model(image_tensor)
        probs = torch.softmax(output, dim =1)
        top_probs , top_labels = torch.topk(probs, topk)
        # ipdb.set_trace()
        return top_probs.cpu().numpy()[0], top_labels.cpu().numpy()[0]
    

def inference(weights, num_classes, image_path, device, image_type,
              prototypes=None, sorted_classes=None,
              class_names=["bomber", "civilian", "helicopter", "transporter"]):
    import os
    root_dir    = os.path.dirname(os.path.dirname(image_path))
    true_labels = sorted(os.listdir(root_dir))
    if len(true_labels) != num_classes:
        true_labels.append("unknown")
    model        = supcon_model(weights, num_classes)
    image_tensor = preprocess_image(image_path, image_type)
    if prototypes is not None:
        sc    = sorted_classes if sorted_classes is not None else list(range(len(class_names)))
        label = predict_prototype(model, image_tensor, prototypes, sc, device)
        return class_names[label], os.path.dirname(image_path).split('/')[-1]
    else:
        prob, label = predict(model, image_tensor, device, num_classes)
    


    return true_labels[label[0]], os.path.dirname(image_path).split('/')[-1]
def compute_prototypes(model, real_root_dirs, num_classes,cpkt_name ,device="cuda", save = True, class_names = ["bomber", "civilian", "helicopter", "transporter", "unknown"]):
    """Compute per-class prototype embeddings from real labelled data."""
    import ipdb
    from data_transform import customVal
    from torch.utils.data import DataLoader
    import torch.nn.functional as F

    val_transform = transforms.Compose([
        LoadUint16TIff(gamma=1, minp=2, maxp=98, img_size=128, rand_int=False, clip=True),
        transforms.Normalize(mean=0.5, std=2),
    ])

    embeddings_per_class = {i: [] for i in range(num_classes)}  # exclude unknown

    model.eval()
    with torch.no_grad():
        for root_dir in real_root_dirs:
            # ipdb.set_trace()
            dataset = customVal(root_dir=root_dir, class_transform=val_transform)
            loader  = DataLoader(dataset, batch_size=64, shuffle=True)
            for images, labels, _ in loader:
                # ipdb.set_trace()
                emb, _ = model(images.to(device))
                for e, l in zip(emb.cpu(), labels):
                    if l.item() < num_classes - 1:
                        embeddings_per_class[l.item()].append(e)
    # ipdb.set_trace()
    prototypes = torch.stack([
        F.normalize(torch.stack(embeddings_per_class[i]).mean(0), dim=0)
        for i in range(num_classes - 1)
    ])  # shape: (num_classes-1, 128)
    if save:
        torch.save({"model": model.state_dict(), "prototypes": prototypes, "class_names":class_names}, cpkt_name)
        print(f"Saving embeddings and models at {cpkt_name}")
    return prototypes

def visualize_embeddings():
    "helps in visualizing the embeddings "
    pass
def load_prototypes(proto_path, device="cuda"):
    """
    Load prototypes saved by create_embeddings.py.

    Returns:
        prototypes     : Tensor(num_classes, 128) on device
        class_names    : list of class name strings
        sorted_classes : list of original class indices (maps row → class idx)
    """
    data           = torch.load(proto_path, map_location=device)
    prototypes     = data["prototypes"].to(device)
    class_names    = data["class_names"]
    sorted_classes = data.get("sorted_classes", list(range(len(class_names))))
    print(f"Loaded prototypes: {prototypes.shape}  method={data.get('method')}  "
          f"tta={data.get('tta')}  classes={class_names}")
    return prototypes, class_names, sorted_classes


def predict_prototype(model, image_tensor, prototypes, sorted_classes, device="cuda"):
    """
    Classify by nearest prototype (cosine similarity).

    sorted_classes maps the argmax row index back to the original class index
    e.g. sorted_classes=[0,1,2,3,4] means row 0 → bomber, row 4 → unknown
    """
    import torch.nn.functional as F
    image_tensor = image_tensor.to(device)
    prototypes   = prototypes.to(device)
    with torch.no_grad():
        emb, _   = model(image_tensor)        # (1, 128) L2-normalised
        sims     = emb @ prototypes.T         # (1, num_prototypes)
        row_idx  = sims.argmax(dim=1).item()
    return sorted_classes[row_idx]            # original class index
if __name__ == "__main__":
    import glob
    import ipdb
    import os
    import numpy as np
    num_classes = 5
    MAE_WEIGHTS = "QUASAR/mae512-169-0.0949.ckpt"
    topk = 3
    device = "cuda"
    image_type = "real"
    weights = "/media/sphere/744c0eb8-a6d5-469f-9d27-449a9eef9aa1/home/admin123/Kanishk/DA/best_supcon_weight/supcon_temp0.05ep_bs64_lr1e-05_epoch_74_20260316_132502_acc73.15.pt"
    embed   = "patch_emb_medoid_acc76.25.pt"
    prototypes, class_names, sorted_classes = load_prototypes(embed, device)
    root_dir = "blind_data/blind_class"
    subdir = os.listdir(root_dir)
    tresut = {}
    for sub in subdir:
        text = ""
        sub_path = os.path.join(root_dir, sub)
        image_paths = glob.glob(sub_path+'/*')
        correct = 0
        total = 0
        for  i in image_paths:
            # ipdb.set_trace()
            if os.path.splitext(i)[-1] == ".tif":
                total += 1
                prediction, true_label = inference(weights, num_classes, i, device, image_type,
                                                   prototypes=prototypes, sorted_classes=sorted_classes,
                                                   class_names=class_names)
                if prediction == true_label:
                    correct += 1
                text += f"{os.path.basename(i)} \nTrue Label - {true_label}\nPrediction - {prediction}\n\n\n"
                
            else:
                pass
        text += f"correct predictions - {correct}\ntotal images - {total}\n accuracy {np.round(correct/total, 2)}"
        print('-------------------------------------------')
        print(f"          Results of class {sub}")
        print(f"Correct Prediction - {correct}")
        print(f"Total {total}")
        print(f"Accracy {np.round(correct/total, 2)}")
        print('--------------------------------------------')
        textfile = os.path.join(sub_path, "predictions.txt")
        with open(textfile, "w") as f:
            f.write(text)
# --------------Prototype------------------------
    # weights = "best_supcon_weight/Weighted_supcon_temp0.05_bs64_lr1e-05_epoch_76_20260318_103019_acc73.54.pt"
    # model = supcon_model(weights, num_classes=5)
    # compute_prototypes(model,["/media/sphere/744c0eb8-a6d5-469f-9d27-449a9eef9aa1/home/admin123/Kanishk/DA/aug_train/real"], 5, "embeddings_neg_73.54.pt" )