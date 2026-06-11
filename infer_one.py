import argparse
import json
import os
import warnings

warnings.filterwarnings(
    "ignore",
    module=r"pydantic\._internal\._generate_schema",
    message=r".*was provided to the `Field\(\)` function.*",
)

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

from models.keypoint_model import BackboneDPTHeatmapKeypoint
from utils.heatmap import heatmap_argmax


def draw_small_keypoints(image_rgb, coords, labels, save_path, radius=2):
    vis = image_rgb.copy()
    for i, (x, y) in enumerate(coords):
        x, y = int(round(x)), int(round(y))
        cv2.circle(vis, (x, y), radius, (0, 255, 0), -1)
        cv2.putText(vis, str(labels[i]), (x + 4, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 0), 1, cv2.LINE_AA)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cv2.imwrite(save_path, cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))


def main():
    ap = argparse.ArgumentParser("Unified single-image keypoint inference")
    ap.add_argument("--image", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--save", default="outputs/infer_vis.jpg")
    ap.add_argument("--point_radius", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu")
    labels = [int(x) for x in ckpt["labels"]]
    train_args = ckpt.get("args", {})
    image_size = int(train_args.get("image_size", 224))
    supervise_at = train_args.get("supervise_at", "image")

    model = BackboneDPTHeatmapKeypoint(
        len(labels),
        backbone=train_args.get("backbone", "dinov3"),
        weight_path=train_args.get("weight_path", ""),
        image_size=image_size,
        head_type=train_args.get("head_type", "dpt"),
        hidden_dim=int(train_args.get("hidden_dim", 256)),
        freeze_backbone=not bool(train_args.get("unfreeze_backbone", False)),
    ).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    orig_img = Image.open(args.image).convert("RGB")
    orig_w, orig_h = orig_img.size
    input_img = orig_img.resize((image_size, image_size), Image.BILINEAR)
    x = TF.to_tensor(input_img)
    x = TF.normalize(x, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    x = x.unsqueeze(0).to(device)

    with torch.no_grad():
        out_size = x.shape[-2:] if supervise_at == "image" else None
        hm = torch.sigmoid(model(x, out_size=out_size))[0].cpu().numpy()

    coords, conf = heatmap_argmax(hm)
    coords[:, 0] *= image_size / float(hm.shape[-1])
    coords[:, 1] *= image_size / float(hm.shape[-2])
    coords[:, 0] *= orig_w / float(image_size)
    coords[:, 1] *= orig_h / float(image_size)
    coords[:, 0] = np.clip(coords[:, 0], 0, orig_w - 1)
    coords[:, 1] = np.clip(coords[:, 1], 0, orig_h - 1)

    result = [
        {"Label": int(labels[i]), "Position": [float(coords[i, 0]), float(coords[i, 1]), 0.0], "confidence": float(conf[i])}
        for i in range(len(labels))
    ]
    print(json.dumps(result, ensure_ascii=False, indent=2))
    draw_small_keypoints(np.array(orig_img), coords, labels, args.save, radius=args.point_radius)
    print("saved:", args.save)


if __name__ == "__main__":
    main()
