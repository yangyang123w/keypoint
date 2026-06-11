import argparse
import csv
import json
import os
import warnings

warnings.filterwarnings(
    "ignore",
    module=r"pydantic\._internal\._generate_schema",
    message=r".*was provided to the `Field\(\)` function.*",
)
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    module=r"timm\.models\.layers",
    message=r"Importing from timm\.models\.layers is deprecated.*",
)

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import DotKeypointDataset
from models.keypoint_model import BackboneDPTHeatmapKeypoint
from utils.heatmap import heatmap_argmax
from utils.metrics import keypoint_metrics, per_class_metrics
from utils.visualize import denorm_img, draw_keypoints


def main():
    ap = argparse.ArgumentParser("Unified keypoint testing")
    ap.add_argument("--csv", default="/sdb1/liran/downsteam_code/3VT_dot/dataset_dot.csv")
    ap.add_argument("--ckpt", default="/sdb1/liran/downsteam_code/classify/outputs/fet_keypoint/best.pth", help="Path to best.pth or last.pth saved by train.py")
    ap.add_argument("--split", default="test")
    ap.add_argument("--output_dir", default="outputs/test")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--visualize", type=int, default=0)
    ap.add_argument("--device", default="cuda", help="cuda, cuda:0, cuda:5, or cpu")
    args = ap.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("[Warning] CUDA is not available. Falling back to CPU.")
        args.device = "cpu"
    device = torch.device(args.device)
    ckpt = torch.load(args.ckpt, map_location="cpu")
    labels = [int(x) for x in ckpt["labels"]]
    label_to_idx = {int(k): int(v) for k, v in ckpt["label_to_idx"].items()}
    train_args = ckpt.get("args", {})
    print(f"[Checkpoint] backbone={train_args.get('backbone', 'dinov3')}")
    image_size = int(train_args.get("image_size", 224))
    supervise_at = train_args.get("supervise_at", "image")
    heatmap_size = image_size if supervise_at == "image" else image_size // 16

    ds = DotKeypointDataset(
        args.csv,
        args.split,
        label_to_idx,
        image_size=image_size,
        heatmap_size=heatmap_size,
        sigma=float(train_args.get("sigma", 2.0)),
        augment=False,
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)
    backbone = train_args.get("backbone", "dinov3")
    weight_path = train_args.get("weight_path", "")
    try:
        model = BackboneDPTHeatmapKeypoint(
            len(labels),
            backbone=backbone,
            weight_path=weight_path,
            image_size=image_size,
            head_type=train_args.get("head_type", "dpt"),
            hidden_dim=int(train_args.get("hidden_dim", 256)),
            freeze_backbone=not bool(train_args.get("unfreeze_backbone", False)),
        ).to(device)
    except ImportError as exc:
        if backbone == "fetalclip":
            raise ImportError(
                "FetalCLIP testing requires open_clip. Install it in the current environment: "
                "pip install open-clip-torch==2.26.1"
            ) from exc
        raise
    try:
        model.load_state_dict(ckpt["model"], strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            "Checkpoint model structure does not match the current code. "
            "Old checkpoints trained before the current multi-scale DPT head change are not supported. "
            "Please test a checkpoint trained with the current /sdb1/liran/downsteam_code/keypoint code, or retrain."
        ) from exc
    model.eval()

    rows = []
    all_pred, all_gt, all_vis = [], [], []
    vis_count = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc="test"):
            imgs = batch["image"].to(device)
            out_size = imgs.shape[-2:] if supervise_at == "image" else None
            logits = model(imgs, out_size=out_size)
            hm = torch.sigmoid(logits).cpu().numpy()
            scale_x = image_size / float(hm.shape[-1])
            scale_y = image_size / float(hm.shape[-2])
            for bi in range(hm.shape[0]):
                coords, conf = heatmap_argmax(hm[bi])
                coords[:, 0] *= scale_x
                coords[:, 1] *= scale_y
                all_pred.append(coords)
                gt = batch["coords"][bi].numpy()
                vis = batch["visible"][bi].numpy()
                for ci, lab in enumerate(labels):
                    rows.append(
                        {
                            "image_path": batch["image_path"][bi],
                            "json_path": batch["json_path"][bi],
                            "label": lab,
                            "pred_x": float(coords[ci, 0]),
                            "pred_y": float(coords[ci, 1]),
                            "conf": float(conf[ci]),
                            "gt_x": float(gt[ci, 0]),
                            "gt_y": float(gt[ci, 1]),
                            "visible": int(vis[ci] > 0),
                        }
                    )
                if args.visualize and vis_count < args.visualize:
                    img_rgb = denorm_img(batch["image"][bi])
                    draw_keypoints(img_rgb, coords, gt, vis, labels, os.path.join(args.output_dir, "vis", f"{vis_count:04d}.jpg"))
                    vis_count += 1
            all_gt.append(batch["coords"].numpy())
            all_vis.append(batch["visible"].numpy())
    pred = np.stack(all_pred, axis=0)
    gt = np.concatenate(all_gt, axis=0)
    vis = np.concatenate(all_vis, axis=0)
    metrics = keypoint_metrics(pred, gt, vis)
    per_cls = per_class_metrics(pred, gt, vis, labels)
    with open(os.path.join(args.output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"overall": metrics, "per_class": per_cls}, f, ensure_ascii=False, indent=2)
    if rows:
        with open(os.path.join(args.output_dir, "predictions.csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps({"overall": metrics, "per_class": per_cls}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
