import argparse
import csv
import json
import os
import warnings

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import DotKeypointDataset, collect_labels
from models.keypoint_model import BackboneDPTHeatmapKeypoint
from models.losses import KeypointHeatmapLoss
from utils.heatmap import heatmap_argmax
from utils.metrics import keypoint_metrics, per_class_metrics
from utils.seed import seed_everything


def make_grad_scaler(enabled: bool, device: torch.device):
    enabled = bool(enabled and device.type == "cuda")
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def autocast_context(enabled: bool, device: torch.device):
    enabled = bool(enabled and device.type == "cuda")
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=enabled)
    return torch.cuda.amp.autocast(enabled=enabled)


def get_weight_path(args) -> str:
    return getattr(args, f"{args.backbone}_weight")


def build_loader(args, split, label_to_idx, train=False):
    heatmap_size = args.image_size if args.supervise_at == "image" else args.image_size // 16
    ds = DotKeypointDataset(
        args.csv,
        split,
        label_to_idx,
        image_size=args.image_size,
        heatmap_size=heatmap_size,
        sigma=args.sigma,
        augment=train,
        use_albumentations=not args.no_albumentations,
        aug_level=args.aug_level,
    )
    return DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=train,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=False,
    ), ds


def required_metric_row(epoch, train_loss, metrics):
    return {
        "epoch": int(epoch),
        "train_loss": float(train_loss),
        "RMSE": metrics.get("RMSE", metrics.get("rmse")),
        "MRE": metrics.get("MRE", metrics.get("mre")),
        "AUC": metrics.get("AUC", metrics.get("auc")),
        "PCK@10px": metrics.get("PCK@10px", metrics.get("pck@10px")),
    }


def append_metrics_csv(path, row):
    write_header = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "RMSE", "MRE", "AUC", "PCK@10px"])
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def fmt_metric(value):
    return "None" if value is None else f"{float(value):.4f}"


def _metric_series(history, key):
    values = []
    for rec in history:
        if key == "train_loss":
            value = rec.get("train_loss")
        else:
            value = rec.get("val_metrics", {}).get(key)
            if value is None:
                value = rec.get("val", {}).get(key)
        values.append(np.nan if value is None else float(value))
    return values


def plot_training_curves(history, output_dir):
    if not history:
        return
    epochs = [int(rec["epoch"]) for rec in history]
    curves = [
        ("train_loss", "Train Loss"),
        ("RMSE", "RMSE"),
        ("MRE", "MRE"),
        ("AUC", "AUC"),
        ("PCK@10px", "PCK@10px"),
    ]
    plot_dir = os.path.join(output_dir, "curves")
    os.makedirs(plot_dir, exist_ok=True)

    for key, title in curves:
        values = _metric_series(history, key)
        plt.figure(figsize=(7, 5), dpi=140)
        plt.plot(epochs, values, marker="o", linewidth=1.8)
        plt.title(title)
        plt.xlabel("Epoch")
        plt.ylabel(title)
        plt.grid(axis="y", linestyle="--", alpha=0.5)
        plt.gca().spines[["right", "top"]].set_visible(False)
        plt.tight_layout()
        filename = key.replace("@", "_at_").replace("/", "_").replace(" ", "_")
        plt.savefig(os.path.join(plot_dir, f"{filename}.png"))
        plt.close()

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), dpi=140)
    axes = axes.flatten()
    for ax, (key, title) in zip(axes, curves):
        ax.plot(epochs, _metric_series(history, key), marker="o", linewidth=1.6)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.spines[["right", "top"]].set_visible(False)
    axes[-1].axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "training_curves.png"))
    plt.close(fig)


@torch.no_grad()
def evaluate(model, loader, device, labels, image_size):
    model.eval()
    all_pred, all_gt, all_vis = [], [], []
    for batch in tqdm(loader, desc="eval", leave=False):
        imgs = batch["image"].to(device)
        logits = model(imgs)
        hm = torch.sigmoid(logits).detach().cpu().numpy()
        scale_x = image_size / float(hm.shape[-1])
        scale_y = image_size / float(hm.shape[-2])
        for i in range(hm.shape[0]):
            coords, _ = heatmap_argmax(hm[i])
            coords[:, 0] *= scale_x
            coords[:, 1] *= scale_y
            all_pred.append(coords)
        all_gt.append(batch["coords"].numpy())
        all_vis.append(batch["visible"].numpy())
    pred = np.stack(all_pred, axis=0)
    gt = np.concatenate(all_gt, axis=0)
    vis = np.concatenate(all_vis, axis=0)
    return keypoint_metrics(pred, gt, vis), per_class_metrics(pred, gt, vis, labels)


def main():
    ap = argparse.ArgumentParser("Unified backbone + DPT + heatmap keypoint training")
    ap.add_argument("--csv", default="/sdb1/liran/downsteam_code/3VT_dot/dataset_dot.csv")
    ap.add_argument("--output_dir", default="outputs/dino_keypoint")
    ap.add_argument("--backbone", choices=["dinov3", "usfm", "fetalclip", "openus"], default="fetalclip")
    ap.add_argument("--dinov3_weight", default="/sdb1/liran/downsteam_code/teacher_checkpoint2.pth")
    ap.add_argument("--usfm_weight", default="/sdb1/liran/downsteam_code/classify/classify_backbone_project/USFM_latest.pth")
    ap.add_argument("--fetalclip_weight", default="/sdb1/liran/compare_code/fetalclip/FetalCLIP_weights.pt")
    ap.add_argument("--openus_weight", default="/sdb1/liran/downsteam_code/classify/classify_backbone_project/openus_cpt0150.pth")
    ap.add_argument("--image_size", type=int, default=224)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--backbone_lr", type=float, default=1e-5)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--sigma", type=float, default=2.0)
    ap.add_argument("--supervise_at", choices=["patch", "image"], default="image")
    ap.add_argument("--pos_weight", type=float, default=10.0)
    ap.add_argument("--loss_type", choices=["mse", "bce"], default="mse")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--head_type", choices=["dpt", "linear_probe", "conv_probe"], default="dpt")
    ap.add_argument("--hidden_dim", type=int, default=256)
    ap.add_argument("--unfreeze_backbone", action="store_true")
    ap.add_argument("--freeze_backbone_epochs", type=int, default=100)
    ap.add_argument("--aug_level", choices=["none", "light", "medium", "strong"], default="light")
    ap.add_argument("--no_albumentations", action="store_true")
    ap.add_argument("--amp", action="store_true")
    args = ap.parse_args()
    args.weight_path = get_weight_path(args)

    seed_everything(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    labels = collect_labels(args.csv, "train")
    label_to_idx = {int(l): i for i, l in enumerate(labels)}
    with open(os.path.join(args.output_dir, "label_map.json"), "w", encoding="utf-8") as f:
        json.dump({"labels": labels, "label_to_idx": label_to_idx}, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.output_dir, "args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    print("labels:", labels)
    print(f"backbone={args.backbone}, weight_path={args.weight_path}")
    print(f"supervise_at={args.supervise_at}, target_heatmap_size={args.image_size if args.supervise_at == 'image' else args.image_size // 16}")
    print(f"augmentation: albumentations={not args.no_albumentations}, aug_level={args.aug_level}")

    train_loader, _ = build_loader(args, "train", label_to_idx, train=True)
    val_loader, _ = build_loader(args, "val", label_to_idx, train=False)

    device = torch.device("cuda:5" if torch.cuda.is_available() else "cpu")
    model = BackboneDPTHeatmapKeypoint(
        len(labels),
        backbone=args.backbone,
        weight_path=args.weight_path,
        image_size=args.image_size,
        head_type=args.head_type,
        hidden_dim=args.hidden_dim,
        freeze_backbone=not args.unfreeze_backbone,
    ).to(device)

    criterion = KeypointHeatmapLoss(pos_weight=args.pos_weight, loss_type=args.loss_type)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable params: {sum(p.numel() for p in trainable_params):,}")
    if args.unfreeze_backbone:
        optimizer = torch.optim.AdamW(
            [
                {"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": args.backbone_lr},
                {"params": [p for p in model.head.parameters() if p.requires_grad], "lr": args.lr},
            ],
            weight_decay=args.weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = make_grad_scaler(args.amp, device)

    best = 1e9
    history = []
    for epoch in range(1, args.epochs + 1):
        if args.unfreeze_backbone and args.freeze_backbone_epochs > 0:
            model.set_backbone_trainable(epoch > args.freeze_backbone_epochs)
        model.train()
        losses = []
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}")
        for batch in pbar:
            imgs = batch["image"].to(device, non_blocking=True)
            target = batch["heatmap"].to(device, non_blocking=True)
            visible = batch["visible"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(args.amp, device):
                out_size = imgs.shape[-2:] if args.supervise_at == "image" else None
                logits = model(imgs, out_size=out_size)
                loss = criterion(logits, target, visible)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, 5.0)
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.item()))
            pbar.set_postfix(loss=np.mean(losses))
        scheduler.step()
        val_metrics, val_per_cls = evaluate(model, val_loader, device, labels, args.image_size)
        mean_err = val_metrics.get("mre", val_metrics.get("mean_radial_error", val_metrics.get("mean_error_px", 1e9)))
        train_loss = float(np.mean(losses))
        core_metrics = required_metric_row(epoch, train_loss, val_metrics)
        rec = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_metrics": {
                "RMSE": core_metrics["RMSE"],
                "MRE": core_metrics["MRE"],
                "AUC": core_metrics["AUC"],
                "PCK@10px": core_metrics["PCK@10px"],
            },
            "val": val_metrics,
            "val_per_class": val_per_cls,
        }
        history.append(rec)
        with open(os.path.join(args.output_dir, "history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
        append_metrics_csv(os.path.join(args.output_dir, "metrics.csv"), core_metrics)
        plot_training_curves(history, args.output_dir)
        print(
            f"Epoch {epoch}: train_loss={train_loss:.6f}, "
            f"RMSE={fmt_metric(core_metrics['RMSE'])}, MRE={fmt_metric(core_metrics['MRE'])}, "
            f"AUC={fmt_metric(core_metrics['AUC'])}, PCK@10px={fmt_metric(core_metrics['PCK@10px'])}"
        )
        state = {
            "model": model.state_dict(),
            "labels": labels,
            "label_to_idx": label_to_idx,
            "args": vars(args),
            "epoch": epoch,
            "val": val_metrics,
        }
        torch.save(state, os.path.join(args.output_dir, "last.pth"))
        if mean_err < best:
            best = mean_err
            torch.save(state, os.path.join(args.output_dir, "best.pth"))
            print("saved best.pth")


if __name__ == "__main__":
    main()
