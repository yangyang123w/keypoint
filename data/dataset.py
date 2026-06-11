import json
import os
import inspect
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

from utils.heatmap import gaussian_heatmap

try:
    import albumentations as A
    _HAS_ALBUMENTATIONS = True
except Exception:
    A = None
    _HAS_ALBUMENTATIONS = False


def read_points(json_path: str) -> List[dict]:
    with open(json_path, 'r', encoding='utf-8') as f:
        obj = json.load(f)
    if isinstance(obj, dict):
        # Some annotation tools store points under a key.
        for key in ['points', 'annotations', 'shapes', 'data']:
            if key in obj and isinstance(obj[key], list):
                obj = obj[key]
                break
    if not isinstance(obj, list):
        raise ValueError(f'Unsupported json format: {json_path}')
    return obj


def collect_labels(csv_path: str, split_for_labels: str = 'train') -> List[int]:
    df = pd.read_csv(csv_path)
    if 'split' in df.columns and split_for_labels is not None:
        sub = df[df['split'].astype(str).str.lower() == split_for_labels.lower()]
        if len(sub) == 0:
            sub = df
    else:
        sub = df
    labels = set()
    for p in sub['json_path'].tolist():
        if not os.path.exists(p):
            continue
        for item in read_points(p):
            if 'Label' in item:
                labels.add(int(item['Label']))
    return sorted(labels)


def _rotate_fill_arg():
    """Albumentations renamed value/mask_value to fill/fill_mask in newer versions."""
    params = inspect.signature(A.Rotate).parameters
    if 'fill' in params:
        return {'border_mode': cv2.BORDER_CONSTANT, 'fill': 0, 'fill_mask': 0}
    return {'border_mode': cv2.BORDER_CONSTANT, 'value': 0, 'mask_value': 0}


def _rotate_limit(aug_level: str) -> int:
    aug_level = str(aug_level).lower()
    if aug_level == 'light':
        return 8
    if aug_level == 'strong':
        return 18
    return 12


def build_albu_transform(image_size: int, augment: bool, aug_level: str = 'medium'):
    """Build keypoint-safe transforms.

    Images are always resized directly to image_size x image_size. During training,
    horizontal flip and rotation are applied to the image and point coordinates together.
    """
    if not _HAS_ALBUMENTATIONS:
        return None

    image_size = int(image_size)
    rotate = _rotate_limit(aug_level)
    transforms = [A.Resize(height=image_size, width=image_size, interpolation=cv2.INTER_LINEAR)]
    if augment and str(aug_level).lower() != 'none':
        transforms.extend([
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=rotate, p=0.75, **_rotate_fill_arg()),
        ])
    return A.Compose(
        transforms,
        keypoint_params=A.KeypointParams(format='xy', remove_invisible=False),
    )


class DotKeypointDataset(Dataset):
    def __init__(
        self,
        csv_path: str,
        split: str,
        label_to_idx: Dict[int, int],
        image_size: int = 224,
        heatmap_size: Optional[int] = None,
        sigma: float = 2.0,
        augment: bool = False,
        use_albumentations: bool = True,
        aug_level: str = 'medium',
    ):
        self.csv_path = csv_path
        self.df = pd.read_csv(csv_path)
        self.df['split'] = self.df['split'].astype(str).str.lower()
        self.df = self.df[self.df['split'] == split.lower()].reset_index(drop=True)
        if len(self.df) == 0:
            raise RuntimeError(f'No rows found for split={split} in {csv_path}')
        self.label_to_idx = {int(k): int(v) for k, v in label_to_idx.items()}
        self.idx_to_label = {v: k for k, v in self.label_to_idx.items()}
        self.image_size = int(image_size)
        self.heatmap_size = int(heatmap_size or image_size)
        self.sigma = float(sigma)
        self.augment = bool(augment)
        self.use_albumentations = bool(use_albumentations)
        self.aug_level = str(aug_level)
        self.albu_tf = build_albu_transform(self.image_size, self.augment, self.aug_level) if self.use_albumentations else None
        if self.use_albumentations and self.albu_tf is None:
            print('[Warning] albumentations is not installed. Falling back to resize + optional hflip/rotation only. Please install: pip install albumentations')

    def __len__(self):
        return len(self.df)

    def _load_image_cv2(self, path: str) -> np.ndarray:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img

    def _extract_points(self, points: List[dict]) -> Tuple[List[Tuple[float, float]], List[int]]:
        # Keep one keypoint per label channel. If duplicate labels exist, the last one is kept,
        # matching the original one-channel-per-label target design.
        tmp = {}
        for item in points:
            if 'Label' not in item or 'Position' not in item:
                continue
            lab = int(item['Label'])
            if lab not in self.label_to_idx:
                continue
            pos = item['Position']
            tmp[lab] = (float(pos[0]), float(pos[1]))
        labs = sorted(tmp.keys())
        kps = [tmp[lab] for lab in labs]
        cls_indices = [self.label_to_idx[lab] for lab in labs]
        return kps, cls_indices

    def _coords_from_keypoints(self, keypoints: List[Tuple[float, float]], cls_indices: List[int]) -> Tuple[np.ndarray, np.ndarray]:
        n_cls = len(self.label_to_idx)
        coords = np.full((n_cls, 2), -1, dtype=np.float32)
        visible = np.zeros((n_cls,), dtype=np.float32)
        for (x, y), ci in zip(keypoints, cls_indices):
            x, y = float(x), float(y)
            # Albumentations may keep points outside canvas when remove_invisible=False.
            if 0 <= x < self.image_size and 0 <= y < self.image_size:
                coords[int(ci)] = [x, y]
                visible[int(ci)] = 1.0
        return coords, visible

    def _fallback_resize_flip_rotate(self, img_np: np.ndarray, keypoints: List[Tuple[float, float]], cls_indices: List[int]):
        oh, ow = img_np.shape[:2]
        img_np = cv2.resize(img_np, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        sx = self.image_size / float(ow)
        sy = self.image_size / float(oh)
        keypoints = [(x * sx, y * sy) for x, y in keypoints]
        if self.augment and np.random.rand() < 0.5:
            img_np = np.ascontiguousarray(img_np[:, ::-1])
            keypoints = [(self.image_size - 1 - x, y) for x, y in keypoints]
        if self.augment and str(self.aug_level).lower() != 'none':
            angle = float(np.random.uniform(-_rotate_limit(self.aug_level), _rotate_limit(self.aug_level)))
            center = ((self.image_size - 1) * 0.5, (self.image_size - 1) * 0.5)
            matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            img_np = cv2.warpAffine(
                img_np,
                matrix,
                (self.image_size, self.image_size),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0),
            )
            if keypoints:
                pts = np.asarray([[x, y, 1.0] for x, y in keypoints], dtype=np.float32)
                rotated = pts @ matrix.T
                keypoints = [(float(x), float(y)) for x, y in rotated]
        return img_np, keypoints, cls_indices

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        image_path = row['image_path']
        json_path = row['json_path']
        img_np = self._load_image_cv2(image_path)
        oh, ow = img_np.shape[:2]
        points = read_points(json_path)
        keypoints, cls_indices = self._extract_points(points)

        if self.albu_tf is not None:
            transformed = self.albu_tf(image=img_np, keypoints=keypoints)
            img_np = transformed['image']
            keypoints = transformed['keypoints']
        else:
            img_np, keypoints, cls_indices = self._fallback_resize_flip_rotate(img_np, keypoints, cls_indices)

        # Safety: Resize should produce image_size x image_size. If a future
        # transform changes this, resize once here and scale keypoints accordingly.
        h2, w2 = img_np.shape[:2]
        if h2 != self.image_size or w2 != self.image_size:
            sx = self.image_size / float(w2)
            sy = self.image_size / float(h2)
            keypoints = [(x * sx, y * sy) for x, y in keypoints]
            img_np = cv2.resize(img_np, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)

        coords, visible = self._coords_from_keypoints(keypoints, cls_indices)

        img_t = TF.to_tensor(Image.fromarray(img_np))
        img_t = TF.normalize(img_t, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

        h = w = self.heatmap_size
        heatmaps = np.zeros((len(self.label_to_idx), h, w), dtype=np.float32)
        scale = self.heatmap_size / float(self.image_size)
        for c in range(len(self.label_to_idx)):
            if visible[c] > 0:
                xh = coords[c, 0] * scale
                yh = coords[c, 1] * scale
                heatmaps[c] = np.maximum(heatmaps[c], gaussian_heatmap(h, w, xh, yh, sigma=self.sigma))

        return {
            'image': img_t,
            'heatmap': torch.from_numpy(heatmaps),
            'coords': torch.from_numpy(coords),
            'visible': torch.from_numpy(visible),
            'image_path': image_path,
            'json_path': json_path,
            'orig_size': torch.tensor([ow, oh], dtype=torch.float32),
        }
