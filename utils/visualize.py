import os
import cv2
import numpy as np
from PIL import Image


def denorm_img(t):
    img = t.detach().cpu().numpy().transpose(1,2,0)
    mean = np.array([0.485,0.456,0.406])
    std = np.array([0.229,0.224,0.225])
    img = (img * std + mean).clip(0,1)
    return (img * 255).astype(np.uint8)


def draw_keypoints(img_rgb, pred, gt, visible, labels, save_path):
    img = cv2.cvtColor(img_rgb.copy(), cv2.COLOR_RGB2BGR)
    for i, lab in enumerate(labels):
        px, py = pred[i]
        cv2.circle(img, (int(px), int(py)), 2, (0,0,255), -1)
        cv2.putText(img, f'P{lab}', (int(px)+2, int(py)-2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,0,255), 1)
        if visible[i] > 0:
            gx, gy = gt[i]
            cv2.circle(img, (int(gx), int(gy)), 2, (0,255,0), 1)
            cv2.putText(img, f'G{lab}', (int(gx)+2, int(gy)+2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,255,0), 1)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cv2.imwrite(save_path, img)
