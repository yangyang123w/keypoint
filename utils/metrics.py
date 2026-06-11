import numpy as np


def _trapezoid_area(y, x):
    if hasattr(np, "trapezoid"):
        return np.trapezoid(y, x)
    if hasattr(np, "trapz"):
        return np.trapz(y, x)
    return np.sum((y[1:] + y[:-1]) * (x[1:] - x[:-1]) * 0.5)


def _pck_auc(err, max_threshold=10, num_steps=101):
    thresholds = np.linspace(0, float(max_threshold), int(num_steps))
    pck_values = np.array([np.mean(err <= t) for t in thresholds], dtype=np.float32)
    return float(_trapezoid_area(pck_values, thresholds) / float(max_threshold))


def _add_required_aliases(out):
    out["MRE"] = out["mre"]
    out["RMSE"] = out["rmse"]
    out["AUC"] = out["auc"]
    out["PCK@10px"] = out["pck@10px"]
    return out


def _valid_errors(pred, gt, vis):
    """
    pred: [N, C, 2]
    gt:   [N, C, 2]
    vis:  [N, C]
    """
    pred = np.asarray(pred, dtype=np.float32)
    gt = np.asarray(gt, dtype=np.float32)
    vis = np.asarray(vis) > 0

    dx = pred[..., 0] - gt[..., 0]
    dy = pred[..., 1] - gt[..., 1]
    radial = np.sqrt(dx ** 2 + dy ** 2)

    valid_dx = dx[vis]
    valid_dy = dy[vis]
    valid_radial = radial[vis]

    return valid_dx, valid_dy, valid_radial


def keypoint_metrics(pred, gt, vis, pck_thresholds=(2, 5, 10, 20)):
    valid_dx, valid_dy, err = _valid_errors(pred, gt, vis)

    if err.size == 0:
        out = {
            "num_valid_points": 0,
            "mre": None,
            "auc": None,
            "mean_radial_error": None,
            "rmse": None,
            "mae_x": None,
            "mae_y": None,
            "median_error": None,
            "std_error": None,
            "max_error": None,
        }
        for t in pck_thresholds:
            out[f"pck@{t}px"] = None
        return _add_required_aliases(out)

    out = {
        "num_valid_points": int(err.size),

        # MRE = Mean Radial Error，关键点定位最常用
        "mre": float(np.mean(err)),
        "mean_radial_error": float(np.mean(err)),

        # RMSE：径向误差的均方根
        "rmse": float(np.sqrt(np.mean(err ** 2))),

        # AUC：0~10px PCK曲线下的归一化面积
        "auc": _pck_auc(err, max_threshold=10),

        # x/y方向平均绝对误差
        "mae_x": float(np.mean(np.abs(valid_dx))),
        "mae_y": float(np.mean(np.abs(valid_dy))),

        # 中位误差和标准差
        "median_error": float(np.median(err)),
        "std_error": float(np.std(err)),
        "max_error": float(np.max(err)),
    }

    for t in pck_thresholds:
        out[f"pck@{t}px"] = float(np.mean(err <= t))

    return _add_required_aliases(out)


def per_class_metrics(pred, gt, vis, labels, pck_thresholds=(2, 5, 10, 20)):
    pred = np.asarray(pred, dtype=np.float32)
    gt = np.asarray(gt, dtype=np.float32)
    vis = np.asarray(vis) > 0

    results = {}

    for ci, lab in enumerate(labels):
        valid = vis[:, ci]

        if valid.sum() == 0:
            cls_out = {
                "num_valid_points": 0,
                "mre": None,
                "auc": None,
                "mean_radial_error": None,
                "rmse": None,
                "mae_x": None,
                "mae_y": None,
                "median_error": None,
                "std_error": None,
                "max_error": None,
            }
            for t in pck_thresholds:
                cls_out[f"pck@{t}px"] = None
            results[str(lab)] = _add_required_aliases(cls_out)
            continue

        dx = pred[:, ci, 0] - gt[:, ci, 0]
        dy = pred[:, ci, 1] - gt[:, ci, 1]
        err = np.sqrt(dx ** 2 + dy ** 2)

        dx = dx[valid]
        dy = dy[valid]
        err = err[valid]

        cls_out = {
            "num_valid_points": int(err.size),
            "mre": float(np.mean(err)),
            "mean_radial_error": float(np.mean(err)),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "auc": _pck_auc(err, max_threshold=10),
            "mae_x": float(np.mean(np.abs(dx))),
            "mae_y": float(np.mean(np.abs(dy))),
            "median_error": float(np.median(err)),
            "std_error": float(np.std(err)),
            "max_error": float(np.max(err)),
        }

        for t in pck_thresholds:
            cls_out[f"pck@{t}px"] = float(np.mean(err <= t))

        results[str(lab)] = _add_required_aliases(cls_out)

    return results
