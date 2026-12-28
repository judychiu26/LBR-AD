"""Anomaly maps, image scores and metrics.

Anomaly map: 1 - cosine similarity between the encoder target and its
reconstruction for each of the two groups, upsampled to the input side and
averaged, then resized to 256 x 256 and smoothed with a 5 x 5 Gaussian (sigma 4).
Image score: mean of the top fraction `kappa` of the 256 x 256 map (1% by
default, i.e. 655 pixels; 0.1% gives 65 pixels). Metrics are computed per
category: image AUROC / AP / F1-max, pixel AUROC / AP / F1-max and AUPRO
(per-region overlap integrated up to a 30% false-positive rate).
"""

import math
from statistics import mean

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from skimage import measure
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score

MAP_SIZE = 256


def gaussian_kernel(kernel_size=5, sigma=4, channels=1):
    x_coord = torch.arange(kernel_size)
    x_grid = x_coord.repeat(kernel_size).view(kernel_size, kernel_size)
    y_grid = x_grid.t()
    xy_grid = torch.stack([x_grid, y_grid], dim=-1).float()
    m = (kernel_size - 1) / 2.0
    var = sigma ** 2.0
    k = (1.0 / (2.0 * math.pi * var)) * torch.exp(-torch.sum((xy_grid - m) ** 2.0, dim=-1) / (2 * var))
    k = (k / torch.sum(k)).view(1, 1, kernel_size, kernel_size).repeat(channels, 1, 1, 1)
    conv = torch.nn.Conv2d(channels, channels, kernel_size, groups=channels, bias=False, padding=kernel_size // 2)
    conv.weight.data = k
    conv.weight.requires_grad = False
    return conv


def raw_anomaly_map(en, de, out_size):
    """Mean over groups of 1 - cos(target, reconstruction), at the input resolution."""
    maps = []
    for e, d in zip(en, de):
        a = (1 - F.cosine_similarity(e, d)).unsqueeze(1)
        maps.append(F.interpolate(a, size=(out_size, out_size), mode="bilinear", align_corners=True))
    return torch.cat(maps, dim=1).mean(dim=1, keepdim=True)


def anomaly_map(en, de, input_size, smoother):
    am = raw_anomaly_map(en, de, input_size)
    return smoother(F.interpolate(am, size=MAP_SIZE, mode="bilinear", align_corners=False))


def image_score(am, kappa=0.01):
    flat = am.flatten(1)
    k = int(flat.shape[1] * kappa)
    return torch.sort(flat, dim=1, descending=True)[0][:, :k].mean(1)


def mask_to_map_grid(gt):
    """Nearest-neighbour resize of a mask batch to 256 x 256 as booleans."""
    g = F.interpolate(gt.float(), size=MAP_SIZE, mode="nearest").bool()
    return torch.max(g, dim=1, keepdim=True)[0] if g.shape[1] > 1 else g


def f1_score_max(y_true, y_score):
    precs, recs, _ = precision_recall_curve(y_true, y_score)
    f1s = 2 * precs * recs / (precs + recs + 1e-7)
    return f1s[:-1].max()


def compute_pro(masks, amaps, num_th=200):
    """Area under the per-region-overlap curve up to 30% FPR, normalized to [0, 1]."""
    assert amaps.ndim == 3 and masks.ndim == 3 and amaps.shape == masks.shape
    binary_amaps = np.zeros_like(amaps, dtype=bool)
    min_th, max_th = amaps.min(), amaps.max()
    if not np.isfinite(min_th) or not np.isfinite(max_th) or max_th <= min_th:
        return 0.0
    delta = (max_th - min_th) / max(1, num_th)
    if not np.isfinite(delta) or delta <= 0:
        return 0.0
    thresholds = np.arange(min_th, max_th, delta)
    if thresholds.size == 0:
        return 0.0
    inverse_masks = 1 - masks
    inverse_masks_sum = inverse_masks.sum()
    if inverse_masks_sum == 0:
        return 0.0
    rows = []
    for th in thresholds:
        binary_amaps[amaps <= th] = 0
        binary_amaps[amaps > th] = 1
        pros = []
        for binary_amap, mask in zip(binary_amaps, masks):
            for region in measure.regionprops(measure.label(mask)):
                tp = binary_amap[region.coords[:, 0], region.coords[:, 1]].sum()
                pros.append(tp / region.area)
        fpr = np.logical_and(inverse_masks, binary_amaps).sum() / inverse_masks_sum
        rows.append({"pro": mean(pros) if pros else 0.0, "fpr": fpr, "threshold": th})
    df = pd.DataFrame(rows, columns=["pro", "fpr", "threshold"])
    df = df[df["fpr"] < 0.3]
    if len(df) == 0:
        return 0.0
    fpr_max = df["fpr"].max()
    if not np.isfinite(fpr_max) or fpr_max <= 0:
        return 0.0
    df["fpr"] = df["fpr"] / fpr_max
    if len(df) < 2:
        return 0.0
    v = auc(df["fpr"], df["pro"])
    return float(v) if np.isfinite(v) else 0.0


METRICS = ["I_AUROC", "I_AP", "I_F1", "P_AUROC", "P_AP", "P_F1", "AUPRO"]


def category_metrics(labels, scores, gts, maps, with_pro=True):
    """labels [N], scores [N], gts [N,256,256] bool, maps [N,256,256] -> 7 metrics in [0, 1]."""
    g, p = gts.ravel(), maps.ravel()
    return [roc_auc_score(labels, scores), average_precision_score(labels, scores), f1_score_max(labels, scores),
            roc_auc_score(g, p), average_precision_score(g, p), f1_score_max(g, p),
            compute_pro(gts, maps) if with_pro else float("nan")]
