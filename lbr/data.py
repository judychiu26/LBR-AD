"""Datasets and preprocessing.

Two layouts are supported:

* Real-IAD layout (Real-IAD, Real-IAD Variety):
      <root>/realiad_jsons/realiad_jsons/<category>.json
      <root>/realiad_1024/<category>/...
* Folder layout (MVTec AD, VisA, MPDD, BTAD, MVTec AD 2, ADNet, MANTA-Tiny):
      <root>/<category>/train/good/*.png
      <root>/<category>/test/<good|defect type>/*.png
      <root>/<category>/ground_truth/<defect type>/<stem>[_mask].png
  For MVTec AD 2, the public test images with their masks are arranged in the
  same way (test/good, test/bad, ground_truth/bad).

Every image is resized to `resize` x `resize` and center-cropped to `crop`.
The baseline uses 512 -> 448 and LBR 1024 -> 896, so both crops cover the same
central 87.5% of the image.
"""

import json
import os

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

REALIAD_CATEGORIES = [
    "audiojack", "bottle_cap", "button_battery", "end_cap", "eraser", "fire_hood", "mint", "mounts", "pcb",
    "phone_battery", "plastic_nut", "plastic_plug", "porcelain_doll", "regulator", "rolled_strip_base",
    "sim_card_set", "switch", "tape", "terminalblock", "toothbrush", "toy", "toy_brick", "transistor1", "usb",
    "usb_adaptor", "u_block", "vcpill", "wooden_beads", "woodstick", "zipper",
]
FOLDER_CATEGORIES = {
    "mvtec": ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut", "pill", "screw",
              "tile", "toothbrush", "transistor", "wood", "zipper"],
    "visa": ["candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1", "macaroni2", "pcb1", "pcb2", "pcb3",
             "pcb4", "pipe_fryum"],
    "mpdd": ["bracket_black", "bracket_brown", "bracket_white", "connector", "metal_plate", "tubes"],
    "btad": ["01", "02", "03"],
    "mvtec2": ["can", "fabric", "fruit_jelly", "rice", "sheet_metal", "vial", "wallplugs", "walnuts"],
}
NORMAL_DIRS = ("good", "ok")
IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def get_transforms(resize, crop):
    """Image and mask transforms (resize, then center crop)."""
    image_tf = transforms.Compose([
        transforms.Resize((resize, resize)),
        transforms.ToTensor(),
        transforms.CenterCrop(crop),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)])
    mask_tf = transforms.Compose([
        transforms.Resize((resize, resize)),
        transforms.CenterCrop(crop),
        transforms.ToTensor()])
    return image_tf, mask_tf


CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")
# Category lists stored in configs/ (their order fixes the order of the training set).
LIST_FILES = {"variety": "variety_categories.txt", "adnet": "adnet_categories.txt", "manta": "manta_categories.txt"}


def category_list(dataset, root, list_file=None):
    if list_file is None and dataset in LIST_FILES:
        list_file = os.path.join(CONFIG_DIR, LIST_FILES[dataset])
    if list_file:
        return [l.strip() for l in open(list_file) if l.strip()]
    if dataset == "realiad":
        return list(REALIAD_CATEGORIES)
    if dataset in FOLDER_CATEGORIES:
        return list(FOLDER_CATEGORIES[dataset])
    raise ValueError(f"{dataset}: pass --category_list (one category, i.e. sub-folder, per line)")


def is_realiad_layout(dataset):
    return dataset in ("realiad", "variety")


# ------------------------------------------------------------------ Real-IAD layout
class RealIADSplit:
    """Image paths, mask paths, labels and defect types of one category/split."""

    def __init__(self, root, category, phase, nomask=None):
        with open(os.path.join(root, "realiad_jsons", "realiad_jsons", category + ".json")) as f:
            samples = json.load(f)[phase]
        base = os.path.join(root, "realiad_1024", category)
        self.img_paths, self.gt_paths, self.labels, self.types = [], [], [], []
        for s in samples:
            path = os.path.join(base, s["image_path"])
            label = s["anomaly_class"] != "OK"
            if label and nomask is not None and path in nomask:
                label = False                         # Real-IAD Variety: image without a defect mask counts as normal
            self.img_paths.append(path)
            self.gt_paths.append(os.path.join(base, s["mask_path"]) if label else None)
            self.labels.append(label)
            self.types.append(s["anomaly_class"])


class RealIADTrain(torch.utils.data.Dataset):
    def __init__(self, root, category, transform):
        self.img_paths = np.array(RealIADSplit(root, category, "train").img_paths)
        if len(self.img_paths) == 0:
            raise FileNotFoundError(f"no training images for {category} in {root}")
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, i):
        return self.transform(Image.open(str(self.img_paths[i])).convert("RGB"))


# -------------------------------------------------------------------- folder layout
def _list_images(directory):
    if not os.path.isdir(directory):
        return []
    return sorted(os.path.join(directory, n) for n in os.listdir(directory)
                  if os.path.splitext(n)[1].lower() in IMG_EXTS)


def _find_mask(gt_dir, img_path):
    """<stem>_mask.<ext> or <stem>.<ext>; upper-case extensions are tried last (ADNet)."""
    if not os.path.isdir(gt_dir):
        return None
    stem = os.path.splitext(os.path.basename(img_path))[0]
    for exts in (IMG_EXTS, tuple(e.upper() for e in IMG_EXTS)):
        for cand in (stem + "_mask", stem):
            for ext in exts:
                p = os.path.join(gt_dir, cand + ext)
                if os.path.exists(p):
                    return p
    return None


class FolderSplit:
    def __init__(self, root, category, phase, dataset):
        train_dir, test_dir, normal_names = "train", "test", NORMAL_DIRS
        croot = os.path.join(root, category)
        self.img_paths, self.gt_paths, self.labels, self.types = [], [], [], []
        if phase == "train":
            for sub in sorted(os.listdir(os.path.join(croot, train_dir))):
                if sub.lower() in normal_names:
                    self.img_paths += _list_images(os.path.join(croot, train_dir, sub))
            self.labels = [False] * len(self.img_paths)
            return
        img_root = os.path.join(croot, test_dir)
        for sub in sorted(os.listdir(img_root)):
            if not os.path.isdir(os.path.join(img_root, sub)):
                continue
            normal = sub.lower() in normal_names
            for p in _list_images(os.path.join(img_root, sub)):
                m = None if normal else _find_mask(os.path.join(croot, "ground_truth", sub), p)
                if not normal and m is None:
                    raise FileNotFoundError(f"no mask for {p}")
                self.img_paths.append(p)
                self.gt_paths.append(m)
                self.labels.append(not normal)
                self.types.append(sub)


class FolderTrain(torch.utils.data.Dataset):
    def __init__(self, root, category, transform, dataset):
        self.img_paths = np.array(FolderSplit(root, category, "train", dataset).img_paths)
        if len(self.img_paths) == 0:
            raise FileNotFoundError(f"no training images for {category} in {root}")
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, i):
        return self.transform(Image.open(str(self.img_paths[i])).convert("RGB"))


# ---------------------------------------------------------------------- shared
def train_dataset(dataset, root, category, transform):
    if is_realiad_layout(dataset):
        return RealIADTrain(root, category, transform)
    return FolderTrain(root, category, transform, dataset)


class TestSet(torch.utils.data.Dataset):
    """Test images with their masks under the common protocol.

    The image is preprocessed with the model's own transform (448 or 896 crop);
    the mask always follows the 512 -> 448 path, so every model is scored against
    the same ground truth. Real-IAD masks are read as stored; folder-layout masks
    are converted to grayscale.
    """

    def __init__(self, dataset, root, category, image_tf, nomask=None):
        self.split = (RealIADSplit(root, category, "test", nomask) if is_realiad_layout(dataset)
                      else FolderSplit(root, category, "test", dataset))
        self.realiad = is_realiad_layout(dataset)
        self.image_tf = image_tf
        _, self.mask_tf = get_transforms(512, 448)

    def __len__(self):
        return len(self.split.img_paths)

    def __getitem__(self, i):
        s = self.split
        img = self.image_tf(Image.open(s.img_paths[i]).convert("RGB"))
        label = int(s.labels[i])
        if label == 0:
            gt = torch.zeros([1, 448, 448])
        else:
            m = Image.open(s.gt_paths[i])
            gt = self.mask_tf(m if self.realiad else m.convert("L"))
        return img, gt, label, i


class ImageList(torch.utils.data.Dataset):
    """Images (and optionally masks; None = normal) given as path lists."""

    def __init__(self, paths, transform, gt_paths=None, gt_transform=None):
        self.paths, self.transform, self.gt_paths, self.gt_transform = paths, transform, gt_paths, gt_transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x = self.transform(Image.open(self.paths[i]).convert("RGB"))
        if self.gt_paths is None:
            return x
        g = self.gt_paths[i]
        gt = torch.zeros([1, x.shape[-2], x.shape[-1]]) if g is None else self.gt_transform(Image.open(g))
        return x, gt


def load_nomask(root, list_file):
    """Real-IAD Variety: defective test images whose mask is empty (one path per
    line, relative to <root>/realiad_1024); they are evaluated as normal images."""
    return set(os.path.join(root, "realiad_1024", l.strip()) for l in open(list_file) if l.strip())
