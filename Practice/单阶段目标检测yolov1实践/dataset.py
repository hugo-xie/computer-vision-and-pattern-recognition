"""PASCAL VOC 2007 目标检测数据集 + YOLOv1 SxS 网格编码（与 rcnn_det/ 同源）

目录结构（download_data.py 下载解压后即是这样）：
    data/VOCdevkit/VOC2007/
        JPEGImages/       000001.jpg ...
        Annotations/      000001.xml ...
        ImageSets/Main/   train.txt / val.txt / trainval.txt / test.txt

YOLOv1 网格负责规则（对照课件第 40-41 页）：
  - 把整张图划分为 S x S 个格子（默认 S = 7）
  - 目标中心 (cx, cy) 落在哪个格子 (row, col)，就由哪个格子负责预测它
  - 每个格子的真值向量为 [dx, dy, w, h, obj, one_hot(C)]，共 5 + C 维：
      * dx, dy ∈ [0, 1]：中心点相对该格子左上角的偏移
      * w, h   ∈ (0, 1]：宽高相对整张图的比例
      * obj    ∈ {0, 1}：该格是否负责一个目标
  - 注意：一个格子只能放一个目标（课件第 45 页的短板），若多个目标中心落入同一格，保留面积较大者。
"""
import os
import random
import xml.etree.ElementTree as ET

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

VOC_ALL_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]

# 与 rcnn_det/ 保持完全相同的默认简易 3 类，方便横向对比
DEFAULT_CLASSES = ["car", "cat", "dog"]

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def parse_classes(classes_arg):
    if isinstance(classes_arg, (list, tuple)):
        return list(classes_arg)
    s = str(classes_arg).strip().lower()
    if s in ("", "default", "mini", "simple"):
        return list(DEFAULT_CLASSES)
    if s == "all":
        return list(VOC_ALL_CLASSES)
    names = [c.strip() for c in s.split(",") if c.strip()]
    for c in names:
        if c not in VOC_ALL_CLASSES:
            raise ValueError("未知 VOC 类别 '%s'，可选：%s" % (c, ", ".join(VOC_ALL_CLASSES)))
    return names


def to_tensor(img):
    """PIL RGB -> 标准化后的 float 张量 [3, H, W]"""
    x = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def denorm_image(x):
    """标准化张量 [3, H, W] -> PIL RGB 图像"""
    arr = x.detach().cpu().numpy().transpose(1, 2, 0) * STD + MEAN
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def parse_voc_xml(xml_path, class_to_id, skip_difficult=True):
    """读取 VOC XML，返回 boxes [N,4] 与 labels [N]（0..C-1）"""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    boxes, labels = [], []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip().lower()
        if name not in class_to_id:
            continue
        diff_node = obj.find("difficult")
        if skip_difficult and diff_node is not None and int(diff_node.text) == 1:
            continue
        bb = obj.find("bndbox")
        x1 = float(bb.find("xmin").text) - 1.0
        y1 = float(bb.find("ymin").text) - 1.0
        x2 = float(bb.find("xmax").text) - 1.0
        y2 = float(bb.find("ymax").text) - 1.0
        if x2 > x1 + 1.0 and y2 > y1 + 1.0:
            boxes.append([x1, y1, x2, y2])
            labels.append(class_to_id[name])
    if not boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.array(boxes, dtype=np.float32), np.array(labels, dtype=np.int64)


def read_voc_split(root, split, val_ratio=0.1, seed=0):
    """与 rcnn_det/ 完全一致的划分方式"""
    main_dir = os.path.join(root, "ImageSets", "Main")
    has_test = os.path.isfile(os.path.join(main_dir, "test.txt"))

    def _read_lines(fname):
        with open(os.path.join(main_dir, fname)) as f:
            return [line.strip().split()[0] for line in f if line.strip()]

    if split == "test":
        if has_test:
            return _read_lines("test.txt")
        print("[提示] 未找到官方 test.txt（可能仅下载了 trainval），改用 val.txt 作为测试集")
        return _read_lines("val.txt")

    base_file = "trainval.txt" if has_test else "train.txt"
    names = sorted(_read_lines(base_file))
    rng = random.Random(seed)
    rng.shuffle(names)
    n_val = max(1, int(len(names) * val_ratio))
    return names[n_val:] if split == "train" else names[:n_val]


def encode_yolo_target(boxes, labels, img_size, S=7, C=3):
    """把单张图的真值框编码为 YOLOv1 网格真值张量 [S, S, 5 + C]（对照课件第 40-41 页）。
    通道排布：
      0: dx  (中心 x 相对格子左上角，范围 [0, 1])
      1: dy  (中心 y 相对格子左上角，范围 [0, 1])
      2: w   (宽占整图比例，范围 (0, 1])
      3: h   (高占整图比例，范围 (0, 1])
      4: obj (1 表示该格子负责一个目标，0 表示无目标)
      5..5+C-1: 类别 one-hot 向量
    """
    target = np.zeros((S, S, 5 + C), dtype=np.float32)
    cell_area = np.zeros((S, S), dtype=np.float32)

    for box, cls_id in zip(boxes, labels):
        x1, y1, x2, y2 = box
        bw = max((x2 - x1) / float(img_size), 1e-4)
        bh = max((y2 - y1) / float(img_size), 1e-4)
        cx = 0.5 * (x1 + x2) / float(img_size)
        cy = 0.5 * (y1 + y2) / float(img_size)

        col = min(S - 1, max(0, int(cx * S)))
        row = min(S - 1, max(0, int(cy * S)))
        dx = float(np.clip(cx * S - col, 0.0, 1.0))
        dy = float(np.clip(cy * S - row, 0.0, 1.0))

        area = bw * bh
        # 若该格子已被占用（同格冲突），保留面积更大的目标
        if target[row, col, 4] == 0.0 or area > cell_area[row, col]:
            target[row, col, :] = 0.0
            target[row, col, 0] = dx
            target[row, col, 1] = dy
            target[row, col, 2] = min(bw, 1.0)
            target[row, col, 3] = min(bh, 1.0)
            target[row, col, 4] = 1.0
            target[row, col, 5 + int(cls_id)] = 1.0
            cell_area[row, col] = area

    return torch.from_numpy(target)


class VOCYoloDataset(Dataset):
    """PASCAL VOC 2007 的 YOLOv1 数据集封装"""

    def __init__(self, root, split="train", img_size=224, grid_size=7, classes=None, augment=None):
        self.root = root
        self.split = split
        self.size = img_size
        self.S = grid_size
        self.classes = parse_classes(classes if classes is not None else DEFAULT_CLASSES)
        self.C = len(self.classes)
        # YOLOv1 没有“背景类”通道（有无物体由 conf 负责），类别编号为 0..C-1
        self.class_to_id = {c: i for i, c in enumerate(self.classes)}
        self.augment = (split == "train") if augment is None else augment

        raw_names = read_voc_split(root, split)
        self.samples = []
        skip_diff = (split == "train")
        for name in raw_names:
            xml_path = os.path.join(root, "Annotations", name + ".xml")
            if not os.path.isfile(xml_path):
                continue
            boxes, labels = parse_voc_xml(xml_path, self.class_to_id, skip_difficult=skip_diff)
            if len(boxes) > 0:
                self.samples.append((name, boxes, labels))

    def __len__(self):
        return len(self.samples)

    def _random_crop(self, img, boxes, labels):
        W, H = img.size
        s = random.uniform(0.7, 1.0) ** 0.5
        cw, ch = int(W * s), int(H * s)
        x0 = random.randint(0, max(W - cw, 0))
        y0 = random.randint(0, max(H - ch, 0))

        cx = 0.5 * (boxes[:, 0] + boxes[:, 2])
        cy = 0.5 * (boxes[:, 1] + boxes[:, 3])
        inside = (cx >= x0) & (cx <= x0 + cw) & (cy >= y0) & (cy <= y0 + ch)
        if not np.any(inside):
            return img, boxes, labels

        nb = boxes[inside].copy()
        nb[:, [0, 2]] = np.clip(nb[:, [0, 2]] - x0, 0, cw)
        nb[:, [1, 3]] = np.clip(nb[:, [1, 3]] - y0, 0, ch)
        valid = ((nb[:, 2] - nb[:, 0]) > 4.0) & ((nb[:, 3] - nb[:, 1]) > 4.0)
        if not np.any(valid):
            return img, boxes, labels
        return img.crop((x0, y0, x0 + cw, y0 + ch)), nb[valid], labels[inside][valid]

    def __getitem__(self, i):
        name, boxes, labels = self.samples[i]
        boxes = boxes.copy()
        labels = labels.copy()
        img = Image.open(os.path.join(self.root, "JPEGImages", name + ".jpg")).convert("RGB")
        orig_w, orig_h = img.size

        if self.augment:
            if random.random() < 0.5:
                img, boxes, labels = self._random_crop(img, boxes, labels)
            if random.random() < 0.5:
                W, _ = img.size
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                boxes[:, [0, 2]] = W - boxes[:, [2, 0]]

        cur_w, cur_h = img.size
        sx = self.size / float(cur_w)
        sy = self.size / float(cur_h)
        img = img.resize((self.size, self.size), Image.BILINEAR)
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]] * sx, 0.0, float(self.size))
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]] * sy, 0.0, float(self.size))

        x = to_tensor(img)
        if self.augment:
            x = x * random.uniform(0.85, 1.15) + random.uniform(-0.15, 0.15)

        yolo_target = encode_yolo_target(boxes, labels, self.size, S=self.S, C=self.C)
        raw_target = {
            "boxes": torch.from_numpy(boxes.astype(np.float32)),
            "labels": torch.from_numpy(labels.astype(np.int64)),
            "name": name,
            "orig_size": (orig_w, orig_h),
        }
        return x, yolo_target, raw_target


def yolo_collate(batch):
    """堆叠图像与固定维度的 SxS 网格真值，同时保留变长原始真值框供 mAP 评估"""
    images = torch.stack([b[0] for b in batch], dim=0)
    yolo_targets = torch.stack([b[1] for b in batch], dim=0)
    raw_targets = [b[2] for b in batch]
    return images, yolo_targets, raw_targets
