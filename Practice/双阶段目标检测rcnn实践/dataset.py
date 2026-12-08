"""PASCAL VOC 2007 目标检测数据集

目录结构（download_data.py 下载解压后即是这样）：
    data/VOCdevkit/VOC2007/
        JPEGImages/       000001.jpg ...
        Annotations/      000001.xml ...   （PASCAL VOC XML 格式边界框与类别）
        ImageSets/Main/
            train.txt     官方训练集（2501 张）
            val.txt       官方验证集（2510 张）
            trainval.txt  官方训练+验证集（5011 张）
            test.txt      官方测试集（4952 张，若仅下载 trainval 则自动退回用 val.txt 作测试）

默认采用简易 3 类子集：car, cat, dog（目标清晰、多目标场景丰富、训练收敛快）；
也支持通过 --classes all 切换到完整 VOC 2007 的 20 个类别（与课件表格一致）。
"""
import os
import random
import xml.etree.ElementTree as ET

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from proposals import get_cached_proposals

VOC_ALL_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]

# 默认简易 3 类：类别差异明显、包含单目标与多目标街景、CPU/单卡可快速看到效果
DEFAULT_CLASSES = ["car", "cat", "dog"]

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def parse_classes(classes_arg):
    """解析 --classes 参数：'default' / 'all' / 逗号分隔类别名"""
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
    """读取单张 VOC XML 标注，返回 boxes [N,4] (float32) 与 labels [N] (int64, 1..C)"""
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
        # VOC 标注坐标为 1-based，转为 0-based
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
    """读取划分列表。
    - 若存在官方 test.txt：train/val 从 trainval.txt 按固定种子 9:1 划分，test 用 test.txt
    - 若仅下载了 trainval（无 test.txt）：train/val 从 train.txt 9:1 划分，test 用 val.txt
    """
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


class VOCDetectionDataset(Dataset):
    """PASCAL VOC 2007 目标检测数据集（供 R-CNN / Fast R-CNN / Faster R-CNN 共用）"""

    def __init__(
        self,
        root,
        split="train",
        img_size=320,
        classes=None,
        augment=None,
        use_proposals=False,
        num_proposals=180,
        proposal_cache=None,
    ):
        self.root = root
        self.split = split
        self.size = img_size
        self.classes = parse_classes(classes if classes is not None else DEFAULT_CLASSES)
        # 类别编号 1..C，0 保留给背景
        self.class_to_id = {c: i + 1 for i, c in enumerate(self.classes)}
        self.augment = (split == "train") if augment is None else augment
        self.use_proposals = use_proposals
        self.num_proposals = num_proposals
        self.proposal_cache = proposal_cache

        raw_names = read_voc_split(root, split)
        # 仅保留至少含有一个所选类别目标的图像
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

    def _random_crop(self, img, boxes, labels, proposals=None):
        """随机缩放裁剪（保留原图 70%~100% 面积），同步变换真值框与候选框"""
        W, H = img.size
        s = random.uniform(0.7, 1.0) ** 0.5
        cw, ch = int(W * s), int(H * s)
        x0 = random.randint(0, max(W - cw, 0))
        y0 = random.randint(0, max(H - ch, 0))

        # 检查哪些 GT 框中心落在裁剪区域内
        cx = 0.5 * (boxes[:, 0] + boxes[:, 2])
        cy = 0.5 * (boxes[:, 1] + boxes[:, 3])
        inside = (cx >= x0) & (cx <= x0 + cw) & (cy >= y0) & (cy <= y0 + ch)
        if not np.any(inside):
            return img, boxes, labels, proposals

        nb = boxes[inside].copy()
        nb[:, [0, 2]] = np.clip(nb[:, [0, 2]] - x0, 0, cw)
        nb[:, [1, 3]] = np.clip(nb[:, [1, 3]] - y0, 0, ch)
        valid = ((nb[:, 2] - nb[:, 0]) > 4.0) & ((nb[:, 3] - nb[:, 1]) > 4.0)
        if not np.any(valid):
            return img, boxes, labels, proposals

        img = img.crop((x0, y0, x0 + cw, y0 + ch))
        nb = nb[valid]
        nl = labels[inside][valid]

        if proposals is not None and len(proposals) > 0:
            np_props = proposals.copy()
            np_props[:, [0, 2]] = np.clip(np_props[:, [0, 2]] - x0, 0, cw)
            np_props[:, [1, 3]] = np.clip(np_props[:, [1, 3]] - y0, 0, ch)
            p_valid = ((np_props[:, 2] - np_props[:, 0]) > 6.0) & ((np_props[:, 3] - np_props[:, 1]) > 6.0)
            proposals = np_props[p_valid] if np.any(p_valid) else np.array([[0, 0, cw, ch]], dtype=np.float32)

        return img, nb, nl, proposals

    def __getitem__(self, i):
        name, boxes, labels = self.samples[i]
        boxes = boxes.copy()
        labels = labels.copy()
        img = Image.open(os.path.join(self.root, "JPEGImages", name + ".jpg")).convert("RGB")
        orig_w, orig_h = img.size

        proposals = None
        if self.use_proposals:
            proposals = get_cached_proposals(img, self.proposal_cache, name, self.num_proposals).copy()

        if self.augment:
            # 1) 随机裁剪
            if random.random() < 0.5:
                img, boxes, labels, proposals = self._random_crop(img, boxes, labels, proposals)
            # 2) 随机水平翻转（同步翻转框与候选框的 x 坐标）
            if random.random() < 0.5:
                W, _ = img.size
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                boxes[:, [0, 2]] = W - boxes[:, [2, 0]]
                if proposals is not None and len(proposals) > 0:
                    proposals[:, [0, 2]] = W - proposals[:, [2, 0]]

        # 缩放到统一输入尺寸 img_size x img_size，同步缩放所有框坐标
        cur_w, cur_h = img.size
        sx = self.size / float(cur_w)
        sy = self.size / float(cur_h)
        img = img.resize((self.size, self.size), Image.BILINEAR)
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]] * sx, 0.0, float(self.size))
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]] * sy, 0.0, float(self.size))

        if proposals is not None and len(proposals) > 0:
            proposals[:, [0, 2]] = np.clip(proposals[:, [0, 2]] * sx, 0.0, float(self.size))
            proposals[:, [1, 3]] = np.clip(proposals[:, [1, 3]] * sy, 0.0, float(self.size))
            prop_tensor = torch.from_numpy(proposals.astype(np.float32))
        else:
            prop_tensor = None

        x = to_tensor(img)
        if self.augment:
            # 3) 亮度/对比度轻微扰动（仅作用于图像，不动框）
            x = x * random.uniform(0.85, 1.15) + random.uniform(-0.15, 0.15)

        target = {
            "boxes": torch.from_numpy(boxes.astype(np.float32)),
            "labels": torch.from_numpy(labels.astype(np.int64)),
            "name": name,
            "orig_size": (orig_w, orig_h),
        }
        return x, target, prop_tensor


def detection_collate(batch):
    """目标检测自定义 collate：每张图的目标数量不固定，因此 targets/proposals 保持为 list"""
    images = torch.stack([b[0] for b in batch], dim=0)
    targets = [b[1] for b in batch]
    proposals = [b[2] for b in batch] if batch[0][2] is not None else None
    return images, targets, proposals
