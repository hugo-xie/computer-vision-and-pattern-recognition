"""目标检测通用工具（对照第8章课件）

涵盖：
  - 两种框格式互转：(x1, y1, x2, y2) <-> (cx, cy, w, h)         [第 4 页]
  - IoU 计算：交集面积 / 并集面积                                [第 17 页]
  - NMS 非极大值抑制：按分数降序保留最高分框并抑制高重合框        [第 18-19 页]
  - 边界框偏移编解码：(dx, dy, dw, dh)                           [第 29, 31, 34 页]
  - Smooth L1 损失：对离群点更稳健的回归损失                     [第 31 页]
  - AP / mAP@0.5 评估指标：Precision / Recall / PR 曲线下面积    [第 20 页]
  - 设备选择与检测框绘制
"""
import inspect
import numpy as np
import torch
from PIL import Image, ImageDraw

# 调色板（用于给不同类别的检测框上色）
PALETTE = [
    (230, 57, 70),    # 红
    (29, 132, 181),   # 蓝
    (42, 157, 143),   # 青绿
    (233, 196, 106),  # 金黄
    (244, 162, 97),   # 橙
    (138, 92, 246),   # 紫
    (236, 72, 153),   # 粉
    (16, 185, 129),   # 翠绿
]


# ---------------------------------------------------------------------------
# 1. 框格式转换与裁剪
# ---------------------------------------------------------------------------
def xyxy_to_cxcywh(boxes):
    """[N, 4] (x1, y1, x2, y2) -> (cx, cy, w, h)"""
    w = (boxes[:, 2] - boxes[:, 0]).clamp(min=1e-6)
    h = (boxes[:, 3] - boxes[:, 1]).clamp(min=1e-6)
    cx = boxes[:, 0] + 0.5 * w
    cy = boxes[:, 1] + 0.5 * h
    return torch.stack([cx, cy, w, h], dim=-1)


def cxcywh_to_xyxy(boxes):
    """[N, 4] (cx, cy, w, h) -> (x1, y1, x2, y2)"""
    cx, cy, w, h = boxes.unbind(dim=-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


def clip_boxes(boxes, width, height):
    """把框坐标限制在图像范围 [0, width] x [0, height] 内"""
    x1 = boxes[:, 0].clamp(0, width)
    y1 = boxes[:, 1].clamp(0, height)
    x2 = boxes[:, 2].clamp(0, width)
    y2 = boxes[:, 3].clamp(0, height)
    return torch.stack([x1, y1, x2, y2], dim=-1)


# ---------------------------------------------------------------------------
# 2. IoU 与 NMS（课件第 17-19 页）
# ---------------------------------------------------------------------------
def box_iou(boxes1, boxes2):
    """计算两组框之间的两两 IoU。
    boxes1: [N, 4], boxes2: [M, 4]，格式均为 (x1, y1, x2, y2)
    返回: [N, M] 的 IoU 矩阵，值域 [0, 1]
    """
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return boxes1.new_zeros((boxes1.shape[0], boxes2.shape[0]))
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)

    lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])  # 交集左上角 [N, M, 2]
    rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])  # 交集右下角 [N, M, 2]
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2[None, :] - inter
    return inter / union.clamp(min=1e-6)


def nms(boxes, scores, iou_thr=0.45):
    """纯 PyTorch 实现的非极大值抑制（四步循环，对照课件第 18 页）：
      1) 按分数从高到低排序
      2) 保留当前分数最高的框
      3) 删掉与它 IoU > iou_thr 的框
      4) 重复 2-3，直到没有框剩下
    返回保留框在原数组中的下标 LongTensor。
    """
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)
    order = scores.argsort(descending=True)
    keep = []
    while order.numel() > 0:
        i = order[0].item()
        keep.append(i)
        if order.numel() == 1:
            break
        ious = box_iou(boxes[i : i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thr]
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


def multiclass_nms(boxes, scores, labels, iou_thr=0.45, max_dets=100):
    """按类别分别做 NMS（不同类别的框互不抑制）"""
    if boxes.numel() == 0:
        return boxes, scores, labels
    keep_all = []
    for c in labels.unique():
        mask = labels == c
        idx = torch.nonzero(mask, as_tuple=False).squeeze(1)
        keep_c = nms(boxes[idx], scores[idx], iou_thr)
        keep_all.append(idx[keep_c])
    keep = torch.cat(keep_all, dim=0)
    # 按分数降序截断
    order = scores[keep].argsort(descending=True)[:max_dets]
    keep = keep[order]
    return boxes[keep], scores[keep], labels[keep]


# ---------------------------------------------------------------------------
# 3. 边界框偏移编解码与 Smooth L1 损失（课件第 29, 31, 34 页）
# ---------------------------------------------------------------------------
def encode_boxes(src_boxes, dst_boxes):
    """把目标框 dst_boxes 编码为相对参考框(候选框/锚框) src_boxes 的偏移 (dx, dy, dw, dh)：
        dx = (gx - px) / pw,  dy = (gy - py) / ph
        dw = log(gw / pw),    dh = log(gh / ph)
    """
    src = xyxy_to_cxcywh(src_boxes)
    dst = xyxy_to_cxcywh(dst_boxes)
    dx = (dst[:, 0] - src[:, 0]) / src[:, 2]
    dy = (dst[:, 1] - src[:, 1]) / src[:, 3]
    dw = torch.log((dst[:, 2] / src[:, 2]).clamp(min=1e-6))
    dh = torch.log((dst[:, 3] / src[:, 3]).clamp(min=1e-6))
    return torch.stack([dx, dy, dw, dh], dim=-1)


def decode_boxes(src_boxes, deltas):
    """用预测偏移 (dx, dy, dw, dh) 修正参考框 src_boxes，得到最终 (x1, y1, x2, y2)"""
    src = xyxy_to_cxcywh(src_boxes)
    dx, dy, dw, dh = deltas.unbind(dim=-1)
    # 限制指数范围，防止训练初期数值爆炸
    dw = dw.clamp(min=-4.0, max=4.0)
    dh = dh.clamp(min=-4.0, max=4.0)
    cx = src[:, 0] + dx * src[:, 2]
    cy = src[:, 1] + dy * src[:, 3]
    w = src[:, 2] * torch.exp(dw)
    h = src[:, 3] * torch.exp(dh)
    return cxcywh_to_xyxy(torch.stack([cx, cy, w, h], dim=-1))


def smooth_l1_loss(pred, target, beta=1.0, reduction="sum"):
    """Smooth L1 损失（课件第 31 页）：
        |x| < beta 时为 0.5 * x^2 / beta，否则为 |x| - 0.5 * beta
    相比 L2 损失，离群点不会被平方放大，框回归更稳定。
    """
    diff = torch.abs(pred - target)
    loss = torch.where(diff < beta, 0.5 * diff * diff / beta, diff - 0.5 * beta)
    if reduction == "sum":
        return loss.sum()
    if reduction == "mean":
        return loss.mean()
    return loss


# ---------------------------------------------------------------------------
# 4. AP 与 mAP@0.5 评估（课件第 20 页）
# ---------------------------------------------------------------------------
def _compute_ap(rec, prec):
    """计算 PR 曲线下的面积（单调包络插值积分，VOC 2010+ 标准做法）"""
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_detections(preds, gts, class_names, iou_thr=0.5):
    """评估整个验证/测试集的 AP 与 mAP@0.5。

    参数：
      preds: list of dict{"boxes": Tensor[M,4], "labels": Tensor[M], "scores": Tensor[M]}
             注意：labels 为前景类别编号 1..C（0 保留给背景）
      gts:   list of dict{"boxes": Tensor[K,4], "labels": Tensor[K]}
      class_names: 前景类别名称列表，长度为 C，对应 label 1..C

    返回 dict:
      mAP, per_class (list of dict), mean_tp_iou, total_tp, total_fp, total_fn, per_image
    """
    num_classes = len(class_names)
    per_class = []
    all_tp_ious = []

    for cid in range(1, num_classes + 1):
        # 收集该类别的所有真值框
        gt_by_img = {}
        n_gt = 0
        for img_idx, gt in enumerate(gts):
            mask = gt["labels"] == cid
            boxes = gt["boxes"][mask].detach().cpu()
            gt_by_img[img_idx] = {"boxes": boxes, "used": np.zeros(len(boxes), dtype=bool)}
            n_gt += len(boxes)

        # 收集该类别的所有预测框，按置信度从高到低排序
        det_img, det_score, det_box = [], [], []
        for img_idx, pr in enumerate(preds):
            mask = pr["labels"] == cid
            if mask.any():
                b = pr["boxes"][mask].detach().cpu()
                s = pr["scores"][mask].detach().cpu()
                for k in range(len(b)):
                    det_img.append(img_idx)
                    det_score.append(float(s[k]))
                    det_box.append(b[k])

        if len(det_score) == 0:
            per_class.append({
                "name": class_names[cid - 1],
                "ap": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "tp": 0,
                "fp": 0,
                "gt": n_gt,
            })
            continue

        order = np.argsort(-np.array(det_score))
        tp = np.zeros(len(order), dtype=np.float32)
        fp = np.zeros(len(order), dtype=np.float32)

        for rank, idx in enumerate(order):
            img_idx = det_img[idx]
            pbox = det_box[idx].unsqueeze(0)
            gt_info = gt_by_img[img_idx]
            if len(gt_info["boxes"]) == 0:
                fp[rank] = 1.0
                continue
            ious = box_iou(pbox, gt_info["boxes"])[0].numpy()
            best_j = int(np.argmax(ious))
            if ious[best_j] >= iou_thr and not gt_info["used"][best_j]:
                tp[rank] = 1.0
                gt_info["used"][best_j] = True
                all_tp_ious.append(float(ious[best_j]))
            else:
                fp[rank] = 1.0

        cum_tp = np.cumsum(tp)
        cum_fp = np.cumsum(fp)
        rec = cum_tp / max(n_gt, 1)
        prec = cum_tp / np.maximum(cum_tp + cum_fp, 1e-6)
        ap = _compute_ap(rec, prec) if n_gt > 0 else 0.0

        per_class.append({
            "name": class_names[cid - 1],
            "ap": ap,
            "precision": float(prec[-1]),
            "recall": float(rec[-1]) if n_gt > 0 else 0.0,
            "tp": int(cum_tp[-1]),
            "fp": int(cum_fp[-1]),
            "gt": n_gt,
        })

    valid_aps = [c["ap"] for c in per_class if c["gt"] > 0]
    mAP = float(np.mean(valid_aps)) if valid_aps else 0.0

    # 逐图统计（供 test.py 输出 per_image.csv 做误差分析）
    per_image = []
    for img_idx, (pr, gt) in enumerate(zip(preds, gts)):
        p_boxes, p_labels, p_scores = pr["boxes"].detach().cpu(), pr["labels"].detach().cpu(), pr["scores"].detach().cpu()
        g_boxes, g_labels = gt["boxes"].detach().cpu(), gt["labels"].detach().cpu()
        order = p_scores.argsort(descending=True)
        used = np.zeros(len(g_boxes), dtype=bool)
        img_tp, img_ious = 0, []
        for idx in order.tolist():
            if len(g_boxes) == 0:
                break
            ious = box_iou(p_boxes[idx : idx + 1], g_boxes)[0].numpy()
            same_cls = (g_labels == p_labels[idx]).numpy()
            ious = np.where(same_cls, ious, -1.0)
            best_j = int(np.argmax(ious))
            if ious[best_j] >= iou_thr and not used[best_j]:
                used[best_j] = True
                img_tp += 1
                img_ious.append(float(ious[best_j]))
        img_fp = len(p_boxes) - img_tp
        img_fn = len(g_boxes) - img_tp
        f1 = 2 * img_tp / max(2 * img_tp + img_fp + img_fn, 1)
        per_image.append({
            "gt": len(g_boxes),
            "pred": len(p_boxes),
            "tp": img_tp,
            "fp": img_fp,
            "fn": img_fn,
            "f1": f1,
            "mean_iou": float(np.mean(img_ious)) if img_ious else 0.0,
        })

    return {
        "mAP": mAP,
        "per_class": per_class,
        "mean_tp_iou": float(np.mean(all_tp_ious)) if all_tp_ious else 0.0,
        "total_tp": sum(c["tp"] for c in per_class),
        "total_fp": sum(c["fp"] for c in per_class),
        "total_fn": sum(c["gt"] - c["tp"] for c in per_class),
        "per_image": per_image,
    }


# ---------------------------------------------------------------------------
# 5. 设备选择、Checkpoint 安全加载与检测框可视化
# ---------------------------------------------------------------------------
def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")  # Apple 芯片
    return torch.device("cpu")


def load_checkpoint(path, map_location="cpu"):
    """兼容 PyTorch 1.x 与 PyTorch 2.6+ 的 torch.load"""
    sig = inspect.signature(torch.load)
    if "weights_only" in sig.parameters:
        return torch.load(path, map_location=map_location, weights_only=False)
    return torch.load(path, map_location=map_location)


def _text_size(draw, text):
    if hasattr(draw, "textbbox"):
        x0, y0, x1, y1 = draw.textbbox((0, 0), text)
        return x1 - x0, y1 - y0
    return draw.textsize(text)


def draw_boxes(img_pil, boxes, labels, class_names, scores=None, title=None, gt_style=False):
    """在 PIL 图像副本上绘制边界框与类别标签。
    labels 为前景类别编号 1..C。
    """
    canvas = img_pil.copy().convert("RGB")
    draw = ImageDraw.Draw(canvas)
    W, H = canvas.size

    if boxes is not None and len(boxes) > 0:
        if torch.is_tensor(boxes):
            boxes = boxes.detach().cpu().numpy()
        if torch.is_tensor(labels):
            labels = labels.detach().cpu().numpy()
        if scores is not None and torch.is_tensor(scores):
            scores = scores.detach().cpu().numpy()

        for k in range(len(boxes)):
            x1, y1, x2, y2 = [float(v) for v in boxes[k]]
            cid = int(labels[k])
            cname = class_names[cid - 1] if 1 <= cid <= len(class_names) else str(cid)
            color = (34, 197, 94) if gt_style else PALETTE[(cid - 1) % len(PALETTE)]
            text = "%s %.2f" % (cname, float(scores[k])) if scores is not None else cname

            # 粗边框（2 像素）
            for off in range(2):
                draw.rectangle([x1 - off, y1 - off, x2 + off, y2 + off], outline=color)

            tw, th = _text_size(draw, text)
            ty = max(0, int(y1) - th - 4)
            tx = max(0, min(int(x1), W - tw - 6))
            draw.rectangle([tx, ty, tx + tw + 4, ty + th + 3], fill=color)
            draw.text((tx + 2, ty + 1), text, fill=(255, 255, 255))

    if title:
        tw, th = _text_size(draw, title)
        draw.rectangle([4, 4, tw + 12, th + 10], fill=(15, 23, 42))
        draw.text((8, 6), title, fill=(255, 255, 255))
    return canvas
