"""YOLOv1 目标检测通用工具（对照第8章课件）

涵盖：
  - IoU 计算与 NMS 非极大值抑制                                  [第 17-19, 43 页]
  - AP / mAP@0.5 评估指标（与 rcnn_det/ 完全一致，便于公平对比）  [第 20, 44 页]
  - 设备选择、Checkpoint 加载与可视化（含 7x7 网格与目标中心红点）[第 40, 43 页]
"""
import inspect
import numpy as np
import torch
from PIL import Image, ImageDraw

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


def box_iou(boxes1, boxes2):
    """计算两组框 (x1, y1, x2, y2) 之间的两两 IoU，返回 [N, M]"""
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return boxes1.new_zeros((boxes1.shape[0], boxes2.shape[0]))
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)
    lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2[None, :] - inter
    return inter / union.clamp(min=1e-6)


def paired_iou(boxes1, boxes2):
    """逐元素计算成对框的 IoU，boxes1/boxes2 形状相同 [..., 4] (x1, y1, x2, y2)"""
    lt = torch.max(boxes1[..., :2], boxes2[..., :2])
    rb = torch.min(boxes1[..., 2:], boxes2[..., 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    area1 = (boxes1[..., 2] - boxes1[..., 0]).clamp(min=0) * (boxes1[..., 3] - boxes1[..., 1]).clamp(min=0)
    area2 = (boxes2[..., 2] - boxes2[..., 0]).clamp(min=0) * (boxes2[..., 3] - boxes2[..., 1]).clamp(min=0)
    union = area1 + area2 - inter
    return inter / union.clamp(min=1e-6)


def nms(boxes, scores, iou_thr=0.45):
    """四步循环 NMS（对照课件第 18 页）：排序 -> 留最高分 -> 抑制高 IoU 框 -> 循环"""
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
    """按类别分别做 NMS"""
    if boxes.numel() == 0:
        return boxes, scores, labels
    keep_all = []
    for c in labels.unique():
        mask = labels == c
        idx = torch.nonzero(mask, as_tuple=False).squeeze(1)
        keep_c = nms(boxes[idx], scores[idx], iou_thr)
        keep_all.append(idx[keep_c])
    keep = torch.cat(keep_all, dim=0)
    order = scores[keep].argsort(descending=True)[:max_dets]
    keep = keep[order]
    return boxes[keep], scores[keep], labels[keep]


def _compute_ap(rec, prec):
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_detections(preds, gts, class_names, iou_thr=0.5):
    """评估整个验证/测试集的 AP 与 mAP@0.5（类别编号 0..C-1）"""
    num_classes = len(class_names)
    per_class = []
    all_tp_ious = []

    for cid in range(num_classes):
        gt_by_img = {}
        n_gt = 0
        for img_idx, gt in enumerate(gts):
            mask = gt["labels"] == cid
            boxes = gt["boxes"][mask].detach().cpu()
            gt_by_img[img_idx] = {"boxes": boxes, "used": np.zeros(len(boxes), dtype=bool)}
            n_gt += len(boxes)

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
                "name": class_names[cid],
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
            "name": class_names[cid],
            "ap": ap,
            "precision": float(prec[-1]),
            "recall": float(rec[-1]) if n_gt > 0 else 0.0,
            "tp": int(cum_tp[-1]),
            "fp": int(cum_fp[-1]),
            "gt": n_gt,
        })

    valid_aps = [c["ap"] for c in per_class if c["gt"] > 0]
    mAP = float(np.mean(valid_aps)) if valid_aps else 0.0

    per_image = []
    for pr, gt in zip(preds, gts):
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


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_checkpoint(path, map_location="cpu"):
    sig = inspect.signature(torch.load)
    if "weights_only" in sig.parameters:
        return torch.load(path, map_location=map_location, weights_only=False)
    return torch.load(path, map_location=map_location)


def _text_size(draw, text):
    if hasattr(draw, "textbbox"):
        x0, y0, x1, y1 = draw.textbbox((0, 0), text)
        return x1 - x0, y1 - y0
    return draw.textsize(text)


def draw_boxes(img_pil, boxes, labels, class_names, scores=None, title=None,
               gt_style=False, grid_size=0, draw_centers=False):
    """在 PIL 图像副本上绘制边界框；可选叠加 SxS 网格线与目标中心红点（复现课件第 40 页）。
    注意：labels 为 0..C-1。
    """
    canvas = img_pil.copy().convert("RGB")
    draw = ImageDraw.Draw(canvas)
    W, H = canvas.size

    # 可选绘制 S x S 网格线
    if grid_size and grid_size > 1:
        for i in range(1, grid_size):
            gx = int(round(W * i / float(grid_size)))
            gy = int(round(H * i / float(grid_size)))
            draw.line([(gx, 0), (gx, H)], fill=(220, 220, 220), width=1)
            draw.line([(0, gy), (W, gy)], fill=(220, 220, 220), width=1)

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
            cname = class_names[cid] if 0 <= cid < len(class_names) else str(cid)
            color = (34, 197, 94) if gt_style else PALETTE[cid % len(PALETTE)]
            text = "%s %.2f" % (cname, float(scores[k])) if scores is not None else cname

            for off in range(2):
                draw.rectangle([x1 - off, y1 - off, x2 + off, y2 + off], outline=color)

            if draw_centers:
                cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                r = 3
                draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(239, 68, 68), outline=(255, 255, 255))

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
