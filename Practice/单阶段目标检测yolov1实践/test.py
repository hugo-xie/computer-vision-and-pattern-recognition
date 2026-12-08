"""测试 YOLOv1（含 7x7 网格中心点、NMS 前后对比可视化与测速）

用法示例：
    python test.py                                                 # 在测试集上评估 checkpoints/best.pt
    python test.py --data-root ../rcnn_det/data/VOCdevkit/VOC2007  # 复用 rcnn_det 数据集
    python test.py --ckpt checkpoints/best.pt --n-vis 10
    python test.py --image path/to/your_photo.jpg                  # 对任意一张图片做预测

输出（默认 results/ 目录）：
    test_metrics.txt   mAP@0.5、各类别 AP/Precision/Recall、平均 TP-IoU、单张耗时与 FPS
    test_vis.png       每行 3 列：真值+7x7网格与中心红点 | NMS前候选框 | NMS后最终预测框（对照课件第 40, 43 页）
    per_image.csv      每张测试图的 TP / FP / FN / F1 / 平均 IoU（用于误差分析）
    <stem>_det.png     单张图片预测结果
"""
import argparse
import os
import time

import numpy as np
import torch
from PIL import Image

from dataset import VOCYoloDataset, denorm_image, to_tensor
from model import YOLOv1, decode_yolo_predictions
from utils import draw_boxes, evaluate_detections, load_checkpoint, pick_device


def get_args():
    p = argparse.ArgumentParser(description="YOLOv1 测试与推理脚本")
    p.add_argument("--data-root", default="data/VOCdevkit/VOC2007")
    p.add_argument("--ckpt", default="checkpoints/best.pt")
    p.add_argument("--out", default="results")
    p.add_argument("--score-thr", type=float, default=0.25, help="可视化与单图预测的置信度阈值")
    p.add_argument("--map-score-thr", type=float, default=0.05, help="计算 mAP@0.5 时的低阈值")
    p.add_argument("--nms-thr", type=float, default=0.45, help="NMS 的 IoU 阈值")
    p.add_argument("--device", default="auto")
    p.add_argument("--n-vis", type=int, default=8, help="可视化多少张测试样本")
    p.add_argument("--subset", type=int, default=0, help="只测试前 N 张图（0=全部）")
    p.add_argument("--image", default=None, help="对单张图片做目标检测（不需要数据集）")
    return p.parse_args()


def load_model(ckpt_path, device):
    ck = load_checkpoint(ckpt_path, map_location=device)
    cfg = ck["cfg"]
    model = YOLOv1(
        num_classes=len(cfg["classes"]),
        S=cfg.get("grid_size", 7),
        B=cfg.get("num_boxes", 2),
        backbone=cfg.get("backbone", "simple"),
        base=cfg.get("base", 32),
        head_type=cfg.get("head", "conv"),
        hidden_dim=cfg.get("hidden_dim", 512),
        pretrained=False,
    ).to(device).eval()
    model.load_state_dict(ck["model"])
    print("已加载 %s（第 %d 轮，验证 mAP@0.5 = %.4f）"
          % (ckpt_path, ck["epoch"] + 1, ck.get("val_map", ck.get("best_map", 0.0))))
    return model, cfg


@torch.no_grad()
def predict_single(model, cfg, img_path, out_dir, device, score_thr, nms_thr):
    img = Image.open(img_path).convert("RGB")
    orig_w, orig_h = img.size
    img_size = cfg["img_size"]
    S, B = cfg.get("grid_size", 7), cfg.get("num_boxes", 2)
    classes = cfg["classes"]

    x = to_tensor(img.resize((img_size, img_size), Image.BILINEAR))[None].to(device)
    t0 = time.time()
    raw_out = model(x)
    det = decode_yolo_predictions(raw_out, orig_w, orig_h, S=S, B=B, score_thr=score_thr, nms_thr=nms_thr)[0]
    ms = (time.time() - t0) * 1000.0

    boxes = det["boxes"].cpu()
    labels = det["labels"].cpu()
    scores = det["scores"].cpu()

    vis = draw_boxes(img, boxes, labels, classes, scores=scores, title="YOLOv1 (%d objs)" % len(boxes))
    stem = os.path.splitext(os.path.basename(img_path))[0]
    save_path = os.path.join(out_dir, stem + "_det.png")
    vis.save(save_path)

    print("检测到 %d 个目标（耗时 %.1f ms），结果已保存: %s" % (len(boxes), ms, save_path))
    for k in range(len(boxes)):
        cname = classes[int(labels[k])]
        x1, y1, x2, y2 = boxes[k].tolist()
        print("  [%d] %-12s score=%.3f  box=(%.1f, %.1f, %.1f, %.1f)" % (k + 1, cname, float(scores[k]), x1, y1, x2, y2))


@torch.no_grad()
def evaluate_dataset(model, cfg, args, device):
    img_size = cfg["img_size"]
    S, B = cfg.get("grid_size", 7), cfg.get("num_boxes", 2)
    classes = cfg["classes"]

    test_set = VOCYoloDataset(
        args.data_root, "test", img_size=img_size, grid_size=S, classes=classes, augment=False
    )
    if args.subset > 0:
        test_set.samples = test_set.samples[: args.subset]
    print("测试集 %d 张，类别: %s" % (len(test_set), ", ".join(classes)))

    all_preds, all_gts = [], []
    vis_rows = []
    times_ms = []

    for idx in range(len(test_set)):
        x, _, raw_gt = test_set[idx]
        x_in = x[None].to(device)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        raw_out = model(x_in)
        det_map = decode_yolo_predictions(
            raw_out, img_size, img_size, S=S, B=B, score_thr=args.map_score_thr, nms_thr=args.nms_thr
        )[0]
        if device.type == "cuda":
            torch.cuda.synchronize()
        times_ms.append((time.time() - t0) * 1000.0)

        pr_cpu = {
            "boxes": det_map["boxes"].cpu(),
            "labels": det_map["labels"].cpu(),
            "scores": det_map["scores"].cpu(),
        }
        gt_cpu = {"boxes": raw_gt["boxes"].cpu(), "labels": raw_gt["labels"].cpu()}
        all_preds.append(pr_cpu)
        all_gts.append(gt_cpu)

        if len(vis_rows) < args.n_vis:
            base_img = denorm_image(x)
            # 第 1 列：真值框 + SxS 网格 + 目标中心红点（课件第 40 页）
            p1 = draw_boxes(
                base_img, gt_cpu["boxes"], gt_cpu["labels"], classes,
                title="GT + %dx%d Grid (%s)" % (S, S, raw_gt["name"]),
                gt_style=True, grid_size=S, draw_centers=True,
            )
            # 第 2 列：NMS 前（仅经阈值筛选，课件第 43 页）
            det_raw = decode_yolo_predictions(
                raw_out, img_size, img_size, S=S, B=B, score_thr=args.score_thr, apply_nms=False
            )[0]
            p2 = draw_boxes(
                base_img, det_raw["boxes"], det_raw["labels"], classes,
                scores=det_raw["scores"], title="Before NMS (%d)" % len(det_raw["boxes"]),
            )
            # 第 3 列：NMS 后最终结果（课件第 43 页）
            keep = pr_cpu["scores"] >= args.score_thr
            p3 = draw_boxes(
                base_img, pr_cpu["boxes"][keep], pr_cpu["labels"][keep], classes,
                scores=pr_cpu["scores"][keep], title="After NMS (%d)" % int(keep.sum()),
            )
            vis_rows.append(np.concatenate([np.asarray(p1), np.asarray(p2), np.asarray(p3)], axis=1))

        if (idx + 1) % 100 == 0 or idx + 1 == len(test_set):
            print("  已评估 %d/%d 张..." % (idx + 1, len(test_set)), flush=True)

    res_map = evaluate_detections(all_preds, all_gts, classes, iou_thr=0.5)
    thr_preds = []
    for pr in all_preds:
        keep = pr["scores"] >= args.score_thr
        thr_preds.append({
            "boxes": pr["boxes"][keep],
            "labels": pr["labels"][keep],
            "scores": pr["scores"][keep],
        })
    res_thr = evaluate_detections(thr_preds, all_gts, classes, iou_thr=0.5)

    avg_ms = float(np.mean(times_ms)) if times_ms else 0.0
    fps = 1000.0 / max(avg_ms, 1e-6)

    lines = [
        "模型              : YOLOv1（backbone=%s, %dx%d 网格, B=%d, img_size=%d）"
        % (cfg.get("backbone", "simple"), S, S, B, img_size),
        "测试图像数        : %d" % len(test_set),
        "mAP@0.5           : %.4f" % res_map["mAP"],
        "平均 TP-IoU (@%.2f): %.4f" % (args.score_thr, res_thr["mean_tp_iou"]),
        "总计 TP / FP / FN : %d / %d / %d（score_thr=%.2f）"
        % (res_thr["total_tp"], res_thr["total_fp"], res_thr["total_fn"], args.score_thr),
        "平均耗时 / 张     : %.1f ms | %.2f FPS（单次前向 + 解码 + NMS）" % (avg_ms, fps),
        "",
        "各类别指标（AP@0.5 按完整 PR 曲线；P/R 按 score_thr=%.2f）：" % args.score_thr,
        "%-14s %8s %8s %8s %6s %6s %6s" % ("类别", "AP@0.5", "Prec", "Recall", "TP", "FP", "GT"),
    ]
    for cm, ct in zip(res_map["per_class"], res_thr["per_class"]):
        lines.append("%-14s %8.4f %8.4f %8.4f %6d %6d %6d" % (
            cm["name"], cm["ap"], ct["precision"], ct["recall"], ct["tp"], ct["fp"], ct["gt"]
        ))

    txt = "\n".join(lines)
    print("\n" + txt)
    with open(os.path.join(args.out, "test_metrics.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")

    with open(os.path.join(args.out, "per_image.csv"), "w", encoding="utf-8") as f:
        f.write("name,gt,pred,tp,fp,fn,f1,mean_iou\n")
        for (name, _, _), st in zip(test_set.samples, res_thr["per_image"]):
            f.write("%s,%d,%d,%d,%d,%d,%.4f,%.4f\n"
                    % (name, st["gt"], st["pred"], st["tp"], st["fp"], st["fn"], st["f1"], st["mean_iou"]))

    if vis_rows:
        vis_path = os.path.join(args.out, "test_vis.png")
        Image.fromarray(np.concatenate(vis_rows, axis=0)).save(vis_path)
        print("可视化已保存: %s（每行：真值+网格中心 | NMS前 | NMS后）" % vis_path)


def main():
    args = get_args()
    os.makedirs(args.out, exist_ok=True)
    device = pick_device(args.device)
    model, cfg = load_model(args.ckpt, device)
    if args.image:
        predict_single(model, cfg, args.image, args.out, device, args.score_thr, args.nms_thr)
    else:
        evaluate_dataset(model, cfg, args, device)


if __name__ == "__main__":
    main()
