"""R-CNN 家族统一测试与推理脚本（自动识别 R-CNN / Fast R-CNN / Faster R-CNN 权重）

用法示例：
    python test.py --model rcnn                                # 评估 checkpoints/rcnn/best.pt
    python test.py --model fast_rcnn                           # 评估 checkpoints/fast_rcnn/best.pt
    python test.py --model faster_rcnn                         # 评估 checkpoints/faster_rcnn/best.pt
    python test.py --ckpt checkpoints/faster_rcnn/best.pt --n-vis 10
    python test.py --model faster_rcnn --image path/to/cat.jpg # 对任意单张图片做检测

输出（默认 results/<model>/）：
    test_metrics.txt   mAP@0.5、各类别 AP/Precision/Recall、平均 TP-IoU、单张耗时与 FPS
    test_vis.png       若干测试样本：左 = 原图 + 真值框(绿) | 右 = 预测框(彩色 + 类别 + 分数)
    per_image.csv      每张测试图的 TP / FP / FN / F1 / 平均 IoU（用于误差分析）
    <stem>_det.png     单张图片预测结果
"""
import argparse
import os
import time

import numpy as np
import torch
from PIL import Image

from dataset import VOCDetectionDataset, denorm_image, to_tensor
from model import MODEL_CHOICES, build_model
from proposals import selective_search_proposals
from utils import draw_boxes, evaluate_detections, load_checkpoint, pick_device


def get_args():
    p = argparse.ArgumentParser(description="R-CNN / Fast R-CNN / Faster R-CNN 统一测试与推理脚本")
    p.add_argument("--model", default="faster_rcnn", choices=MODEL_CHOICES,
                   help="配合默认权重路径 checkpoints/<model>/best.pt 使用；若指定 --ckpt 则以权重内记录为准")
    p.add_argument("--ckpt", default="", help="权重文件路径（留空则自动用 checkpoints/<model>/best.pt）")
    p.add_argument("--data-root", default="data/VOCdevkit/VOC2007")
    p.add_argument("--out", default="", help="结果输出目录（留空则默认 results/<model>）")
    p.add_argument("--score-thr", type=float, default=0.3, help="可视化与单图预测的置信度阈值")
    p.add_argument("--map-score-thr", type=float, default=0.05, help="计算 mAP@0.5 时的低阈值（保留完整 PR 曲线）")
    p.add_argument("--nms-thr", type=float, default=0.45, help="NMS 的 IoU 阈值（课件第 18-19 页）")
    p.add_argument("--device", default="auto")
    p.add_argument("--n-vis", type=int, default=8, help="可视化多少张测试样本")
    p.add_argument("--subset", type=int, default=0, help="只测试前 N 张图（0=全部）")
    p.add_argument("--image", default=None, help="对单张图片做目标检测（不需要数据集）")
    return p.parse_args()


def load_model_from_ckpt(ckpt_path, device):
    ck = load_checkpoint(ckpt_path, map_location=device)
    cfg = ck["cfg"]
    model = build_model(
        cfg["model"],
        num_classes=len(cfg["classes"]),
        backbone=cfg.get("backbone", "simple"),
        base=cfg.get("base", 32),
        crop_size=cfg.get("crop_size", 64),
        pool_size=cfg.get("pool_size", 5),
        fc_dim=cfg.get("fc_dim", 256),
        pretrained=False,
    ).to(device).eval()
    model.load_state_dict(ck["model"])
    print("已加载 %s（模型: %s，第 %d 轮，验证 mAP@0.5 = %.4f）" % (
        ckpt_path, cfg["model"], ck["epoch"] + 1, ck.get("val_map", ck.get("best_map", 0.0))
    ))
    return model, cfg


@torch.no_grad()
def predict_single(model, cfg, img_path, out_dir, device, score_thr, nms_thr):
    img = Image.open(img_path).convert("RGB")
    orig_w, orig_h = img.size
    img_size = cfg["img_size"]
    classes = cfg["classes"]

    t0 = time.time()
    props = None
    prop_ms = 0.0
    if model.needs_proposals:
        raw_props = selective_search_proposals(img, max_proposals=cfg.get("num_proposals", 180))
        prop_ms = (time.time() - t0) * 1000.0
        scaled = raw_props.copy()
        scaled[:, [0, 2]] *= img_size / float(orig_w)
        scaled[:, [1, 3]] *= img_size / float(orig_h)
        props = [torch.from_numpy(scaled.astype(np.float32)).to(device)]

    x = to_tensor(img.resize((img_size, img_size), Image.BILINEAR))[None].to(device)
    t1 = time.time()
    det = model.predict(x, proposals=props, score_thr=score_thr, nms_thr=nms_thr)[0]
    model_ms = (time.time() - t1) * 1000.0

    # 将预测框从模型输入尺度映射回原图分辨率
    boxes = det["boxes"].cpu().clone()
    if len(boxes) > 0:
        boxes[:, [0, 2]] *= orig_w / float(img_size)
        boxes[:, [1, 3]] *= orig_h / float(img_size)
    labels = det["labels"].cpu()
    scores = det["scores"].cpu()

    vis = draw_boxes(img, boxes, labels, classes, scores=scores, title="%s (%d objs)" % (cfg["model"], len(boxes)))
    stem = os.path.splitext(os.path.basename(img_path))[0]
    save_path = os.path.join(out_dir, stem + "_det.png")
    vis.save(save_path)

    print("检测到 %d 个目标（候选耗时 %.1f ms，模型前向 %.1f ms），结果已保存: %s"
          % (len(boxes), prop_ms, model_ms, save_path))
    for k in range(len(boxes)):
        cname = classes[int(labels[k]) - 1]
        x1, y1, x2, y2 = boxes[k].tolist()
        print("  [%d] %-12s score=%.3f  box=(%.1f, %.1f, %.1f, %.1f)" % (k + 1, cname, float(scores[k]), x1, y1, x2, y2))


@torch.no_grad()
def evaluate_dataset(model, cfg, args, out_dir, device):
    img_size = cfg["img_size"]
    classes = cfg["classes"]
    # 测试时不读取离线缓存，直接实时计时候选框耗时，真实对比三代方法速度（课件第 32, 36 页）
    test_set = VOCDetectionDataset(
        args.data_root, "test", img_size=img_size, classes=classes,
        augment=False, use_proposals=False,
    )
    if args.subset > 0:
        test_set.samples = test_set.samples[: args.subset]
    print("测试集 %d 张，类别: %s" % (len(test_set), ", ".join(classes)))

    all_preds, all_gts = [], []
    vis_rows = []
    prop_times, model_times = [], []

    for idx in range(len(test_set)):
        x, target, _ = test_set[idx]
        x_in = x[None].to(device)

        props = None
        if model.needs_proposals:
            img_pil = denorm_image(x)
            t_p0 = time.time()
            raw_p = selective_search_proposals(img_pil, max_proposals=cfg.get("num_proposals", 180))
            prop_times.append((time.time() - t_p0) * 1000.0)
            props = [torch.from_numpy(raw_p.astype(np.float32)).to(device)]
        else:
            prop_times.append(0.0)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t_m0 = time.time()
        det = model.predict(x_in, proposals=props, score_thr=args.map_score_thr, nms_thr=args.nms_thr)[0]
        if device.type == "cuda":
            torch.cuda.synchronize()
        model_times.append((time.time() - t_m0) * 1000.0)

        pr_cpu = {
            "boxes": det["boxes"].cpu(),
            "labels": det["labels"].cpu(),
            "scores": det["scores"].cpu(),
        }
        gt_cpu = {"boxes": target["boxes"].cpu(), "labels": target["labels"].cpu()}
        all_preds.append(pr_cpu)
        all_gts.append(gt_cpu)

        if len(vis_rows) < args.n_vis:
            base_img = denorm_image(x)
            left = draw_boxes(base_img, gt_cpu["boxes"], gt_cpu["labels"], classes, title="GT (%s)" % target["name"], gt_style=True)
            keep = pr_cpu["scores"] >= args.score_thr
            right = draw_boxes(
                base_img, pr_cpu["boxes"][keep], pr_cpu["labels"][keep], classes,
                scores=pr_cpu["scores"][keep], title="%s (thr=%.2f)" % (cfg["model"], args.score_thr),
            )
            vis_rows.append(np.concatenate([np.asarray(left), np.asarray(right)], axis=1))

        if (idx + 1) % 100 == 0 or idx + 1 == len(test_set):
            print("  已评估 %d/%d 张..." % (idx + 1, len(test_set)), flush=True)

    # 1) mAP@0.5 用低阈值预测计算完整 PR 曲线下面积
    res_map = evaluate_detections(all_preds, all_gts, classes, iou_thr=0.5)
    # 2) Precision / Recall / 逐图误差分析按 --score-thr 统计
    thr_preds = []
    for pr in all_preds:
        keep = pr["scores"] >= args.score_thr
        thr_preds.append({
            "boxes": pr["boxes"][keep],
            "labels": pr["labels"][keep],
            "scores": pr["scores"][keep],
        })
    res_thr = evaluate_detections(thr_preds, all_gts, classes, iou_thr=0.5)

    avg_prop_ms = float(np.mean(prop_times)) if prop_times else 0.0
    avg_model_ms = float(np.mean(model_times)) if model_times else 0.0
    avg_total_ms = avg_prop_ms + avg_model_ms
    fps = 1000.0 / max(avg_total_ms, 1e-6)

    lines = [
        "模型              : %s（backbone=%s, img_size=%d）" % (cfg["model"], cfg.get("backbone", "simple"), img_size),
        "测试图像数        : %d" % len(test_set),
        "mAP@0.5           : %.4f" % res_map["mAP"],
        "平均 TP-IoU (@%.2f): %.4f" % (args.score_thr, res_thr["mean_tp_iou"]),
        "总计 TP / FP / FN : %d / %d / %d（score_thr=%.2f）"
        % (res_thr["total_tp"], res_thr["total_fp"], res_thr["total_fn"], args.score_thr),
        "平均耗时 / 张     : %.1f ms（候选 %.1f ms + 网络 %.1f ms）| %.2f FPS"
        % (avg_total_ms, avg_prop_ms, avg_model_ms, fps),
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
    with open(os.path.join(out_dir, "test_metrics.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")

    with open(os.path.join(out_dir, "per_image.csv"), "w", encoding="utf-8") as f:
        f.write("name,gt,pred,tp,fp,fn,f1,mean_iou\n")
        for (name, _, _), st in zip(test_set.samples, res_thr["per_image"]):
            f.write("%s,%d,%d,%d,%d,%d,%.4f,%.4f\n"
                    % (name, st["gt"], st["pred"], st["tp"], st["fp"], st["fn"], st["f1"], st["mean_iou"]))

    if vis_rows:
        vis_path = os.path.join(out_dir, "test_vis.png")
        Image.fromarray(np.concatenate(vis_rows, axis=0)).save(vis_path)
        print("可视化已保存: %s（每行：原图+真值框 | 预测框）" % vis_path)


def main():
    args = get_args()
    device = pick_device(args.device)
    ckpt_path = args.ckpt if args.ckpt else os.path.join("checkpoints", args.model, "best.pt")
    model, cfg = load_model_from_ckpt(ckpt_path, device)
    out_dir = args.out if args.out else os.path.join("results", cfg["model"])
    os.makedirs(out_dir, exist_ok=True)

    if args.image:
        predict_single(model, cfg, args.image, out_dir, device, args.score_thr, args.nms_thr)
    else:
        evaluate_dataset(model, cfg, args, out_dir, device)


if __name__ == "__main__":
    main()
