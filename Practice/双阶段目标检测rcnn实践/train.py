"""R-CNN 家族统一训练脚本（通过 --model 切换 R-CNN / Fast R-CNN / Faster R-CNN）

用法示例：
    python train.py --model rcnn                                # 训练 R-CNN
    python train.py --model fast_rcnn                           # 训练 Fast R-CNN
    python train.py --model faster_rcnn                         # 训练 Faster R-CNN（默认）
    python train.py --model faster_rcnn --classes all           # 使用完整 VOC2007 20 类
    python train.py --model fast_rcnn --epochs 8 --img-size 256 --base 16 --subset 200 --workers 0  # CPU 轻量试跑
    python train.py --model faster_rcnn --resume                # 从断点继续训练

输出（默认保存到 checkpoints/<model>/）：
    best.pt   验证集 mAP@0.5 最高的模型（test.py 默认加载它）
    last.pt   最近一轮（含优化器状态，可断点续训）
    log.csv   每轮的损失、验证 mAP@0.5 与耗时
"""
import argparse
import contextlib
import inspect
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import VOCDetectionDataset, detection_collate
from model import MODEL_CHOICES, build_model, count_params
from utils import evaluate_detections, load_checkpoint, pick_device


def get_args():
    p = argparse.ArgumentParser(description="R-CNN / Fast R-CNN / Faster R-CNN 统一训练脚本")
    p.add_argument("--model", default="faster_rcnn", choices=MODEL_CHOICES,
                   help="选择模型: rcnn / fast_rcnn / faster_rcnn")
    p.add_argument("--data-root", default="data/VOCdevkit/VOC2007", help="VOC2007 目录路径")
    p.add_argument("--classes", default="default",
                   help="类别设置: default(car,cat,dog) / all(20类) / 逗号分隔类别名如 person,car")
    p.add_argument("--out", default="", help="权重输出目录（留空则默认 checkpoints/<model>）")
    p.add_argument("--backbone", default="simple", choices=("simple", "resnet18"),
                   help="特征提取骨干: simple(纯PyTorch轻量CNN) / resnet18(需torchvision)")
    p.add_argument("--no-pretrained", action="store_true", help="使用 resnet18 时不加载 ImageNet 预训练权重")
    p.add_argument("--base", type=int, default=32, help="simple 骨干第一层通道数（16 轻量 / 32 标准 / 64 较大）")
    p.add_argument("--fc-dim", type=int, default=256, help="检测头全连接隐藏维度")
    p.add_argument("--img-size", type=int, default=320, help="输入缩放边长（建议为 16 的倍数，如 256 / 320 / 448）")
    p.add_argument("--crop-size", type=int, default=64, help="R-CNN 裁剪候选框后缩放到的边长（原论文 227）")
    p.add_argument("--pool-size", type=int, default=5, help="Fast/Faster R-CNN 的 RoI Pooling 输出尺寸（原论文 7）")
    p.add_argument("--num-proposals", type=int, default=180, help="R-CNN / Fast R-CNN 每张图的 Selective Search 候选框数")
    p.add_argument("--proposal-cache", default="data/proposals_cache", help="候选框磁盘缓存目录（空串表示不缓存）")
    p.add_argument("--roi-batch", type=int, default=0, help="每张图训练采样的 RoI 数量（0=自动：R-CNN 32 / 其余 64）")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--val-score-thr", type=float, default=0.05, help="验证计算 mAP 时的低置信度截断阈值")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default="auto", help="auto / cuda / mps / cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="从 <out>/last.pt 继续训练")
    p.add_argument("--time-limit", type=float, default=0, help="运行多少分钟后保存并退出（0=不限制）")
    p.add_argument("--subset", type=int, default=0, help="只用前 N 张训练图（0=全部），CPU 上快速试跑用")
    return p.parse_args()


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def make_loader(dataset, batch_size, shuffle, workers, pin, drop_last=False):
    kwargs = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": workers,
        "pin_memory": pin,
        "drop_last": drop_last,
        "collate_fn": detection_collate,
    }
    if workers > 0 and "persistent_workers" in inspect.signature(DataLoader.__init__).parameters:
        kwargs["persistent_workers"] = True
    return DataLoader(dataset, **kwargs)


def autocast_ctx(use_amp):
    if not use_amp:
        return contextlib.nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type="cuda")
    return torch.cuda.amp.autocast()


def move_targets(targets, device):
    return [
        {"boxes": t["boxes"].to(device), "labels": t["labels"].to(device), "name": t["name"]}
        for t in targets
    ]


def train_one_epoch(model, loader, device, optimizer, scaler=None, deadline=None):
    model.train()
    tot_loss, tot_cls, tot_loc, tot_rpn, n = 0.0, 0.0, 0.0, 0.0, 0
    use_amp = scaler is not None

    for step, (images, targets, proposals) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        targets_dev = move_targets(targets, device)
        props_dev = [p.to(device) for p in proposals] if proposals is not None else None

        optimizer.zero_grad()
        with autocast_ctx(use_amp):
            losses = model(images, targets_dev, proposals=props_dev)
            loss = losses["loss"]

        if not torch.isfinite(loss):
            print("    [警告] step %d 出现非有限损失，跳过该步" % step, flush=True)
            continue

        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()

        bs = images.size(0)
        tot_loss += loss.item() * bs
        tot_cls += losses["cls"].item() * bs
        tot_loc += losses["loc"].item() * bs
        if "rpn_cls" in losses:
            tot_rpn += (losses["rpn_cls"].item() + losses["rpn_loc"].item()) * bs
        n += bs

        if step % 30 == 0:
            extra = " rpn %.4f" % (tot_rpn / n) if "rpn_cls" in losses else ""
            print(
                "    step %4d/%d  loss %.4f (cls %.4f loc %.4f%s)"
                % (step, len(loader), loss.item(), losses["cls"].item(), losses["loc"].item(), extra),
                flush=True,
            )
        if deadline and time.time() > deadline:
            return tot_loss / max(n, 1), tot_cls / max(n, 1), tot_loc / max(n, 1), False

    return tot_loss / max(n, 1), tot_cls / max(n, 1), tot_loc / max(n, 1), True


@torch.no_grad()
def evaluate_val(model, loader, device, class_names, score_thr=0.05):
    model.eval()
    all_preds, all_gts = [], []
    for images, targets, proposals in loader:
        images = images.to(device, non_blocking=True)
        props_dev = [p.to(device) for p in proposals] if proposals is not None else None
        preds = model.predict(images, proposals=props_dev, score_thr=score_thr, nms_thr=0.45)
        for pr, gt in zip(preds, targets):
            all_preds.append({
                "boxes": pr["boxes"].cpu(),
                "labels": pr["labels"].cpu(),
                "scores": pr["scores"].cpu(),
            })
            all_gts.append({"boxes": gt["boxes"].cpu(), "labels": gt["labels"].cpu()})
    return evaluate_detections(all_preds, all_gts, class_names, iou_thr=0.5)


def main():
    args = get_args()
    set_seed(args.seed)
    device = pick_device(args.device)
    out_dir = args.out if args.out else os.path.join("checkpoints", args.model)
    os.makedirs(out_dir, exist_ok=True)
    print("模型: %s | 骨干: %s | 设备: %s | 输出目录: %s" % (args.model, args.backbone, device, out_dir))

    needs_props = args.model in ("rcnn", "fast_rcnn")
    cache_dir = args.proposal_cache if (needs_props and args.proposal_cache) else None

    train_set = VOCDetectionDataset(
        args.data_root, "train", img_size=args.img_size, classes=args.classes,
        augment=True, use_proposals=needs_props, num_proposals=args.num_proposals, proposal_cache=cache_dir,
    )
    val_set = VOCDetectionDataset(
        args.data_root, "val", img_size=args.img_size, classes=args.classes,
        augment=False, use_proposals=needs_props, num_proposals=args.num_proposals, proposal_cache=cache_dir,
    )
    if args.subset > 0:
        train_set.samples = train_set.samples[: args.subset]
        val_set.samples = val_set.samples[: max(16, min(len(val_set), args.subset // 3))]

    classes = train_set.classes
    print("类别 (%d 类): %s" % (len(classes), ", ".join(classes)))
    print("训练集 %d 张，验证集 %d 张%s" % (
        len(train_set), len(val_set),
        "（候选框缓存: %s）" % cache_dir if cache_dir else "",
    ))

    pin = device.type == "cuda"
    drop_last = len(train_set) >= args.batch_size
    train_loader = make_loader(train_set, args.batch_size, True, args.workers, pin, drop_last=drop_last)
    val_loader = make_loader(val_set, args.batch_size, False, args.workers, pin, drop_last=False)

    model = build_model(
        args.model,
        num_classes=len(classes),
        backbone=args.backbone,
        base=args.base,
        crop_size=args.crop_size,
        pool_size=args.pool_size,
        roi_batch=args.roi_batch if args.roi_batch > 0 else None,
        fc_dim=args.fc_dim,
        pretrained=not args.no_pretrained,
    ).to(device)
    print("参数量: %.2fM" % (count_params(model) / 1e6))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    scaler = None
    if device.type == "cuda":
        scaler = torch.amp.GradScaler("cuda") if hasattr(torch.amp, "GradScaler") else torch.cuda.amp.GradScaler()

    start_epoch, best_map = 0, -1.0
    last_path = os.path.join(out_dir, "last.pt")
    best_path = os.path.join(out_dir, "best.pt")
    if args.resume and os.path.exists(last_path):
        ck = load_checkpoint(last_path, map_location=device)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        if args.epochs > scheduler.T_max:
            scheduler.T_max = args.epochs
        start_epoch = ck["epoch"] + 1
        best_map = ck.get("best_map", -1.0)
        print("从第 %d 轮继续，当前最佳验证 mAP@0.5 = %.4f" % (start_epoch, max(best_map, 0.0)))

    log_path = os.path.join(out_dir, "log.csv")
    if not os.path.exists(log_path):
        with open(log_path, "w") as f:
            f.write("epoch,lr,train_loss,train_cls,train_loc,val_mAP50,val_tp_iou,seconds\n")

    cfg = {
        "model": args.model,
        "backbone": args.backbone,
        "base": args.base,
        "fc_dim": args.fc_dim,
        "img_size": args.img_size,
        "crop_size": args.crop_size,
        "pool_size": args.pool_size,
        "num_proposals": args.num_proposals,
        "classes": classes,
    }

    deadline = time.time() + args.time_limit * 60 if args.time_limit > 0 else None
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]
        print("Epoch %d/%d  lr=%.2e" % (epoch + 1, args.epochs, lr))
        tr_loss, tr_cls, tr_loc, done = train_one_epoch(model, train_loader, device, optimizer, scaler, deadline)
        if not done:
            print("到达时间上限，本轮未完成，已放弃本轮（下次 --resume 从第 %d 轮重新开始）" % (epoch + 1))
            break

        val_res = evaluate_val(model, val_loader, device, classes, score_thr=args.val_score_thr)
        va_map = val_res["mAP"]
        va_iou = val_res["mean_tp_iou"]
        scheduler.step()
        sec = time.time() - t0
        print(
            "  train loss %.4f (cls %.4f loc %.4f) | val mAP@0.5 %.4f (TP-IoU %.4f) | %.0fs"
            % (tr_loss, tr_cls, tr_loc, va_map, va_iou, sec)
        )
        with open(log_path, "a") as f:
            f.write("%d,%.6f,%.4f,%.4f,%.4f,%.4f,%.4f,%.1f\n"
                    % (epoch + 1, lr, tr_loss, tr_cls, tr_loc, va_map, va_iou, sec))

        if va_map >= best_map:
            best_map = va_map
            torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch, "val_map": va_map}, best_path)
            print("  ★ 新的最佳模型已保存: %s (mAP@0.5=%.4f)" % (best_path, va_map))

        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best_map": best_map,
            "cfg": cfg,
        }, last_path)

        if deadline and time.time() + sec > deadline:
            print("到达时间上限，已保存。用 --resume 继续。")
            break

    print("训练结束，最佳验证 mAP@0.5 = %.4f" % max(best_map, 0.0))


if __name__ == "__main__":
    main()
