"""训练 YOLOv1：PASCAL VOC 2007 目标检测（与 rcnn_det/ 共用同一数据集）

用法示例：
    python train.py                                                 # 默认：224x224, S=7, B=2, 简易3类(car,cat,dog)
    python train.py --data-root ../rcnn_det/data/VOCdevkit/VOC2007  # 直接复用 rcnn_det 已下载的数据集
    python train.py --classes all --img-size 448                    # 完整 VOC2007 20 类（7x7x30 输出）
    python train.py --epochs 10 --base 16 --subset 200 --workers 0  # CPU 轻量试跑
    python train.py --resume                                        # 从 checkpoints/last.pt 断点续训

输出：
    checkpoints/best.pt   验证集 mAP@0.5 最高的模型（test.py 默认加载它）
    checkpoints/last.pt   最近一轮（含优化器状态，可断点续训）
    checkpoints/log.csv   每轮的五项损失拆分、验证 mAP@0.5 与耗时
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

from dataset import VOCYoloDataset, yolo_collate
from model import YOLOv1, YOLOv1Loss, count_params, decode_yolo_predictions
from utils import evaluate_detections, load_checkpoint, pick_device


def get_args():
    p = argparse.ArgumentParser(description="YOLOv1 训练脚本")
    p.add_argument("--data-root", default="data/VOCdevkit/VOC2007", help="VOC2007 目录路径（可指向 ../rcnn_det/...）")
    p.add_argument("--classes", default="default",
                   help="类别设置: default(car,cat,dog) / all(20类) / 逗号分隔类别名如 person,car")
    p.add_argument("--out", default="checkpoints")
    p.add_argument("--backbone", default="simple", choices=("simple", "resnet18"),
                   help="特征骨干: simple(纯PyTorch轻量Darknet) / resnet18(需torchvision)")
    p.add_argument("--no-pretrained", action="store_true", help="使用 resnet18 时不加载 ImageNet 预训练权重")
    p.add_argument("--base", type=int, default=32, help="simple 骨干第一层通道数（16 轻量 / 32 标准）")
    p.add_argument("--head", default="conv", choices=("conv", "fc"),
                   help="检测头类型: conv(全卷积共享权重，泛化好) / fc(原论文全局全连接头)")
    p.add_argument("--hidden-dim", type=int, default=512, help="head=fc 时全连接层隐藏维度")
    p.add_argument("--img-size", type=int, default=224, help="输入缩放边长（推荐 224 或 448）")
    p.add_argument("--grid-size", type=int, default=7, help="网格划分数 S（原论文与课件为 7）")
    p.add_argument("--num-boxes", type=int, default=2, help="每格预测框数 B（原论文与课件为 2）")
    p.add_argument("--lambda-coord", type=float, default=5.0, help="坐标损失权重 λ_coord")
    p.add_argument("--lambda-noobj", type=float, default=0.5, help="无目标置信度权重 λ_noobj")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--val-score-thr", type=float, default=0.05)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default="auto", help="auto / cuda / mps / cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="从 out/last.pt 继续训练")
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
        "collate_fn": yolo_collate,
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


def count_grid_collisions(dataset):
    """统计一个格子里落入多个目标的次数（直观展示课件第 45 页 YOLOv1 的短板）"""
    total_objs, collisions = 0, 0
    S = dataset.S
    for _, boxes, _ in dataset.samples:
        # 仅统计中心归一化后的冲突情况（与缩放无关）
        if len(boxes) <= 1:
            total_objs += len(boxes)
            continue
        w_max = max(float(boxes[:, 2].max()), 1.0)
        h_max = max(float(boxes[:, 3].max()), 1.0)
        seen = set()
        for b in boxes:
            cx = 0.5 * (b[0] + b[2]) / w_max
            cy = 0.5 * (b[1] + b[3]) / h_max
            cell = (min(S - 1, int(cy * S)), min(S - 1, int(cx * S)))
            if cell in seen:
                collisions += 1
            seen.add(cell)
            total_objs += 1
    return total_objs, collisions


def train_one_epoch(model, loss_fn, loader, device, optimizer, scaler=None, deadline=None):
    model.train()
    tot_loss, tot_coord, tot_obj, tot_cls, n = 0.0, 0.0, 0.0, 0.0, 0
    use_amp = scaler is not None

    for step, (images, yolo_targets, _) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        yolo_targets = yolo_targets.to(device, non_blocking=True)

        optimizer.zero_grad()
        with autocast_ctx(use_amp):
            pred = model(images)
            losses = loss_fn(pred.float(), yolo_targets)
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
        tot_coord += losses["coord"].item() * bs
        tot_obj += (losses["obj"].item() + losses["noobj"].item()) * bs
        tot_cls += losses["cls"].item() * bs
        n += bs

        if step % 30 == 0:
            print(
                "    step %4d/%d  loss %.4f (coord %.4f obj %.4f cls %.4f)"
                % (step, len(loader), loss.item(), losses["coord"].item(),
                   losses["obj"].item() + losses["noobj"].item(), losses["cls"].item()),
                flush=True,
            )
        if deadline and time.time() > deadline:
            return tot_loss / max(n, 1), tot_coord / max(n, 1), tot_obj / max(n, 1), tot_cls / max(n, 1), False

    return tot_loss / max(n, 1), tot_coord / max(n, 1), tot_obj / max(n, 1), tot_cls / max(n, 1), True


@torch.no_grad()
def evaluate_val(model, loss_fn, loader, device, class_names, img_size, S, B, score_thr=0.05):
    model.eval()
    tot_loss, n = 0.0, 0
    all_preds, all_gts = [], []
    for images, yolo_targets, raw_targets in loader:
        images = images.to(device, non_blocking=True)
        yolo_targets = yolo_targets.to(device, non_blocking=True)
        pred = model(images)
        tot_loss += loss_fn(pred.float(), yolo_targets)["loss"].item() * images.size(0)
        n += images.size(0)

        dets = decode_yolo_predictions(pred, img_size, img_size, S=S, B=B, score_thr=score_thr, nms_thr=0.45)
        for pr, gt in zip(dets, raw_targets):
            all_preds.append({
                "boxes": pr["boxes"].cpu(),
                "labels": pr["labels"].cpu(),
                "scores": pr["scores"].cpu(),
            })
            all_gts.append({"boxes": gt["boxes"].cpu(), "labels": gt["labels"].cpu()})
    res = evaluate_detections(all_preds, all_gts, class_names, iou_thr=0.5)
    res["loss"] = tot_loss / max(n, 1)
    return res


def main():
    args = get_args()
    set_seed(args.seed)
    device = pick_device(args.device)
    os.makedirs(args.out, exist_ok=True)
    print("YOLOv1 | 骨干: %s | 网格: %dx%d, B=%d | 设备: %s"
          % (args.backbone, args.grid_size, args.grid_size, args.num_boxes, device))

    train_set = VOCYoloDataset(
        args.data_root, "train", img_size=args.img_size, grid_size=args.grid_size,
        classes=args.classes, augment=True,
    )
    val_set = VOCYoloDataset(
        args.data_root, "val", img_size=args.img_size, grid_size=args.grid_size,
        classes=args.classes, augment=False,
    )
    if args.subset > 0:
        train_set.samples = train_set.samples[: args.subset]
        val_set.samples = val_set.samples[: max(16, min(len(val_set), args.subset // 3))]

    classes = train_set.classes
    out_dim = args.num_boxes * 5 + len(classes)
    print("类别 (%d 类): %s -> 每格输出 %d 维，整图 %dx%dx%d = %d 个数"
          % (len(classes), ", ".join(classes), out_dim, args.grid_size, args.grid_size, out_dim,
             args.grid_size * args.grid_size * out_dim))
    print("训练集 %d 张，验证集 %d 张" % (len(train_set), len(val_set)))

    pin = device.type == "cuda"
    drop_last = len(train_set) >= args.batch_size
    train_loader = make_loader(train_set, args.batch_size, True, args.workers, pin, drop_last=drop_last)
    val_loader = make_loader(val_set, args.batch_size, False, args.workers, pin, drop_last=False)

    model = YOLOv1(
        num_classes=len(classes), S=args.grid_size, B=args.num_boxes,
        backbone=args.backbone, base=args.base, head_type=args.head, hidden_dim=args.hidden_dim,
        pretrained=not args.no_pretrained,
    ).to(device)
    print("YOLOv1 参数量: %.2fM" % (count_params(model) / 1e6))

    loss_fn = YOLOv1Loss(
        S=args.grid_size, B=args.num_boxes, C=len(classes),
        lambda_coord=args.lambda_coord, lambda_noobj=args.lambda_noobj,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    scaler = None
    if device.type == "cuda":
        scaler = torch.amp.GradScaler("cuda") if hasattr(torch.amp, "GradScaler") else torch.cuda.amp.GradScaler()

    start_epoch, best_map = 0, -1.0
    last_path = os.path.join(args.out, "last.pt")
    best_path = os.path.join(args.out, "best.pt")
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

    log_path = os.path.join(args.out, "log.csv")
    if not os.path.exists(log_path):
        with open(log_path, "w") as f:
            f.write("epoch,lr,train_loss,train_coord,train_obj,train_cls,val_loss,val_mAP50,val_tp_iou,seconds\n")

    cfg = {
        "backbone": args.backbone,
        "base": args.base,
        "head": args.head,
        "hidden_dim": args.hidden_dim,
        "img_size": args.img_size,
        "grid_size": args.grid_size,
        "num_boxes": args.num_boxes,
        "classes": classes,
    }

    deadline = time.time() + args.time_limit * 60 if args.time_limit > 0 else None
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]
        print("Epoch %d/%d  lr=%.2e" % (epoch + 1, args.epochs, lr))
        tr_loss, tr_coord, tr_obj, tr_cls, done = train_one_epoch(
            model, loss_fn, train_loader, device, optimizer, scaler, deadline
        )
        if not done:
            print("到达时间上限，本轮未完成，已放弃本轮（下次 --resume 从第 %d 轮重新开始）" % (epoch + 1))
            break

        val_res = evaluate_val(
            model, loss_fn, val_loader, device, classes,
            args.img_size, args.grid_size, args.num_boxes, score_thr=args.val_score_thr,
        )
        va_loss = val_res["loss"]
        va_map = val_res["mAP"]
        va_iou = val_res["mean_tp_iou"]
        scheduler.step()
        sec = time.time() - t0
        print(
            "  train loss %.4f (coord %.4f obj %.4f cls %.4f) | val loss %.4f mAP@0.5 %.4f (TP-IoU %.4f) | %.0fs"
            % (tr_loss, tr_coord, tr_obj, tr_cls, va_loss, va_map, va_iou, sec)
        )
        with open(log_path, "a") as f:
            f.write("%d,%.6f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.1f\n"
                    % (epoch + 1, lr, tr_loss, tr_coord, tr_obj, tr_cls, va_loss, va_map, va_iou, sec))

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
