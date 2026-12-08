"""R-CNN 家族三代模型（对照第8章课件第 22-37 页）

三代模型共用同一骨干网络、同一套多任务损失与统一调用接口，通过参数即可切换：
  1. RCNN       (--model rcnn)       : Selective Search 候选 -> 每个框单独裁剪变形 -> 逐框跑 CNN -> 分类 + 框回归
  2. FastRCNN   (--model fast_rcnn)  : Selective Search 候选 -> 整图只跑 1 次 CNN -> RoI Pooling -> 分类 + 框回归
  3. FasterRCNN (--model faster_rcnn): 整图只跑 1 次 CNN -> RPN(9 锚框) 自己提候选 -> RoI Pooling -> 分类 + 框回归

设计说明：
  - 默认骨干 ConvBackbone 仅依赖 PyTorch（无 torchvision 依赖），4 次下采样（stride=16），
    与 VGG16 conv5_3 的下采样倍率相同；通道宽度可用 --base 调节。
  - 若已安装 torchvision，也可传 --backbone resnet18 使用 ImageNet 预训练骨干（对照课件第 23 页“迁移学习”）。
  - 原论文 R-CNN 将 CNN 微调、SVM 分类和框回归分为三个独立阶段；为了与 Fast/Faster R-CNN
    共用同一训练脚本，本实现将最后一层统一为 Softmax + Smooth L1 联合头，但完整保留了 R-CNN
    最核心的计算结构“逐个候选框独立裁剪并重复前向 CNN”，因此对比速度时可以直观看到计算共享的加速效果。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import (
    box_iou,
    clip_boxes,
    decode_boxes,
    encode_boxes,
    multiclass_nms,
    nms,
    smooth_l1_loss,
)


# ---------------------------------------------------------------------------
# 1. 共享特征提取骨干（默认纯 PyTorch ConvBackbone，可选 torchvision ResNet18）
# ---------------------------------------------------------------------------
class ConvStage(nn.Module):
    """(3x3 Conv -> BN -> ReLU) x 2 + 2x2 MaxPool（分辨率减半）"""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def forward(self, x):
        return self.block(x)


class ConvBackbone(nn.Module):
    """轻量 VGG 风格骨干网络：4 次 2x2 池化 -> 总步长 stride = 16，输出通道 = base * 8"""

    def __init__(self, base=32):
        super().__init__()
        self.stride = 16
        self.out_channels = base * 8
        self.net = nn.Sequential(
            ConvStage(3, base),              # 1/2
            ConvStage(base, base * 2),       # 1/4
            ConvStage(base * 2, base * 4),   # 1/8
            ConvStage(base * 4, base * 8),   # 1/16
        )

    def forward(self, x):
        return self.net(x)


class ResNet18Backbone(nn.Module):
    """可选 ImageNet 预训练 ResNet-18 骨干（取到 layer3，总步长 stride = 16，输出通道 = 256）"""

    def __init__(self, pretrained=True):
        super().__init__()
        try:
            import torchvision.models as tv_models
        except ImportError as e:
            raise ImportError("使用 --backbone resnet18 需要安装 torchvision，或改用默认的 --backbone simple") from e

        if pretrained:
            try:
                weights = tv_models.ResNet18_Weights.DEFAULT
                m = tv_models.resnet18(weights=weights)
            except AttributeError:
                m = tv_models.resnet18(pretrained=True)
        else:
            try:
                m = tv_models.resnet18(weights=None)
            except TypeError:
                m = tv_models.resnet18(pretrained=False)

        self.stride = 16
        self.out_channels = 256
        self.net = nn.Sequential(
            m.conv1, m.bn1, m.relu, m.maxpool,
            m.layer1, m.layer2, m.layer3,
        )

    def forward(self, x):
        return self.net(x)


def build_backbone(backbone_name="simple", base=32, pretrained=True):
    if backbone_name == "simple":
        return ConvBackbone(base=base)
    if backbone_name == "resnet18":
        return ResNet18Backbone(pretrained=pretrained)
    raise ValueError("未知骨干网络: %s（可选 simple / resnet18）" % backbone_name)


# ---------------------------------------------------------------------------
# 2. RoI Pooling（纯 PyTorch，对照课件第 30 页）
# ---------------------------------------------------------------------------
class RoIPool2d(nn.Module):
    """将特征图上任意大小的候选框划分为 out_size x out_size 个子区域，每格取最大值。
    纯 PyTorch 实现，CPU / CUDA / Apple MPS 均可直接运行，不依赖编译扩展。
    """

    def __init__(self, output_size=5, spatial_scale=1.0 / 16.0):
        super().__init__()
        self.output_size = (output_size, output_size) if isinstance(output_size, int) else output_size
        self.spatial_scale = spatial_scale

    def forward(self, feat, rois_list):
        """
        feat:      共享特征图 [B, C, Hf, Wf]
        rois_list: 长度为 B 的列表，每项为 [Mi, 4] 的候选框 (x1, y1, x2, y2)（输入图像像素坐标）
        返回:      [sum(Mi), C, out_h, out_w]
        """
        _, C, Hf, Wf = feat.shape
        out_h, out_w = self.output_size
        pooled = []
        for b, boxes in enumerate(rois_list):
            if boxes.numel() == 0:
                continue
            # 把输入图像坐标映射到特征图坐标
            scaled = boxes * self.spatial_scale
            for k in range(scaled.shape[0]):
                x1 = int(math.floor(float(scaled[k, 0])))
                y1 = int(math.floor(float(scaled[k, 1])))
                x2 = int(math.ceil(float(scaled[k, 2])))
                y2 = int(math.ceil(float(scaled[k, 3])))
                x1 = max(0, min(Wf - 1, x1))
                y1 = max(0, min(Hf - 1, y1))
                x2 = max(x1 + 1, min(Wf, x2))
                y2 = max(y1 + 1, min(Hf, y2))
                sub = feat[b : b + 1, :, y1:y2, x1:x2]
                pooled.append(F.adaptive_max_pool2d(sub, (out_h, out_w)))
        if not pooled:
            return feat.new_zeros((0, C, out_h, out_w))
        return torch.cat(pooled, dim=0)


# ---------------------------------------------------------------------------
# 3. 候选框打标签、采样、多任务损失与后处理（三代模型共用）
# ---------------------------------------------------------------------------
def sample_rois(proposals, gt_boxes, gt_labels, batch_size=64, pos_frac=0.25, pos_iou=0.5, neg_iou=0.3):
    """给单张图的候选框打标签并按正负比例采样（对照课件第 27 页）：
      - IoU >= 0.5            -> 正样本（赋予对应 GT 类别 1..C）
      - 0.3 <= IoU < 0.5      -> 忽略（不参与训练，避免模糊边界干扰分类器）
      - IoU < 0.3             -> 负样本（背景 = 0）
    训练时把 GT 框也加入候选池，确保每张图至少有正样本。
    """
    device = gt_boxes.device
    if proposals is None or proposals.numel() == 0:
        all_props = gt_boxes.clone()
    else:
        all_props = torch.cat([proposals.to(device), gt_boxes], dim=0)

    if gt_boxes.numel() == 0:
        n = min(batch_size, len(all_props))
        idx = torch.randperm(len(all_props), device=device)[:n]
        return all_props[idx], torch.zeros(n, dtype=torch.long, device=device), all_props.new_zeros((n, 4))

    ious = box_iou(all_props, gt_boxes)           # [M, K]
    max_iou, matched_gt = ious.max(dim=1)         # 每个候选框最匹配的 GT

    pos_idx = torch.nonzero(max_iou >= pos_iou, as_tuple=False).squeeze(1)
    neg_idx = torch.nonzero(max_iou < neg_iou, as_tuple=False).squeeze(1)
    # 极端情况下若没有 <0.3 的负样本，退回用 <0.5 的框作负样本
    if neg_idx.numel() == 0:
        neg_idx = torch.nonzero(max_iou < pos_iou, as_tuple=False).squeeze(1)

    max_pos = max(1, int(batch_size * pos_frac))
    if pos_idx.numel() > max_pos:
        perm = torch.randperm(pos_idx.numel(), device=device)[:max_pos]
        pos_idx = pos_idx[perm]

    max_neg = max(1, batch_size - pos_idx.numel())
    if neg_idx.numel() > max_neg:
        perm = torch.randperm(neg_idx.numel(), device=device)[:max_neg]
        neg_idx = neg_idx[perm]

    keep = torch.cat([pos_idx, neg_idx], dim=0)
    sampled_boxes = all_props[keep]

    labels = torch.zeros(len(keep), dtype=torch.long, device=device)
    n_pos = pos_idx.numel()
    if n_pos > 0:
        labels[:n_pos] = gt_labels[matched_gt[pos_idx]]

    reg_targets = sampled_boxes.new_zeros((len(keep), 4))
    if n_pos > 0:
        reg_targets[:n_pos] = encode_boxes(sampled_boxes[:n_pos], gt_boxes[matched_gt[pos_idx]])

    return sampled_boxes, labels, reg_targets


def roi_multitask_loss(cls_logits, bbox_deltas, labels, reg_targets, loc_weight=1.0):
    """联合多任务损失（对照课件第 31 页）：
        L = L_cls + λ · [u >= 1] · L_loc
    其中 L_cls 为交叉熵，L_loc 仅对正样本(u>=1)在其对应类别的 4 个回归输出上计算 Smooth L1。
    """
    if cls_logits.numel() == 0:
        zero = cls_logits.sum() * 0.0
        return zero, zero

    cls_loss = F.cross_entropy(cls_logits, labels)

    pos_mask = labels > 0
    if pos_mask.any():
        pos_labels = labels[pos_mask]
        pos_deltas = bbox_deltas[pos_mask].view(-1, cls_logits.shape[1], 4)
        idx = torch.arange(pos_labels.shape[0], device=cls_logits.device)
        chosen_deltas = pos_deltas[idx, pos_labels]
        loc_loss = smooth_l1_loss(chosen_deltas, reg_targets[pos_mask], beta=1.0, reduction="sum")
        loc_loss = loc_loss / max(pos_labels.shape[0], 1)
    else:
        loc_loss = cls_loss.new_tensor(0.0)

    return cls_loss, loc_weight * loc_loss


def decode_detections(proposals, cls_logits, bbox_deltas, img_w, img_h, score_thr=0.3, nms_thr=0.45, max_dets=100):
    """将检测头的分类 logits 与每类偏移量解码为最终检测结果 {boxes, labels, scores}"""
    device = cls_logits.device
    if proposals.numel() == 0 or cls_logits.numel() == 0:
        return {
            "boxes": torch.zeros((0, 4), device=device),
            "labels": torch.zeros((0,), dtype=torch.long, device=device),
            "scores": torch.zeros((0,), device=device),
        }

    probs = F.softmax(cls_logits, dim=-1)             # [M, C+1]
    num_total_cls = probs.shape[1]                    # C + 1（第 0 类为背景）
    deltas = bbox_deltas.view(-1, num_total_cls, 4)   # [M, C+1, 4]

    all_boxes, all_scores, all_labels = [], [], []
    # 对每个前景类别分别筛阈值并解码该类别专属的回归偏移
    for c in range(1, num_total_cls):
        sc = probs[:, c]
        keep = sc >= score_thr
        if not keep.any():
            continue
        boxes_c = decode_boxes(proposals[keep], deltas[keep, c])
        boxes_c = clip_boxes(boxes_c, img_w, img_h)
        valid = ((boxes_c[:, 2] - boxes_c[:, 0]) > 2.0) & ((boxes_c[:, 3] - boxes_c[:, 1]) > 2.0)
        if not valid.any():
            continue
        all_boxes.append(boxes_c[valid])
        all_scores.append(sc[keep][valid])
        all_labels.append(torch.full((int(valid.sum()),), c, dtype=torch.long, device=device))

    if not all_boxes:
        return {
            "boxes": torch.zeros((0, 4), device=device),
            "labels": torch.zeros((0,), dtype=torch.long, device=device),
            "scores": torch.zeros((0,), device=device),
        }

    boxes = torch.cat(all_boxes, dim=0)
    scores = torch.cat(all_scores, dim=0)
    labels = torch.cat(all_labels, dim=0)
    boxes, scores, labels = multiclass_nms(boxes, scores, labels, iou_thr=nms_thr, max_dets=max_dets)
    return {"boxes": boxes, "labels": labels, "scores": scores}


# ---------------------------------------------------------------------------
# 4. 模型 ①：R-CNN（逐候选框裁剪变形 -> 独立前向 CNN -> 分类 + 回归，课件第 24-28 页）
# ---------------------------------------------------------------------------
def crop_and_warp(img_tensor, boxes, crop_size=64):
    """把输入图像上的每个候选框裁剪出来，缩放到固定的 crop_size x crop_size（课件第 26 页步骤 ②）"""
    _, H, W = img_tensor.shape
    patches = []
    for k in range(boxes.shape[0]):
        x1 = max(0, min(W - 1, int(math.floor(float(boxes[k, 0])))))
        y1 = max(0, min(H - 1, int(math.floor(float(boxes[k, 1])))))
        x2 = max(x1 + 1, min(W, int(math.ceil(float(boxes[k, 2])))))
        y2 = max(y1 + 1, min(H, int(math.ceil(float(boxes[k, 3])))))
        patch = img_tensor[:, y1:y2, x1:x2].unsqueeze(0)
        warped = F.interpolate(patch, size=(crop_size, crop_size), mode="bilinear", align_corners=False)
        patches.append(warped)
    if not patches:
        return img_tensor.new_zeros((0, 3, crop_size, crop_size))
    return torch.cat(patches, dim=0)


class RCNN(nn.Module):
    """R-CNN：每个候选框独立裁剪缩放后各自经过一次完整的 CNN 骨干（不共享整图卷积）。"""

    needs_proposals = True

    def __init__(self, num_classes, backbone="simple", base=32, crop_size=64, roi_batch=32, fc_dim=256, pretrained=True):
        super().__init__()
        self.num_classes = num_classes
        self.crop_size = crop_size
        self.roi_batch = roi_batch

        self.backbone = build_backbone(backbone, base=base, pretrained=pretrained)
        in_ch = self.backbone.out_channels
        self.pool = nn.AdaptiveAvgPool2d((2, 2))
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_ch * 4, fc_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(fc_dim, fc_dim),
            nn.ReLU(inplace=True),
        )
        self.cls_head = nn.Linear(fc_dim, num_classes + 1)
        self.reg_head = nn.Linear(fc_dim, (num_classes + 1) * 4)

    def _forward_patches(self, patches, chunk_size=64):
        """分块跑 CNN，防止推理时一次性处理上百个裁剪块撑爆显存/内存"""
        if patches.shape[0] == 0:
            z = patches.new_zeros((0, self.num_classes + 1))
            return z, patches.new_zeros((0, (self.num_classes + 1) * 4))
        cls_outs, reg_outs = [], []
        for s in range(0, patches.shape[0], chunk_size):
            feat = self.pool(self.backbone(patches[s : s + chunk_size]))
            h = self.fc(feat)
            cls_outs.append(self.cls_head(h))
            reg_outs.append(self.reg_head(h))
        return torch.cat(cls_outs, dim=0), torch.cat(reg_outs, dim=0)

    def forward(self, images, targets, proposals=None):
        all_patches, all_labels, all_regs = [], [], []
        for b in range(images.shape[0]):
            props_b = proposals[b] if proposals is not None else None
            s_boxes, labels, regs = sample_rois(
                props_b, targets[b]["boxes"], targets[b]["labels"], batch_size=self.roi_batch
            )
            # 关键特征：每个候选框都从原图裁剪变形，独立送入 CNN（不共享整图特征）
            all_patches.append(crop_and_warp(images[b], s_boxes, self.crop_size))
            all_labels.append(labels)
            all_regs.append(regs)

        patches = torch.cat(all_patches, dim=0)
        labels = torch.cat(all_labels, dim=0)
        reg_targets = torch.cat(all_regs, dim=0)

        cls_logits, bbox_deltas = self._forward_patches(patches, chunk_size=max(64, len(patches)))
        cls_loss, loc_loss = roi_multitask_loss(cls_logits, bbox_deltas, labels, reg_targets)
        return {"loss": cls_loss + loc_loss, "cls": cls_loss.detach(), "loc": loc_loss.detach()}

    @torch.no_grad()
    def predict(self, images, proposals=None, score_thr=0.3, nms_thr=0.45):
        _, _, H, W = images.shape
        results = []
        for b in range(images.shape[0]):
            props_b = proposals[b].to(images.device) if (proposals is not None and proposals[b] is not None) else images.new_zeros((0, 4))
            patches = crop_and_warp(images[b], props_b, self.crop_size)
            cls_logits, bbox_deltas = self._forward_patches(patches, chunk_size=64)
            results.append(decode_detections(props_b, cls_logits, bbox_deltas, W, H, score_thr, nms_thr))
        return results


# ---------------------------------------------------------------------------
# 5. 模型 ②：Fast R-CNN（整图 1 次 CNN + RoI Pooling + 多任务头，课件第 29-32 页）
# ---------------------------------------------------------------------------
class RoIHead(nn.Module):
    """Fast R-CNN 与 Faster R-CNN 共用的二阶段检测头：RoI Pooling -> 2 层 FC -> 分类 + 回归"""

    def __init__(self, in_channels, num_classes, pool_size=5, spatial_scale=1.0 / 16.0, fc_dim=256):
        super().__init__()
        self.roi_pool = RoIPool2d(output_size=pool_size, spatial_scale=spatial_scale)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels * pool_size * pool_size, fc_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(fc_dim, fc_dim),
            nn.ReLU(inplace=True),
        )
        self.cls_head = nn.Linear(fc_dim, num_classes + 1)
        self.reg_head = nn.Linear(fc_dim, (num_classes + 1) * 4)

    def forward(self, feat, rois_list):
        pooled = self.roi_pool(feat, rois_list)
        if pooled.shape[0] == 0:
            z = feat.new_zeros((0, self.cls_head.out_features))
            return z, feat.new_zeros((0, self.reg_head.out_features))
        h = self.fc(pooled)
        return self.cls_head(h), self.reg_head(h)


class FastRCNN(nn.Module):
    """Fast R-CNN：整张图只跑 1 次 CNN 得到共享特征图，再对所有候选框做 RoI Pooling。"""

    needs_proposals = True

    def __init__(self, num_classes, backbone="simple", base=32, pool_size=5, roi_batch=64, fc_dim=256, pretrained=True):
        super().__init__()
        self.num_classes = num_classes
        self.roi_batch = roi_batch

        self.backbone = build_backbone(backbone, base=base, pretrained=pretrained)
        self.head = RoIHead(
            in_channels=self.backbone.out_channels,
            num_classes=num_classes,
            pool_size=pool_size,
            spatial_scale=1.0 / self.backbone.stride,
            fc_dim=fc_dim,
        )

    def forward(self, images, targets, proposals=None):
        # 关键改进：整张图只卷积一次，所有候选框共享同一张特征图
        feat = self.backbone(images)
        rois_list, all_labels, all_regs = [], [], []
        for b in range(images.shape[0]):
            props_b = proposals[b] if proposals is not None else None
            s_boxes, labels, regs = sample_rois(
                props_b, targets[b]["boxes"], targets[b]["labels"], batch_size=self.roi_batch
            )
            rois_list.append(s_boxes)
            all_labels.append(labels)
            all_regs.append(regs)

        cls_logits, bbox_deltas = self.head(feat, rois_list)
        labels = torch.cat(all_labels, dim=0)
        reg_targets = torch.cat(all_regs, dim=0)
        cls_loss, loc_loss = roi_multitask_loss(cls_logits, bbox_deltas, labels, reg_targets)
        return {"loss": cls_loss + loc_loss, "cls": cls_loss.detach(), "loc": loc_loss.detach()}

    @torch.no_grad()
    def predict(self, images, proposals=None, score_thr=0.3, nms_thr=0.45):
        _, _, H, W = images.shape
        feat = self.backbone(images)
        rois_list = [
            proposals[b].to(images.device) if (proposals is not None and proposals[b] is not None) else images.new_zeros((0, 4))
            for b in range(images.shape[0])
        ]
        cls_logits, bbox_deltas = self.head(feat, rois_list)
        results = []
        offset = 0
        for b, props_b in enumerate(rois_list):
            n = props_b.shape[0]
            results.append(decode_detections(
                props_b, cls_logits[offset : offset + n], bbox_deltas[offset : offset + n], W, H, score_thr, nms_thr
            ))
            offset += n
        return results


# ---------------------------------------------------------------------------
# 6. 模型 ③：Faster R-CNN（共享 CNN + RPN 9 锚框 + RoI Pooling + 检测头，课件第 33-36 页）
# ---------------------------------------------------------------------------
def generate_anchors(feat_h, feat_w, stride, scales, ratios, device):
    """在特征图每个位置预先摆放 len(scales) x len(ratios) = 9 个锚框（课件第 34 页）：
      默认 3 个尺度 x 3 个高宽比 (1:2, 1:1, 2:1) = 9 个锚框 / 位置。
    返回 [feat_h * feat_w * 9, 4]，格式 (x1, y1, x2, y2)（输入图像像素坐标）。
    """
    base_anchors = []
    for s in scales:
        area = float(s * s)
        for r in ratios:
            w = math.sqrt(area / r)
            h = w * r
            base_anchors.append([-0.5 * w, -0.5 * h, 0.5 * w, 0.5 * h])
    base = torch.tensor(base_anchors, dtype=torch.float32, device=device)  # [A, 4]

    shifts_x = (torch.arange(feat_w, dtype=torch.float32, device=device) + 0.5) * stride
    shifts_y = (torch.arange(feat_h, dtype=torch.float32, device=device) + 0.5) * stride
    sy, sx = torch.meshgrid(shifts_y, shifts_x)
    shifts = torch.stack([sx.reshape(-1), sy.reshape(-1), sx.reshape(-1), sy.reshape(-1)], dim=1)  # [Hf*Wf, 4]

    anchors = (shifts[:, None, :] + base[None, :, :]).reshape(-1, 4)
    return anchors


class RegionProposalNetwork(nn.Module):
    """区域提议网络 RPN（对照课件第 33-35 页）：
      - 共享特征图上 3x3 滑动卷积
      - 分类分支：每个锚框预测 2 类（背景 / 前景）
      - 回归分支：每个锚框预测 4 个偏移 (dx, dy, dw, dh)
      - 经解码、裁剪、NMS 后输出约 150~200 个高质量候选框交给第二阶段
    """

    def __init__(self, in_channels, stride=16, anchor_scale_ratios=(0.18, 0.36, 0.72), ratios=(0.5, 1.0, 2.0)):
        super().__init__()
        self.stride = stride
        self.anchor_scale_ratios = anchor_scale_ratios
        self.ratios = ratios
        self.num_anchors = len(anchor_scale_ratios) * len(ratios)  # 3 x 3 = 9

        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        self.cls_logits = nn.Conv2d(in_channels, self.num_anchors * 2, kernel_size=1)
        self.bbox_pred = nn.Conv2d(in_channels, self.num_anchors * 4, kernel_size=1)

        # 标准 RPN 轻量高斯初始化，训练初期更稳定
        for layer in (self.conv, self.cls_logits, self.bbox_pred):
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.zeros_(layer.bias)

    def _compute_loss(self, anchors, obj_logits, box_deltas, targets):
        """RPN 损失（课件第 35 页）：
          ① 打标签：IoU >= 0.7（以及每个 GT 最匹配的锚框）为正，IoU < 0.3 为负，其余忽略
          ② 采样：每张图采样 256 个锚框（正负尽量 1:1）
          ③ 回归：对正样本计算 Smooth L1 损失
        """
        device = anchors.device
        total_cls, total_loc = anchors.new_tensor(0.0), anchors.new_tensor(0.0)
        B = obj_logits.shape[0]

        for b in range(B):
            gt_boxes = targets[b]["boxes"]
            logits_b = obj_logits[b]   # [N_a, 2]
            deltas_b = box_deltas[b]   # [N_a, 4]
            N_a = anchors.shape[0]

            if gt_boxes.numel() == 0:
                neg_idx = torch.randperm(N_a, device=device)[:256]
                lbl = torch.zeros(len(neg_idx), dtype=torch.long, device=device)
                total_cls = total_cls + F.cross_entropy(logits_b[neg_idx], lbl)
                continue

            ious = box_iou(anchors, gt_boxes)               # [N_a, K]
            max_iou, matched_gt = ious.max(dim=1)           # 每个锚框的最大 IoU

            labels = torch.full((N_a,), -1, dtype=torch.long, device=device)
            labels[max_iou < 0.3] = 0
            labels[max_iou >= 0.7] = 1

            # 保证每个 GT 至少有一个正锚框（与原论文一致）
            best_anchor_per_gt = ious.argmax(dim=0)
            for j, a_idx in enumerate(best_anchor_per_gt.tolist()):
                labels[a_idx] = 1
                matched_gt[a_idx] = j

            pos_idx = torch.nonzero(labels == 1, as_tuple=False).squeeze(1)
            neg_idx = torch.nonzero(labels == 0, as_tuple=False).squeeze(1)

            # 采样 256 个锚框，正样本最多 128 个（1:1 平衡）
            if pos_idx.numel() > 128:
                pos_idx = pos_idx[torch.randperm(pos_idx.numel(), device=device)[:128]]
            n_neg = max(1, 256 - pos_idx.numel())
            if neg_idx.numel() > n_neg:
                neg_idx = neg_idx[torch.randperm(neg_idx.numel(), device=device)[:n_neg]]

            sample_idx = torch.cat([pos_idx, neg_idx], dim=0)
            total_cls = total_cls + F.cross_entropy(logits_b[sample_idx], labels[sample_idx])

            if pos_idx.numel() > 0:
                reg_t = encode_boxes(anchors[pos_idx], gt_boxes[matched_gt[pos_idx]])
                loc_b = smooth_l1_loss(deltas_b[pos_idx], reg_t, beta=1.0, reduction="sum") / pos_idx.numel()
                total_loc = total_loc + loc_b

        return total_cls / B, total_loc / B

    @torch.no_grad()
    def _filter_proposals(self, anchors, obj_logits, box_deltas, img_w, img_h, pre_nms_n, post_nms_n):
        """将 RPN 输出的锚框分数与偏移转化为干净的候选框列表"""
        B = obj_logits.shape[0]
        proposals = []
        for b in range(B):
            scores = F.softmax(obj_logits[b], dim=-1)[:, 1]
            boxes = decode_boxes(anchors, box_deltas[b])
            boxes = clip_boxes(boxes, img_w, img_h)

            # 去掉过小的退化框
            valid = ((boxes[:, 2] - boxes[:, 0]) >= 8.0) & ((boxes[:, 3] - boxes[:, 1]) >= 8.0)
            boxes, scores = boxes[valid], scores[valid]

            if boxes.shape[0] == 0:
                proposals.append(anchors.new_tensor([[0.0, 0.0, float(img_w), float(img_h)]]))
                continue

            if boxes.shape[0] > pre_nms_n:
                topk = scores.topk(pre_nms_n).indices
                boxes, scores = boxes[topk], scores[topk]

            keep = nms(boxes, scores, iou_thr=0.7)[:post_nms_n]
            proposals.append(boxes[keep])
        return proposals

    def forward(self, feat, img_h, img_w, targets=None):
        B, _, Hf, Wf = feat.shape
        t = F.relu(self.conv(feat))
        # 排列成 [B, Hf*Wf*A, 2] 和 [B, Hf*Wf*A, 4]，与 generate_anchors 顺序严格对齐
        obj_logits = self.cls_logits(t).permute(0, 2, 3, 1).reshape(B, -1, 2)
        box_deltas = self.bbox_pred(t).permute(0, 2, 3, 1).reshape(B, -1, 4)

        ref_size = float(min(img_h, img_w))
        scales = [ref_size * r for r in self.anchor_scale_ratios]
        anchors = generate_anchors(Hf, Wf, self.stride, scales, self.ratios, feat.device)

        rpn_cls, rpn_loc = None, None
        if targets is not None:
            rpn_cls, rpn_loc = self._compute_loss(anchors, obj_logits, box_deltas, targets)

        pre_n = 600 if self.training else 400
        post_n = 200 if self.training else 150
        proposals = self._filter_proposals(
            anchors, obj_logits.detach(), box_deltas.detach(), img_w, img_h, pre_n, post_n
        )
        return proposals, rpn_cls, rpn_loc


class FasterRCNN(nn.Module):
    """Faster R-CNN：共享卷积 -> RPN 提候选 -> RoI Pooling -> 分类 + 回归，端到端联合训练。"""

    needs_proposals = False

    def __init__(self, num_classes, backbone="simple", base=32, pool_size=5, roi_batch=64, fc_dim=256, pretrained=True):
        super().__init__()
        self.num_classes = num_classes
        self.roi_batch = roi_batch

        self.backbone = build_backbone(backbone, base=base, pretrained=pretrained)
        self.rpn = RegionProposalNetwork(self.backbone.out_channels, stride=self.backbone.stride)
        self.head = RoIHead(
            in_channels=self.backbone.out_channels,
            num_classes=num_classes,
            pool_size=pool_size,
            spatial_scale=1.0 / self.backbone.stride,
            fc_dim=fc_dim,
        )

    def forward(self, images, targets, proposals=None):
        _, _, H, W = images.shape
        # 一份共享特征图同时服务于 RPN 和二阶段检测头
        feat = self.backbone(images)
        rpn_props, rpn_cls, rpn_loc = self.rpn(feat, H, W, targets=targets)

        rois_list, all_labels, all_regs = [], [], []
        for b in range(images.shape[0]):
            s_boxes, labels, regs = sample_rois(
                rpn_props[b], targets[b]["boxes"], targets[b]["labels"], batch_size=self.roi_batch
            )
            rois_list.append(s_boxes)
            all_labels.append(labels)
            all_regs.append(regs)

        cls_logits, bbox_deltas = self.head(feat, rois_list)
        labels = torch.cat(all_labels, dim=0)
        reg_targets = torch.cat(all_regs, dim=0)
        roi_cls, roi_loc = roi_multitask_loss(cls_logits, bbox_deltas, labels, reg_targets)

        total_loss = rpn_cls + rpn_loc + roi_cls + roi_loc
        return {
            "loss": total_loss,
            "rpn_cls": rpn_cls.detach(),
            "rpn_loc": rpn_loc.detach(),
            "cls": roi_cls.detach(),
            "loc": roi_loc.detach(),
        }

    @torch.no_grad()
    def predict(self, images, proposals=None, score_thr=0.3, nms_thr=0.45):
        _, _, H, W = images.shape
        feat = self.backbone(images)
        rpn_props, _, _ = self.rpn(feat, H, W, targets=None)
        cls_logits, bbox_deltas = self.head(feat, rpn_props)
        results = []
        offset = 0
        for b, props_b in enumerate(rpn_props):
            n = props_b.shape[0]
            results.append(decode_detections(
                props_b, cls_logits[offset : offset + n], bbox_deltas[offset : offset + n], W, H, score_thr, nms_thr
            ))
            offset += n
        return results


# ---------------------------------------------------------------------------
# 7. 统一工厂函数与参数统计
# ---------------------------------------------------------------------------
MODEL_CHOICES = ("rcnn", "fast_rcnn", "faster_rcnn")


def build_model(model_name, num_classes, backbone="simple", base=32, crop_size=64, pool_size=5,
                roi_batch=None, fc_dim=256, pretrained=True):
    name = model_name.lower()
    if name == "rcnn":
        return RCNN(
            num_classes=num_classes, backbone=backbone, base=base,
            crop_size=crop_size, roi_batch=roi_batch or 32, fc_dim=fc_dim, pretrained=pretrained,
        )
    if name == "fast_rcnn":
        return FastRCNN(
            num_classes=num_classes, backbone=backbone, base=base,
            pool_size=pool_size, roi_batch=roi_batch or 64, fc_dim=fc_dim, pretrained=pretrained,
        )
    if name == "faster_rcnn":
        return FasterRCNN(
            num_classes=num_classes, backbone=backbone, base=base,
            pool_size=pool_size, roi_batch=roi_batch or 64, fc_dim=fc_dim, pretrained=pretrained,
        )
    raise ValueError("未知模型 '%s'，可选: %s" % (model_name, ", ".join(MODEL_CHOICES)))


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # 快速自检：python model.py（依次验证 R-CNN / Fast R-CNN / Faster R-CNN 的前向损失与推理输出）
    imgs = torch.randn(2, 3, 256, 256)
    tgts = [
        {"boxes": torch.tensor([[30.0, 40.0, 150.0, 180.0]]), "labels": torch.tensor([1])},
        {"boxes": torch.tensor([[60.0, 50.0, 200.0, 220.0], [10.0, 10.0, 90.0, 90.0]]), "labels": torch.tensor([2, 3])},
    ]
    props = [
        torch.tensor([[25.0, 35.0, 155.0, 185.0], [100.0, 100.0, 220.0, 220.0], [5.0, 5.0, 80.0, 80.0]]),
        torch.tensor([[55.0, 45.0, 205.0, 225.0], [12.0, 12.0, 92.0, 92.0], [150.0, 20.0, 240.0, 120.0]]),
    ]
    for m_name in MODEL_CHOICES:
        m = build_model(m_name, num_classes=3, backbone="simple", base=16)
        losses = m(imgs, tgts, proposals=props)
        losses["loss"].backward()
        m.eval()
        dets = m.predict(imgs, proposals=props, score_thr=0.05)
        print("%-12s | 参数量 %.2fM | train loss %.4f | predict 图0框数=%d 图1框数=%d" % (
            m_name, count_params(m) / 1e6, losses["loss"].item(), len(dets[0]["boxes"]), len(dets[1]["boxes"])
        ))
