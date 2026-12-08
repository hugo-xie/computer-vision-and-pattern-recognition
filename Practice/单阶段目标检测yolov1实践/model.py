"""YOLOv1 模型、五项损失函数与后处理推理（Redmon et al., CVPR 2016；对照第8章课件第 38-45 页）

核心结构（与课件一一对应）：
  1. 整张图一次前向：没有候选框，没有 RoI Pooling，直接输出定长张量 [N, S, S, 5*B + C]
     （当 S=7, B=2, C=20 时即为课件第 39、41 页的 7 × 7 × 30 = 1470 个数）
  2. 全局全连接头：先经骨干提取特征并池化到 SxS，再经全连接层汇聚整图上下文，
     使每个格子预测框时都能看到整张图（课件第 49 页“整图上下文，背景误检少”）
  3. 置信度定义：conf = Pr(Object) × IoU(pred, GT)（课件第 42 页）
  4. 五项加权平方误差损失（λ_coord = 5.0, λ_noobj = 0.5）：
     - 中心坐标误差 (x, y)
     - 宽高平方根误差 (√w, √h)（放大中小目标宽高误差的相对比重）
     - 有物体格子里负责预测的那个框的置信度误差（目标为预测框与 GT 的实时 IoU）
     - 其余所有无物体框的置信度误差（目标为 0，乘以 λ_noobj=0.5 防止背景主导梯度）
     - 有物体格子的类别概率误差
  5. 推理后处理：S×S×B (98) 个框 -> score = Pr(Class | Object) × conf -> 阈值过滤 -> NMS（课件第 43 页）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import multiclass_nms, paired_iou


# ---------------------------------------------------------------------------
# 1. 特征提取骨干（默认纯 PyTorch LeakyReLU Darknet 风格骨干，可选 ResNet18）
# ---------------------------------------------------------------------------
class DarknetStage(nn.Module):
    """(3x3 Conv -> BN -> LeakyReLU(0.1)) x 2 + 2x2 MaxPool（分辨率减半）"""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(2),
        )

    def forward(self, x):
        return self.block(x)


class SimpleDarknet(nn.Module):
    """轻量 YOLOv1 风格骨干：5 次 2x2 池化（stride=32，224x224 输入恰好得到 7x7 特征图）"""

    def __init__(self, base=32):
        super().__init__()
        self.out_channels = base * 8
        self.net = nn.Sequential(
            DarknetStage(3, base),              # 1/2
            DarknetStage(base, base * 2),       # 1/4
            DarknetStage(base * 2, base * 4),   # 1/8
            DarknetStage(base * 4, base * 8),   # 1/16
            DarknetStage(base * 8, base * 8),   # 1/32（224->7x7, 448->14x14）
        )

    def forward(self, x):
        return self.net(x)


class ResNet18Backbone(nn.Module):
    """可选 ImageNet 预训练 ResNet-18 骨干（stride=32，输出通道 512）"""

    def __init__(self, pretrained=True):
        super().__init__()
        try:
            import torchvision.models as tv_models
        except ImportError as e:
            raise ImportError("使用 --backbone resnet18 需要安装 torchvision，或改用默认的 --backbone simple") from e

        if pretrained:
            try:
                m = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
            except AttributeError:
                m = tv_models.resnet18(pretrained=True)
        else:
            try:
                m = tv_models.resnet18(weights=None)
            except TypeError:
                m = tv_models.resnet18(pretrained=False)

        self.out_channels = 512
        self.net = nn.Sequential(
            m.conv1, m.bn1, m.relu, m.maxpool,
            m.layer1, m.layer2, m.layer3, m.layer4,
        )

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------
# 2. YOLOv1 完整网络
# ---------------------------------------------------------------------------
class YOLOv1(nn.Module):
    """YOLOv1：一次前向直接输出 [N, S, S, B*5 + C]

    head_type 说明：
      - 'conv'（默认）：全卷积网格头（3x3 Conv + 1x1 Conv），所有格子共享检测权重，
        具有平移等变性，在小/中等数据集从头训练时泛化明显更好、参数更少；
      - 'fc'（原论文）：Flatten + 全局全连接层，能聚合整图上下文，但参数量大、
        缺少平移等变性，通常需要大规模数据或预训练骨干（可用于小实验对比）。
    """

    def __init__(self, num_classes=3, S=7, B=2, backbone="simple", base=32,
                 head_type="conv", hidden_dim=512, pretrained=True):
        super().__init__()
        self.S = S
        self.B = B
        self.C = num_classes
        self.head_type = head_type
        self.out_per_cell = B * 5 + num_classes

        if backbone == "simple":
            self.backbone = SimpleDarknet(base=base)
        elif backbone == "resnet18":
            self.backbone = ResNet18Backbone(pretrained=pretrained)
        else:
            raise ValueError("未知骨干网络: %s（可选 simple / resnet18）" % backbone)

        in_ch = self.backbone.out_channels
        neck_ch = min(256, in_ch) if head_type == "conv" else min(128, in_ch)
        self.neck = nn.Sequential(
            nn.Conv2d(in_ch, neck_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(neck_ch),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(neck_ch, neck_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(neck_ch),
            nn.LeakyReLU(0.1, inplace=True),
            nn.AdaptiveAvgPool2d((S, S)),
        )

        if head_type == "conv":
            self.head = nn.Sequential(
                nn.Dropout2d(0.1),
                nn.Conv2d(neck_ch, self.out_per_cell, kernel_size=1),
            )
        elif head_type == "fc":
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(neck_ch * S * S, hidden_dim),
                nn.LeakyReLU(0.1, inplace=True),
                nn.Dropout(0.3),
                nn.Linear(hidden_dim, S * S * self.out_per_cell),
            )
        else:
            raise ValueError("未知 head_type: %s（可选 conv / fc）" % head_type)

    def forward(self, x):
        """输出形状 [N, S, S, 5*B + C]：
          - 前 5*B 维（每个框的 dx, dy, w, h, conf）经 sigmoid 映射到 (0, 1)，避免 √w 出现负数 NaN
          - 后 C 维经 softmax 得到 Pr(Class_c | Object)，与课件第 42 页完全一致
        """
        feat = self.neck(self.backbone(x))
        if self.head_type == "conv":
            # [N, 5B+C, S, S] -> [N, S, S, 5B+C]
            raw = self.head(feat).permute(0, 2, 3, 1).contiguous()
        else:
            raw = self.head(feat).view(-1, self.S, self.S, self.out_per_cell)
        box_part = torch.sigmoid(raw[..., : self.B * 5])
        cls_part = F.softmax(raw[..., self.B * 5 :], dim=-1)
        return torch.cat([box_part, cls_part], dim=-1)


# ---------------------------------------------------------------------------
# 3. YOLOv1 五项损失函数（Redmon et al., CVPR 2016）
# ---------------------------------------------------------------------------
def _cell_boxes_to_xyxy(dx_dy_wh, S):
    """把格子内相对表示 (dx, dy, w, h) 转为整图归一化坐标 (x1, y1, x2, y2) ∈ [0, 1]
    dx_dy_wh: 形状 [N, S, S, ..., 4]
    """
    device = dx_dy_wh.device
    gy, gx = torch.meshgrid(
        torch.arange(S, dtype=torch.float32, device=device),
        torch.arange(S, dtype=torch.float32, device=device),
    )
    # 适配 [N, S, S, 4] 和 [N, S, S, B, 4]
    if dx_dy_wh.dim() == 4:
        gx = gx.view(1, S, S)
        gy = gy.view(1, S, S)
    elif dx_dy_wh.dim() == 5:
        gx = gx.view(1, S, S, 1)
        gy = gy.view(1, S, S, 1)
    else:
        raise ValueError("意外的张量维度: %s" % (tuple(dx_dy_wh.shape),))

    cx = (gx + dx_dy_wh[..., 0]) / float(S)
    cy = (gy + dx_dy_wh[..., 1]) / float(S)
    w = dx_dy_wh[..., 2]
    h = dx_dy_wh[..., 3]
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


class YOLOv1Loss(nn.Module):
    """YOLOv1 经典五项加权平方误差损失（λ_coord = 5.0, λ_noobj = 0.5）"""

    def __init__(self, S=7, B=2, C=3, lambda_coord=5.0, lambda_noobj=0.5):
        super().__init__()
        self.S = S
        self.B = B
        self.C = C
        self.lambda_coord = lambda_coord
        self.lambda_noobj = lambda_noobj

    def forward(self, pred, target):
        """
        pred:   [N, S, S, 5*B + C]
        target: [N, S, S, 5 + C]（[dx, dy, w, h, obj, one_hot(C)]）
        返回 dict{"loss", "coord", "obj", "noobj", "cls"}
        """
        N = pred.shape[0]
        pred_boxes = pred[..., : self.B * 5].view(N, self.S, self.S, self.B, 5)
        pred_cls = pred[..., self.B * 5 :]                  # [N, S, S, C]

        gt_box = target[..., :4]                            # [N, S, S, 4]
        obj_mask = target[..., 4] > 0.5                     # [N, S, S] 有目标的格子
        gt_cls = target[..., 5:]                            # [N, S, S, C]

        # 计算每个格子里 B 个预测框与该格真值框的 IoU，选出 IoU 最高的框作为“负责框”
        pred_xyxy = _cell_boxes_to_xyxy(pred_boxes[..., :4], self.S)                   # [N, S, S, B, 4]
        gt_xyxy = _cell_boxes_to_xyxy(gt_box, self.S).unsqueeze(3).expand_as(pred_xyxy)
        ious = paired_iou(pred_xyxy, gt_xyxy).detach()                                 # [N, S, S, B]

        best_iou, best_idx = ious.max(dim=-1)                                          # [N, S, S]
        # responsible: [N, S, S, B] 只有“有目标的格子”中“IoU 最大的那个框”为 True
        best_one_hot = F.one_hot(best_idx, num_classes=self.B).bool()
        resp_mask = obj_mask.unsqueeze(-1) & best_one_hot                              # [N, S, S, B]
        noobj_mask = ~resp_mask                                                        # 其余全部视为无目标框

        # 1) 坐标损失（中心 x, y + 宽高 √w, √h），仅对负责框计算
        if resp_mask.any():
            p_resp = pred_boxes[resp_mask]                                             # [M, 5]
            t_resp = gt_box.unsqueeze(3).expand(-1, -1, -1, self.B, -1)[resp_mask]     # [M, 4]
            xy_loss = F.mse_loss(p_resp[:, :2], t_resp[:, :2], reduction="sum")
            wh_loss = F.mse_loss(
                torch.sqrt(p_resp[:, 2:4].clamp(min=1e-6)),
                torch.sqrt(t_resp[:, 2:4].clamp(min=1e-6)),
                reduction="sum",
            )
            coord_loss = self.lambda_coord * (xy_loss + wh_loss) / N

            # 2) 有目标置信度损失：目标值 = Pr(Object=1) * IoU(pred, GT)（课件第 42 页）
            iou_target = best_iou.unsqueeze(-1).expand(-1, -1, -1, self.B)[resp_mask].clamp(0.0, 1.0)
            obj_loss = F.mse_loss(p_resp[:, 4], iou_target, reduction="sum") / N
        else:
            coord_loss = pred.new_tensor(0.0)
            obj_loss = pred.new_tensor(0.0)

        # 3) 无目标置信度损失（空网格的所有框 + 有目标网格里的非负责框）
        p_noobj_conf = pred_boxes[..., 4][noobj_mask]
        noobj_loss = self.lambda_noobj * F.mse_loss(p_noobj_conf, torch.zeros_like(p_noobj_conf), reduction="sum") / N

        # 4) 类别损失：仅对有目标的格子计算
        if obj_mask.any():
            cls_loss = F.mse_loss(pred_cls[obj_mask], gt_cls[obj_mask], reduction="sum") / N
        else:
            cls_loss = pred.new_tensor(0.0)

        total = coord_loss + obj_loss + noobj_loss + cls_loss
        return {
            "loss": total,
            "coord": coord_loss.detach(),
            "obj": obj_loss.detach(),
            "noobj": noobj_loss.detach(),
            "cls": cls_loss.detach(),
        }


# ---------------------------------------------------------------------------
# 4. YOLOv1 推理后处理（98 个框 -> 阈值过滤 -> NMS，对照课件第 42-43 页）
# ---------------------------------------------------------------------------
@torch.no_grad()
def decode_yolo_predictions(pred, img_w, img_h, S=7, B=2, score_thr=0.25, nms_thr=0.45, apply_nms=True, max_dets=100):
    """将网络输出 [N, S, S, 5*B + C] 解码为每张图的检测结果列表。
    每个框的最终分数 = Pr(Class_c | Object) * conf（课件第 42 页）。
    """
    N = pred.shape[0]
    device = pred.device
    pred_boxes = pred[..., : B * 5].view(N, S, S, B, 5)
    pred_cls = pred[..., B * 5 :]                                        # [N, S, S, C]

    # 转为像素坐标 (x1, y1, x2, y2)
    xyxy_norm = _cell_boxes_to_xyxy(pred_boxes[..., :4], S)              # [N, S, S, B, 4]
    xyxy_px = xyxy_norm.clone()
    xyxy_px[..., [0, 2]] = (xyxy_px[..., [0, 2]] * float(img_w)).clamp(0.0, float(img_w))
    xyxy_px[..., [1, 3]] = (xyxy_px[..., [1, 3]] * float(img_h)).clamp(0.0, float(img_h))

    confs = pred_boxes[..., 4]                                           # [N, S, S, B]
    # 类别条件概率 × 框置信度 -> [N, S, S, B, C]
    cls_scores = confs.unsqueeze(-1) * pred_cls.unsqueeze(3)
    best_scores, best_labels = cls_scores.max(dim=-1)                    # [N, S, S, B]

    results = []
    for i in range(N):
        boxes_i = xyxy_px[i].reshape(-1, 4)
        scores_i = best_scores[i].reshape(-1)
        labels_i = best_labels[i].reshape(-1)

        keep = scores_i >= score_thr
        boxes_i = boxes_i[keep]
        scores_i = scores_i[keep]
        labels_i = labels_i[keep]

        valid = ((boxes_i[:, 2] - boxes_i[:, 0]) > 2.0) & ((boxes_i[:, 3] - boxes_i[:, 1]) > 2.0)
        boxes_i, scores_i, labels_i = boxes_i[valid], scores_i[valid], labels_i[valid]

        if apply_nms and boxes_i.numel() > 0:
            boxes_i, scores_i, labels_i = multiclass_nms(boxes_i, scores_i, labels_i, iou_thr=nms_thr, max_dets=max_dets)

        results.append({"boxes": boxes_i, "labels": labels_i, "scores": scores_i})
    return results


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # 快速自检：python model.py（验证 7x7 网格输出形状、五项损失与 98 框解码）
    m = YOLOv1(num_classes=20, S=7, B=2, backbone="simple", base=32)
    x = torch.randn(2, 3, 224, 224)
    y = m(x)
    print("VOC20 输出形状:", tuple(y.shape), "（单图 %d 个数）| 参数量: %.2fM"
          % (y[0].numel(), count_params(m) / 1e6))
    tgt = torch.zeros(2, 7, 7, 25)
    tgt[0, 3, 3, :5] = torch.tensor([0.5, 0.5, 0.4, 0.4, 1.0])
    tgt[0, 3, 3, 5 + 6] = 1.0
    loss_fn = YOLOv1Loss(S=7, B=2, C=20)
    ld = loss_fn(y, tgt)
    ld["loss"].backward()
    dets = decode_yolo_predictions(y.detach(), 224, 224, S=7, B=2, score_thr=0.01)
    print("反向传播成功 | loss=%.4f (coord=%.4f obj=%.4f noobj=%.4f cls=%.4f) | 解码框数=%d"
          % (ld["loss"].item(), ld["coord"].item(), ld["obj"].item(), ld["noobj"].item(), ld["cls"].item(),
             len(dets[0]["boxes"])))
