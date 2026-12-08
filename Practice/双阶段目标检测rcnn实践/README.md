# R-CNN 家族目标检测：R-CNN / Fast R-CNN / Faster R-CNN（共用训练与测试框架）

两阶段检测教学代码：
**只需切换 `--model` 参数，即可在同一份代码、同一数据集上训练和测试 R-CNN、Fast R-CNN、Faster R-CNN**，直观对比“逐框卷积 → 整图共享卷积 + RoI Pooling → RPN 端到端提候选”的演进与速度差异。

默认仅依赖 **PyTorch + NumPy + Pillow**（纯 Python 实现 Selective Search、RoI Pooling、9 锚框 RPN、NMS 与 mAP@0.5），CPU / NVIDIA GPU / Apple 芯片(MPS) 都能直接运行。

```
rcnn_det/
├── download_data.py   下载并解压 PASCAL VOC 2007（支持断点续传，可选仅下 439MB trainval）
├── dataset.py         VOC XML 解析、类别筛选（默认简易 3 类 car/cat/dog，可切 20 类）、同步框增强
├── proposals.py       纯 NumPy 教学版 Selective Search（过分割 → 相似度 → 贪心合并 + 磁盘缓存）
├── model.py           共享骨干 + RoI Pooling + RPN + RCNN / FastRCNN / FasterRCNN 三代模型
├── utils.py           框格式转换、IoU、NMS、(dx,dy,dw,dh) 编解码、Smooth L1、AP/mAP@0.5、可视化
├── train.py           统一训练脚本（--model rcnn | fast_rcnn | faster_rcnn）
├── test.py            统一测试与测速脚本 + 可视化 + 单张图片检测
└── requirements.txt
```

---

## 1. 数据集：PASCAL VOC 2007（与 `yolov1_det/` 共用）

| 项目 | 说明 |
|---|---|
| 内容 | 经典目标检测基准数据集，也是第 8 章课件所有对比表格（R-CNN / Fast / Faster / YOLOv1）的标准基准 |
| 简易默认设置 | **默认筛选 `car, cat, dog` 3 类**（目标大且类别特征鲜明，同时包含大量多车/多目标场景，约 1400 张训练验证图，几轮即可见效） |
| 完整模式 | 传入 `--classes all` 即可切换为完整 20 类 VOC 2007（21 类输出 = 20 类 + 背景，与课件数字完全一致） |
| 划分 | 官方 `trainval` 5011 张（按固定种子 9:1 切分 train / val）、官方 `test` 4952 张；若仅下载 `trainval`，自动切 `train.txt` 训练、`val.txt` 测试 |
| 主页 | https://thor.robots.ox.ac.uk/pascal/VOC/voc2007/ |

为什么选它：牛津 VGG 官方直链（与 `unet_seg` 同一服务器），**无需注册**；一张图里常有多个目标，能真正观察到变长输出、NMS 去重与两阶段定位优势；默认 3 类子集轻量易收敛，且与 `yolov1_det/` 完全共用同一份数据。

### 下载方式（任选其一）

**方式 A：一键脚本（推荐，支持断点续传）**

```bash
python download_data.py                  # 下载完整 trainval(439MB) + test(430MB) 到 data/VOCdevkit/VOC2007/
python download_data.py --trainval-only  # 仅下载 trainval(439MB)，自动用官方 val.txt 作测试集
```

**方式 B：手动下载**

```bash
mkdir -p data && cd data
wget https://thor.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar   # 约 439 MB
wget https://thor.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtest_06-Nov-2007.tar       # 约 430 MB（可选）
tar -xf VOCtrainval_06-Nov-2007.tar
tar -xf VOCtest_06-Nov-2007.tar
```

Windows 没有 `wget` 时，直接把链接粘贴到浏览器下载，用 7-Zip 解压到 `data/` 下即可。

**方式 C：用 torchvision 下载（已装 torchvision 时）**

```python
from torchvision.datasets import VOCDetection
VOCDetection(root="data", year="2007", image_set="trainval", download=True)
VOCDetection(root="data", year="2007", image_set="test", download=True)  # 可选
```

解压后的目录结构应为：

```
data/VOCdevkit/VOC2007/
├── JPEGImages/          000001.jpg …
├── Annotations/         000001.xml …
└── ImageSets/
    └── Main/
        ├── train.txt
        ├── val.txt
        ├── trainval.txt
        └── test.txt     （若用 --trainval-only 则无此文件，代码自动改用 val.txt 测试）
```

> 若在 `yolov1_det/` 中已经下载过该数据集，无需重复下载，训练/测试时直接加 `--data-root ../yolov1_det/data/VOCdevkit/VOC2007` 即可共用。

---

## 2. 环境

```bash
pip install -r requirements.txt
# 有 NVIDIA 显卡时，建议按 https://pytorch.org 安装对应 CUDA 版本的 torch
```

Python ≥ 3.8，PyTorch ≥ 1.10。快速自检三代模型前向与反向传播：

```bash
python model.py
python proposals.py
```

---

## 3. 训练（通过 `--model` 一键切换三代方法）

```bash
# 1) R-CNN（逐候选框裁剪变形 + 独立 CNN 前向）
python train.py --model rcnn

# 2) Fast R-CNN（整图一次 CNN + RoI Pooling）
python train.py --model fast_rcnn

# 3) Faster R-CNN（整图一次 CNN + RPN 9 锚框提候选 + RoI Pooling）
python train.py --model faster_rcnn
```

常用参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--model` | `faster_rcnn` | 切换模型：`rcnn` / `fast_rcnn` / `faster_rcnn` |
| `--classes` | `default` | `default` = `car,cat,dog`（3 类）；`all` = 完整 20 类；也可自定义如 `person,car` |
| `--backbone` | `simple` | `simple`（纯 PyTorch 轻量 CNN）；`resnet18`（加载 ImageNet 预训练权重，需装 torchvision，精度更高） |
| `--base` | `32` | `simple` 骨干宽度；`16` 更轻量适合 CPU，`32` 标准，`64` 更大 |
| `--img-size` | `320` | 输入缩放边长（建议 16 的倍数，如 `256` / `320` / `448`） |
| `--epochs` | `30` | 训练轮数 |
| `--batch-size` | `8` | 批大小（显存不够就调小） |
| `--lr` | `1e-3` | AdamW 初始学习率（余弦退火到 0） |
| `--num-proposals` | `180` | R-CNN / Fast R-CNN 的 Selective Search 候选框数量（首次运行会自动缓存到 `data/proposals_cache/`） |
| `--resume` | — | 从 `checkpoints/<model>/last.pt` 断点续训 |
| `--time-limit` | `0` | 跑满 N 分钟后自动保存退出（配合 `--resume` 分段训练） |
| `--subset` | `0` | 只用前 N 张训练图，CPU 上快速试跑 |

只有 CPU 时，可以先用轻量配置对比三代模型：

```bash
python train.py --model fast_rcnn   --img-size 256 --base 16 --subset 200 --epochs 8 --batch-size 4 --workers 0
python train.py --model faster_rcnn --img-size 256 --base 16 --subset 200 --epochs 8 --batch-size 4 --workers 0
python train.py --model rcnn        --img-size 256 --base 16 --subset 200 --epochs 8 --batch-size 4 --workers 0
```

若安装了 `torchvision` 且有 GPU，想获得更高 mAP 或跑 20 类完整 VOC2007：

```bash
python train.py --model faster_rcnn --backbone resnet18 --classes all --img-size 448 --epochs 25 --lr 3e-4
```

训练输出自动按模型分目录保存：`checkpoints/<model>/best.pt`（验证 mAP@0.5 最高）、`last.pt`、`log.csv`。

---

## 4. 测试与推理

```bash
# 在测试集上分别评估并测速
python test.py --model rcnn
python test.py --model fast_rcnn
python test.py --model faster_rcnn

# 对任意一张本地图片做检测
python test.py --model faster_rcnn --image path/to/your_photo.jpg
```

输出到 `results/<model>/`：
- `test_metrics.txt`：总体 `mAP@0.5`、各类别 `AP@0.5 / Precision / Recall / TP / FP / GT`、平均 TP-IoU、**单张候选耗时 + 网络前向耗时 + FPS**
- `test_vis.png`：每行“原图 + 绿色真值框 | 彩色预测框 + 类别 + 分数”
- `per_image.csv`：每张测试图的 TP / FP / FN / F1 / 平均 IoU（按 F1 排序即可找出漏检/误检最严重的样本）
- 单张预测时：`<文件名>_det.png`

---

## 5. 代码要点（对照第 8 章课件）

| 课件核心概念 | 对应代码位置 | 关键细节 |
|---|---|---|
| 框的两种表示 `(x1,y1,x2,y2)` ↔ `(cx,cy,w,h)` | `utils.py`：`xyxy_to_cxcywh` / `cxcywh_to_xyxy` | 分类可视化用角点，偏移回归用中心+宽高 |
| IoU 与 NMS（第 17-19 页） | `utils.py`：`box_iou`、`nms`、`multiclass_nms` | 按分数降序保留最高分框，抑制 `IoU > 0.45` 的同类重复框 |
| AP / mAP@0.5（第 20 页） | `utils.py`：`evaluate_detections` | 按分数降序匹配 `IoU >= 0.5` 的 GT，求 PR 曲线下面积再对类别取平均 |
| Selective Search（第 25 页） | `proposals.py`：`selective_search_proposals` | 过分割 → 颜色/尺寸/填充率相似度 → 贪心层次合并 → 收集多尺度候选框 |
| R-CNN 重复卷积瓶颈（第 26, 28 页） | `model.py`：`RCNN`、`crop_and_warp` | 每个候选框独立裁剪缩放到 `crop_size×crop_size`，分别前向一次 CNN |
| 正负样本划分（第 27 页） | `model.py`：`sample_rois` | `IoU >= 0.5` 正样本、`IoU < 0.3` 负样本、中间 `[0.3, 0.5)` 忽略 |
| Fast R-CNN + RoI Pooling（第 29-30 页） | `model.py`：`FastRCNN`、`RoIPool2d` | 整张图只跑 1 次 CNN，特征图上把每个 ROI 划为固定 `P×P` 网格取最大值 |
| 多任务损失 + Smooth L1（第 31 页） | `model.py`：`roi_multitask_loss`、`utils.py`：`smooth_l1_loss` | `L = L_cls + λ·[u≥1]·L_loc`，定位损失只对正样本计算 |
| Faster R-CNN + RPN 9 锚框（第 33-35 页） | `model.py`：`RegionProposalNetwork`、`generate_anchors` | 每位置 3 尺度 × 3 比例 = 9 个锚框；`IoU ≥ 0.7` 正、`< 0.3` 负，采样 256 个 1:1 训练 |

> **与 R-CNN 原论文的一点教学简化说明**：原论文（Girshick 2014）将 CNN 特征微调、21 类线性 SVM 和岭回归框修正分为 3 个离线阶段；为了使三代方法共用同一套训练脚本并支持端到端训练，本代码把 R-CNN 的最后一层统一为 Softmax + Smooth L1 联合头，但**完整保留了 R-CNN 逐候选框裁剪变形并重复前向 CNN 的本质差异**，测试时可清晰对比三代方法的推理延迟。

### 可以做的小实验

1. **三代速度对比**：用相同 `--backbone`、`--base`、`--img-size` 分别训练并用 `test.py` 评估 `rcnn`、`fast_rcnn`、`faster_rcnn`，把 `test_metrics.txt` 里的“候选耗时 / 网络前向耗时 / FPS / mAP@0.5”整理成对照表（复现课件第 36-37 页）。
2. **NMS 阈值与置信度阈值**：运行 `test.py` 时调整 `--nms-thr`（0.2 / 0.45 / 0.8）与 `--score-thr`（0.1 / 0.3 / 0.7），观察误检框、重复框和漏检的变化（对应课件第 19, 43 页）。
3. **迁移学习对比**：对比 `--backbone simple`（从头训练）与 `--backbone resnet18`（ImageNet 预训练），观察收敛速度与 mAP 提升（对应课件第 23 页）。
4. **打开 `per_image.csv`**：按 `f1` 从低到高排序，查看表现最差的测试样本，分析小目标、遮挡和密集场景下的失败原因（对应课件第 5-6 页）。
