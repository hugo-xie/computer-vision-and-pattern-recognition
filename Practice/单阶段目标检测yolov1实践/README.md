# YOLOv1 目标检测：训练与测试（PASCAL VOC 2007）

单阶段检测教学代码：
**整张图只做一次前向传播，直接回归 `S × S × (5B + C)` 网格张量**（无候选区域、无 RoI Pooling），再经阈值过滤与 NMS 得到最终检测框。

与 `rcnn_det/` 共用同一份数据集与评价指标，方便直接对比两阶段（R-CNN 家族）与单阶段（YOLOv1）在速度与精度上的取舍。
默认仅依赖 **PyTorch + NumPy + Pillow**，CPU / NVIDIA GPU / Apple 芯片(MPS) 均可直接运行。

```
yolov1_det/
├── download_data.py   下载并解压 PASCAL VOC 2007（与 rcnn_det/ 相同，已下过可直接复用）
├── dataset.py         VOC XML 解析、数据增强、YOLOv1 S×S 网格真值编码（encode_yolo_target）
├── model.py           YOLOv1 网络 + 五项加权平方误差损失（YOLOv1Loss）+ 98 框解码与 NMS
├── utils.py           IoU、NMS、AP/mAP@0.5 评估、7×7 网格与目标中心红点绘制
├── train.py           训练（余弦学习率、混合精度、保存最佳 mAP 模型、断点续训）
├── test.py            测试集评估与测速 + 三列对比可视化（网格中心 | NMS前 | NMS后）+ 单图检测
└── requirements.txt
```

---

## 1. 数据集：PASCAL VOC 2007（与 `rcnn_det/` 共用）

| 项目 | 说明 |
|---|---|
| 简易默认设置 | **默认筛选 `car, cat, dog` 3 类**（与 `rcnn_det/` 完全一致，便于直接横向对比 mAP 与 FPS） |
| 完整模式 | 传入 `--classes all` 切换到完整 20 类 VOC 2007，每格输出 `2×5 + 20 = 30` 维，整图 `7×7×30 = 1470` 个数（与课件第 39、41 页完全一致） |
| 主页 | https://thor.robots.ox.ac.uk/pascal/VOC/voc2007/ |

### 下载或复用方式（任选其一）

**若已在 `rcnn_det/` 下载过数据集，无需重复下载**，直接通过 `--data-root` 共用即可：

```bash
python train.py --data-root ../rcnn_det/data/VOCdevkit/VOC2007
python test.py  --data-root ../rcnn_det/data/VOCdevkit/VOC2007
```

**方式 A：一键脚本（支持断点续传）**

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

**方式 C：用 torchvision 下载（已装 torchvision 时）**

```python
from torchvision.datasets import VOCDetection
VOCDetection(root="data", year="2007", image_set="trainval", download=True)
VOCDetection(root="data", year="2007", image_set="test", download=True)  # 可选
```

---

## 2. 环境

```bash
pip install -r requirements.txt
# 有 NVIDIA 显卡时，建议按 https://pytorch.org 安装对应 CUDA 版本的 torch
```

Python ≥ 3.8，PyTorch ≥ 1.10。快速自检网络输出维度（`7×7×30`）与五项损失：

```bash
python model.py
```

---

## 3. 训练

```bash
python train.py                                                # 默认：224×224，S=7，B=2，3 类，40 轮
python train.py --data-root ../rcnn_det/data/VOCdevkit/VOC2007 # 复用 rcnn_det 数据集
```

常用参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--data-root` | `data/VOCdevkit/VOC2007` | 数据集路径 |
| `--classes` | `default` | `default` = `car,cat,dog`；`all` = 完整 20 类（7×7×30）；或逗号分隔自定义类 |
| `--backbone` | `simple` | `simple`（纯 PyTorch 轻量 Darknet）；`resnet18`（ImageNet 预训练，需装 torchvision） |
| `--head` | `conv` | `conv`（全卷积网格头，权重跨格子共享、小数据集泛化更好）；`fc`（原论文全局全连接头，参数量大） |
| `--base` | `32` | `simple` 骨干宽度（`16` 适合 CPU 试跑，`32` 标准） |
| `--img-size` | `224` | 输入缩放边长（默认 `224` 经 stride=32 恰好得 `7×7`；可设为原论文 `448`） |
| `--grid-size` | `7` | 网格划分数 `S`（原论文与课件为 7） |
| `--num-boxes` | `2` | 每格预测框数 `B`（原论文与课件为 2，共 `7×7×2 = 98` 个框） |
| `--lambda-coord` | `5.0` | 定位坐标损失权重 `λ_coord` |
| `--lambda-noobj` | `0.5` | 无物体置信度损失权重 `λ_noobj` |
| `--epochs` | `40` | 训练轮数 |
| `--batch-size` | `16` | 批大小 |
| `--lr` | `1e-3` | AdamW 初始学习率（余弦退火到 0） |
| `--resume` | — | 从 `checkpoints/last.pt` 继续训练 |
| `--time-limit` | `0` | 跑满 N 分钟后保存退出（配合 `--resume` 分段训练） |
| `--subset` | `0` | 只用前 N 张训练图，CPU 上快速试跑 |

只有 CPU 时，可以先用轻量配置快速跑通：

```bash
python train.py --img-size 224 --base 16 --subset 200 --epochs 10 --batch-size 8 --workers 0
```

若装了 `torchvision` 且有 GPU，跑原论文 20 类 448×448 设置：

```bash
python train.py --backbone resnet18 --classes all --img-size 448 --epochs 40 --lr 3e-4
```

训练输出：`checkpoints/best.pt`（验证 mAP@0.5 最高）、`checkpoints/last.pt`、`checkpoints/log.csv`。

---

## 4. 测试与推理

```bash
python test.py                                  # 在测试集上评估 checkpoints/best.pt
python test.py --image path/to/your_photo.jpg   # 对任意一张图片做预测
```

输出到 `results/`：
- `test_metrics.txt`：总体 `mAP@0.5`、各类别 `AP@0.5 / Precision / Recall`、平均 TP-IoU、**单张耗时（ms）与 FPS**
- `test_vis.png`：每行 3 列 —— **真值 + 7×7 网格与目标中心红点 | NMS 前候选框 | NMS 后最终预测框**（直接复现课件第 40、43 页）
- `per_image.csv`：每张测试图的 TP / FP / FN / F1 / 平均 IoU
- 单张预测时：`<文件名>_det.png`

---

## 5. 代码要点（对照第 8 章课件）

| 课件核心概念 | 对应代码位置 | 关键细节 |
|---|---|---|
| 整图一次回归 `7×7×(5B+C)`（第 39、41 页） | `model.py`：`YOLOv1` | 没有候选框与 RoI Pooling，一次前向直接输出定长张量（支持 `--head conv` / `--head fc` 对比） |
| 谁负责这个目标（第 40 页） | `dataset.py`：`encode_yolo_target` | 目标中心 `(cx, cy)` 落入格子 `(row, col)` 即由该格负责，回归相对偏移 `(dx, dy)` |
| 置信度 `Pr(Object)×IoU`（第 42 页） | `model.py`：`YOLOv1Loss` | 训练时选每格 IoU 最高的框为负责框，其置信度目标为实时 `IoU(pred, GT)` |
| 五项损失与 `√w, √h` | `model.py`：`YOLOv1Loss` | `λ_coord=5` 强化定位、`λ_noobj=0.5` 抑制空网格、`√w/√h` 均衡大小目标误差 |
| 推理 98 框 → 阈值 → NMS（第 43 页） | `model.py`：`decode_yolo_predictions` | 最终分数 = `Pr(Class|Object) × conf`，先阈值过滤再做同类 NMS |

### 可以做的小实验

1. **单阶段 vs 两阶段对比**：用同样的 `--classes default`、`--backbone` 和 `--data-root`，对比 `rcnn_det/`（Faster R-CNN）与 `yolov1_det/`（YOLOv1）的 `mAP@0.5`、平均 `TP-IoU` 与 `FPS`（复现课件第 44 页的速度/定位取舍）。
2. **网格粗细对小目标的影响**：分别用 `--grid-size 7` 与 `--grid-size 14` 训练，观察密集/小目标场景下同格冲突和召回率的变化（对应课件第 45-46 页）。
3. **调阈值看 PR 权衡**：运行 `test.py` 时修改 `--score-thr`（0.1 / 0.25 / 0.5 / 0.7）和 `--nms-thr`（0.3 / 0.45 / 0.7），对照 `test_vis.png` 里的“NMS 前 vs NMS 后”两列（对应课件第 43 页）。
4. **调损失权重**：修改 `--lambda-coord`（1.0 vs 5.0）和 `--lambda-noobj`（0.1 vs 0.5 vs 1.0），观察定位精度（TP-IoU）与误检率（FP）如何变化。
