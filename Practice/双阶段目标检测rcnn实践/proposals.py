"""教学版 Selective Search 区域提议算法（纯 NumPy + Pillow，对照课件第 25 页）

核心四步（与课件第 25 页一一对应）：
  1. 过分割（Over-segmentation）：在缩小后的图像上用颜色 + 空间坐标的局部 k-means
     将图像划分为若干颜色/位置一致的小区域（超像素）
  2. 计算相似度（Similarity）：对相邻区域综合比较三类特征：
     - 颜色相似度（颜色直方图交集）
     - 尺寸相似度（优先合并小区域，防止单个大区域吞噬一切）
     - 填充率相似度（合并后外接矩形越紧凑、空隙越少越优先合并）
  3. 贪心层次合并（Hierarchical Merging）：反复合并最相似的相邻区域对，
     每一步合并都记下新区域的外接框，从细到粗得到多尺度候选框
  4. 收集与去重：合并所有初始区域与层次合并框，按边界框去重并补充少量粗粒度兜底框，
     保证对不同大小目标的召回率。

说明：真实 Selective Search（Uijlings et al., IJCV 2013）使用 Felzenszwalb 图分割与
多种颜色空间。这里为了不依赖 opencv-contrib 且保持代码简明易读，采用课件第 25 页所示的
“局部聚类过分割 + 多相似度贪心合并”教学实现，每张图约耗时 20~40 ms，并支持磁盘缓存。
"""
import os
import numpy as np
from PIL import Image


def _oversegment(img_rgb, grid=8, iters=3, spatial_weight=0.35):
    """快速局部颜色+空间 k-means 过分割，输出标签图 [H, W]（值域 0..K-1）"""
    H, W, _ = img_rgb.shape
    rgb = img_rgb.astype(np.float32) / 255.0
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    yy /= max(H, 1)
    xx /= max(W, 1)

    # 在均匀网格上初始化 grid x grid 个聚类中心
    sy = np.linspace(0.5 / grid, 1.0 - 0.5 / grid, grid)
    sx = np.linspace(0.5 / grid, 1.0 - 0.5 / grid, grid)
    cy, cx = np.meshgrid(sy, sx, indexing="ij")
    cy = cy.reshape(-1)
    cx = cx.reshape(-1)
    iy = np.clip((cy * H).astype(np.int32), 0, H - 1)
    ix = np.clip((cx * W).astype(np.int32), 0, W - 1)
    # 中心特征: [K, 5] -> (R, G, B, y*w, x*w)
    centers = np.stack([rgb[iy, ix, 0], rgb[iy, ix, 1], rgb[iy, ix, 2],
                        cy * spatial_weight, cx * spatial_weight], axis=1)

    feats = np.stack([rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2],
                      yy * spatial_weight, xx * spatial_weight], axis=-1).reshape(-1, 5)
    K = centers.shape[0]
    labels = np.zeros(H * W, dtype=np.int32)

    for _ in range(iters):
        # 向量化计算欧氏距离平方: ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x·c
        f_sq = np.sum(feats * feats, axis=1, keepdims=True)
        c_sq = np.sum(centers * centers, axis=1, keepdims=True).T
        dist = f_sq + c_sq - 2.0 * (feats @ centers.T)
        labels = np.argmin(dist, axis=1).astype(np.int32)

        counts = np.bincount(labels, minlength=K).astype(np.float32)
        non_empty = counts > 0
        for d in range(5):
            sums = np.bincount(labels, weights=feats[:, d], minlength=K)
            centers[non_empty, d] = sums[non_empty] / counts[non_empty]

    return labels.reshape(H, W)


def _color_hist(pixels, bins=8):
    """计算区域的归一化 RGB 颜色直方图（3 * bins 维）"""
    h = np.empty(3 * bins, dtype=np.float32)
    for c in range(3):
        hist, _ = np.histogram(pixels[:, c], bins=bins, range=(0, 256))
        h[c * bins : (c + 1) * bins] = hist
    s = h.sum()
    return h / s if s > 0 else h


def _pair_similarity(ra, rb, img_area):
    """计算两个相邻区域的综合相似度 = 颜色 + 尺寸 + 填充率（课件第 25 页）"""
    # 1) 颜色直方图交集相似度
    s_color = float(np.minimum(ra["hist"], rb["hist"]).sum())
    # 2) 尺寸相似度：区域越小越优先合并
    s_size = 1.0 - (ra["size"] + rb["size"]) / float(img_area)
    # 3) 填充率相似度：合并后的外接框越紧凑越像同一个物体
    x1 = min(ra["bbox"][0], rb["bbox"][0])
    y1 = min(ra["bbox"][1], rb["bbox"][1])
    x2 = max(ra["bbox"][2], rb["bbox"][2])
    y2 = max(ra["bbox"][3], rb["bbox"][3])
    bb_area = max((x2 - x1 + 1) * (y2 - y1 + 1), 1)
    s_fill = 1.0 - (bb_area - ra["size"] - rb["size"]) / float(img_area)
    return 0.45 * s_color + 0.30 * s_size + 0.25 * s_fill


def _dedup_boxes_np(boxes, iou_thr=0.85, max_boxes=200):
    """按外接框面积与重合度做轻量去重"""
    if len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    # 按像素位置四舍五入先去完全相同的重复框
    _, uniq_idx = np.unique(np.round(boxes, 1), axis=0, return_index=True)
    boxes = boxes[np.sort(uniq_idx)]
    if len(boxes) <= max_boxes:
        return boxes.astype(np.float32)

    # 简单贪心 IoU 去重，优先保留层次合并产生的大/中等区域，再补小区域
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order = np.argsort(-areas)
    keep = []
    for i in order:
        b = boxes[i]
        if keep:
            kb = boxes[keep]
            xx1 = np.maximum(b[0], kb[:, 0])
            yy1 = np.maximum(b[1], kb[:, 1])
            xx2 = np.minimum(b[2], kb[:, 2])
            yy2 = np.minimum(b[3], kb[:, 3])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            union = areas[i] + areas[keep] - inter
            if np.max(inter / np.maximum(union, 1e-6)) > iou_thr:
                continue
        keep.append(i)
        if len(keep) >= max_boxes:
            break
    return boxes[keep].astype(np.float32)


def _coarse_grid_proposals(W, H):
    """少量多尺度粗网格候选框（与区域合并互补，确保低对比度或跨边界目标也能被覆盖）"""
    boxes = []
    for scale in (0.25, 0.45, 0.70):
        for ratio in (0.65, 1.0, 1.5):
            bw = min(W, W * scale * (ratio ** 0.5))
            bh = min(H, H * scale / (ratio ** 0.5))
            step_x = max(bw * 0.5, W * 0.22)
            step_y = max(bh * 0.5, H * 0.22)
            y = 0.0
            while y <= H - bh + 1e-3:
                x = 0.0
                while x <= W - bw + 1e-3:
                    boxes.append([x, y, min(W, x + bw), min(H, y + bh)])
                    x += step_x
                y += step_y
    boxes.append([0.0, 0.0, float(W), float(H)])
    return np.array(boxes, dtype=np.float32)


def selective_search_proposals(img_pil, max_proposals=180, work_size=64, grid=8):
    """对单张 PIL 图像生成候选框，返回 float32 数组 [M, 4]，坐标位于原图尺度 (x1, y1, x2, y2)。"""
    orig_w, orig_h = img_pil.size
    small = np.asarray(img_pil.resize((work_size, work_size), Image.BILINEAR))
    H, W = small.shape[:2]
    img_area = H * W

    # ① 过分割
    seg = _oversegment(small, grid=grid, iters=3)

    # 收集每个初始区域的统计量与外接框
    regions = {}
    raw_boxes = []
    for rid in np.unique(seg):
        ys, xs = np.where(seg == rid)
        if len(ys) < 4:
            continue
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        regions[int(rid)] = {
            "size": int(len(ys)),
            "bbox": (x1, y1, x2, y2),
            "hist": _color_hist(small[ys, xs]),
        }
        raw_boxes.append([x1, y1, x2 + 1, y2 + 1])

    # 构建 4-邻域相邻区域集合
    neighbors = {rid: set() for rid in regions}
    h_diff = seg[:, :-1] != seg[:, 1:]
    for a, b in zip(seg[:, :-1][h_diff], seg[:, 1:][h_diff]):
        a, b = int(a), int(b)
        if a in neighbors and b in neighbors:
            neighbors[a].add(b)
            neighbors[b].add(a)
    v_diff = seg[:-1, :] != seg[1:, :]
    for a, b in zip(seg[:-1, :][v_diff], seg[1:, :][v_diff]):
        a, b = int(a), int(b)
        if a in neighbors and b in neighbors:
            neighbors[a].add(b)
            neighbors[b].add(a)

    # ② 计算所有相邻对的相似度
    sims = {}
    for a, nbs in neighbors.items():
        for b in nbs:
            if a < b:
                sims[(a, b)] = _pair_similarity(regions[a], regions[b], img_area)

    # ③ 贪心层次合并：反复合并最相似的相邻区域对
    next_id = (max(regions.keys()) + 1) if regions else 0
    while sims:
        (a, b), _ = max(sims.items(), key=lambda kv: kv[1])
        ra, rb = regions[a], regions[b]

        new_size = ra["size"] + rb["size"]
        new_bbox = (
            min(ra["bbox"][0], rb["bbox"][0]),
            min(ra["bbox"][1], rb["bbox"][1]),
            max(ra["bbox"][2], rb["bbox"][2]),
            max(ra["bbox"][3], rb["bbox"][3]),
        )
        new_hist = (ra["hist"] * ra["size"] + rb["hist"] * rb["size"]) / max(new_size, 1)

        regions[next_id] = {"size": new_size, "bbox": new_bbox, "hist": new_hist}
        raw_boxes.append([new_bbox[0], new_bbox[1], new_bbox[2] + 1, new_bbox[3] + 1])

        # 更新邻接表与相似度表
        merged_nbs = (neighbors[a] | neighbors[b]) - {a, b}
        for old in (a, b):
            for nb in neighbors[old]:
                key = (old, nb) if old < nb else (nb, old)
                sims.pop(key, None)
                if nb in neighbors:
                    neighbors[nb].discard(old)
            del neighbors[old]
            del regions[old]

        neighbors[next_id] = set()
        for nb in merged_nbs:
            if nb in regions:
                neighbors[next_id].add(nb)
                neighbors[nb].add(next_id)
                key = (nb, next_id) if nb < next_id else (next_id, nb)
                sims[key] = _pair_similarity(regions[nb], regions[next_id], img_area)
        next_id += 1

    # ④ 映射回原图尺度并合并粗网格兜底框
    sx = orig_w / float(W)
    sy = orig_h / float(H)
    if raw_boxes:
        ss_boxes = np.array(raw_boxes, dtype=np.float32)
        ss_boxes[:, [0, 2]] *= sx
        ss_boxes[:, [1, 3]] *= sy
    else:
        ss_boxes = np.zeros((0, 4), dtype=np.float32)

    all_boxes = np.concatenate([ss_boxes, _coarse_grid_proposals(orig_w, orig_h)], axis=0)
    # 过滤掉过窄/过小的碎片框
    bw = all_boxes[:, 2] - all_boxes[:, 0]
    bh = all_boxes[:, 3] - all_boxes[:, 1]
    keep = (bw >= max(8.0, orig_w * 0.04)) & (bh >= max(8.0, orig_h * 0.04))
    all_boxes = all_boxes[keep]

    return _dedup_boxes_np(all_boxes, iou_thr=0.82, max_boxes=max_proposals)


def get_cached_proposals(img_pil, cache_dir, name, max_proposals=180):
    """读取或计算单张图像的 Selective Search 候选框，并缓存到磁盘以加速多轮训练"""
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(cache_dir, "%s_%d.npy" % (name, max_proposals))
        if os.path.isfile(cache_path):
            return np.load(cache_path)
    boxes = selective_search_proposals(img_pil, max_proposals=max_proposals)
    if cache_dir:
        np.save(cache_path, boxes)
    return boxes


if __name__ == "__main__":
    # 快速自检：python proposals.py
    import time
    dummy = Image.fromarray(np.random.randint(0, 255, (320, 400, 3), dtype=np.uint8))
    t0 = time.time()
    props = selective_search_proposals(dummy, max_proposals=180)
    print("生成候选框: %d 个，耗时: %.1f ms，范围: [%.1f, %.1f]" % (
        len(props), (time.time() - t0) * 1000, props.min(), props.max()))
