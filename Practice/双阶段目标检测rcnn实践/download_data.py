"""下载并解压 PASCAL VOC 2007 目标检测数据集

    python download_data.py                    # 下载 trainval(439MB) + test(430MB) 到 data/VOCdevkit/VOC2007/
    python download_data.py --trainval-only    # 仅下载 trainval(439MB)，自动用官方 val.txt 作测试集
    python download_data.py --root D:/datasets # 指定其他目录

已下载过的压缩包会自动跳过；中途断开可重新运行，会从断点继续下载。
"""
import argparse
import os
import tarfile
import urllib.error
import urllib.request

# 牛津 VGG 官方 HTTPS 地址（与 torchvision.datasets.VOCDetection 同源，无需注册）
TRAINVAL_URL = "https://thor.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar"  # 约 439 MB
TEST_URL = "https://thor.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtest_06-Nov-2007.tar"          # 约 430 MB


def download(url, dst):
    done = os.path.getsize(dst) if os.path.exists(dst) else 0
    req = urllib.request.Request(url, headers={"Range": "bytes=%d-" % done} if done else {})
    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as e:
        if e.code == 416:  # 已经下载完整
            return
        raise
    if done and resp.status != 206:  # 服务器没有按断点续传返回，重新下载
        done, mode = 0, "wb"
    else:
        mode = "ab"
    total = done + int(resp.headers.get("Content-Length", 0))
    with open(dst, mode) as f:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                print(
                    "\r  %s  %.1f / %.1f MB (%.0f%%)"
                    % (os.path.basename(dst), done / 2**20, total / 2**20, 100 * done / total),
                    end="",
                    flush=True,
                )
    print()


def main():
    p = argparse.ArgumentParser(description="下载并解压 PASCAL VOC 2007 数据集")
    p.add_argument("--root", default="data", help="数据根目录，解压后生成 <root>/VOCdevkit/VOC2007/")
    p.add_argument("--trainval-only", action="store_true", help="仅下载 trainval（约 439 MB，不下载 test）")
    args = p.parse_args()

    os.makedirs(args.root, exist_ok=True)
    voc_dir = os.path.join(args.root, "VOCdevkit", "VOC2007")
    splits_dir = os.path.join(voc_dir, "ImageSets", "Main")

    tasks = [(TRAINVAL_URL, os.path.join(splits_dir, "trainval.txt"), "trainval")]
    if not args.trainval_only:
        tasks.append((TEST_URL, os.path.join(splits_dir, "test.txt"), "test"))

    for url, marker, tag in tasks:
        if os.path.isfile(marker):
            print("已存在 %s（%s），跳过" % (tag, marker))
            continue
        tar_path = os.path.join(args.root, os.path.basename(url))
        print("下载 %s:" % tag, url)
        download(url, tar_path)
        print("解压", tar_path)
        with tarfile.open(tar_path) as t:
            t.extractall(args.root)
        os.remove(tar_path)

    img_dir = os.path.join(voc_dir, "JPEGImages")
    n_img = len([f for f in os.listdir(img_dir) if f.endswith(".jpg")]) if os.path.isdir(img_dir) else 0
    print("完成：%s  （JPEGImages/ 下 %d 张 jpg）" % (voc_dir, n_img))


if __name__ == "__main__":
    main()
