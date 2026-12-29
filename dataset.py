"""飞桨英文盲文数据集。先运行 prepare_dataset.py，再运行本脚本检查全部批次。"""

import random
from collections import Counter
from pathlib import Path

import numpy as np
import paddle
from paddle.vision import transforms as T
from PIL import Image

from config import (
    BATCH_SIZE, CLASS_NAMES, IMAGE_SIZE, MEAN, NUM_CLASSES, NUM_WORKERS,
    SEED, STD, TEST_DIR, TRAIN_DIR, VAL_DIR,
)


# 把 PIL 图片变成模型需要的 3×224×224 张量。training=True 才额外加亮度扰动。24 组正式实验还有 OnlineDataset 的增强，入口在 run_24_experiments.py。
def build_transforms(training=False):
    """训练只增加轻微亮度扰动，验证、测试和单张推理共用确定性预处理。"""
    # Resize 将 28×28 的方图按双线性插值缩放到 224×224，不改变宽高比。
    # 统一尺寸便于同一批次堆叠，也让三个 CNN 接收相同的输入。放大不会增加原图细节。
    # steps 按顺序存预处理操作；Compose 会按这个顺序处理同一张图。
    steps = [T.Resize(IMAGE_SIZE, interpolation="bilinear")]

    # 答辩重点：盲文由 2 列 × 3 行的点位编码，位置决定字母含义。
    # 禁用 RandomHorizontalFlip 和 RandomVerticalFlip。左右翻转会交换两列，
    # 例如 d 会变成 f，e 会变成 i。上下翻转会互换首行和末行，例如 m 会变成 u。
    # 若仍保留原标签，模型就会学到互相矛盾的监督信号。b/d、p/q、m/w 等字母也要
    # 靠点位和点数区分，不能把普通印刷字母的镜像关系直接套用到盲文上。
    if training:
        # 仅在训练时随机调节约 ±5% 的亮度，模拟光照变化，保持每个点的位置不变。
        steps.append(T.BrightnessTransform(0.05))

    # ToTensor 将 PIL 的 RGB 图由 HWC 排列改为 CNN 使用的 CHW 排列，
    # 同时把 uint8 像素从 [0, 255] 缩放至 [0, 1]，所以不需要再手动除以 255。
    # CHW 是通道、高、宽。RGB 三个通道放在第 0 维。
    steps.append(T.ToTensor(data_format="CHW"))
    # Normalize 对 R、G、B 三个通道分别计算 (x - mean) / std。
    # 使用 ImageNet 的统计量，便于后续加载预训练模型，并保持不同网络的输入尺度一致。
    # 这里不从验证集或测试集估计均值和标准差，避免让评估数据参与预处理参数拟合。
    steps.append(T.Normalize(mean=MEAN, std=STD, data_format="CHW"))
    # 返回一个可直接调用的预处理对象，不在这里读取图片。
    return T.Compose(steps)


class BrailleDataset(paddle.io.Dataset):
    """按固定 a-z 顺序建立索引。初始化只记文件路径，取样时再解码。"""

    # root_dir 是包含 a～z 子目录的数据根目录，transform 是预处理。不传时用默认预处理。
    def __init__(self, root_dir, transform=None):
        super().__init__()
        self.root_dir = Path(root_dir)
        self.transform = transform if transform is not None else build_transforms()
        # self.samples 存 (文件路径, 整数标签)。label 从 0 数到 25；letter 是对应的 a～z 目录名。
        self.samples = []
        for label, letter in enumerate(CLASS_NAMES):
            folder = self.root_dir / letter
            # folder 是当前字母目录。paths 只收集 .jpg，排序后每次遍历顺序相同。
            paths = sorted(folder.glob("*.jpg"))
            if not paths:
                raise FileNotFoundError(f"{folder} 缺少图像，请先运行 prepare_dataset.py")
            self.samples.extend((path, label) for path in paths)

    # 让 DataLoader 知道这个数据集有多少张图。
    def __len__(self):
        return len(self.samples)

    # index 是要读取的第几条记录。用 path 打开图片，转成 RGB，再用自带的 transform 得到 tensor。
    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        # 返回标量而非 [label]，这样组批后标签形状是 [B]，类型为交叉熵需要的 int64。
        return tensor, np.int64(label)


# 按训练、验证、测试的顺序建三个加载器。batch_size 是一批的张数，num_workers 是读图子进程数。
def create_dataloaders(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS):
    """顺序返回 train_loader、val_loader、test_loader，可直接解包。"""
    # loaders 收集三个加载器。root 是当前数据目录，training 用来决定是否扰动亮度及打乱图片顺序。
    loaders = []
    for root in (TRAIN_DIR, VAL_DIR, TEST_DIR):
        training = root == TRAIN_DIR
        # dataset 按路径找图片；loader 把图片和标签组批后交给模型。
        dataset = BrailleDataset(root, build_transforms(training))
        loader = paddle.io.DataLoader(
            dataset,
            batch_size=batch_size,
            # 索引按字母排序。训练时 shuffle=True，每轮打乱顺序，避免连续批次只见到
            # 少数类别。验证和测试保持原顺序，方便将错误预测对应回具体图片。
            shuffle=training,
            # drop_last=False 表示保留不足一批的尾部。批量为 32 时，训练还剩 4 张，
            # 验证和测试各剩 10 张。小数据集不浪费训练样本，评估也覆盖所有字母。
            # 后续计算准确率应使用总正确数除以总样本数，避免尾批与整批权重相同。
            drop_last=False,
            num_workers=num_workers,
            return_list=True,
        )
        loaders.append(loader)
    return tuple(loaders)


# 不训练模型。读完三个子集，检查每批图像和标签的形状、类型，以及每类实际读了多少张。
def main():
    random.seed(SEED)
    np.random.seed(SEED)
    paddle.seed(SEED)
    print(f"PaddlePaddle {paddle.__version__}    设备 {paddle.device.get_device()}")
    # split 是当前子集的名字，loader 给出一批批数据，size 是该子集总张数，counts 按标签累计张数。
    for split, loader in zip(("train", "val", "test"), create_dataloaders()):
        size = len(loader.dataset)
        counts = Counter()
        # batch_index 从 0 开始；images 是一批图片，labels 是对应编号。n = min(每批上限, 总张数 − 已完整跨过的张数)，最后一批可能不满。
        for batch_index, (images, labels) in enumerate(loader):
            n = min(BATCH_SIZE, size - batch_index * BATCH_SIZE)
            if list(images.shape) != [n, 3, *IMAGE_SIZE] or list(labels.shape) != [n]:
                raise ValueError(f"{split} 第 {batch_index + 1} 批形状异常：{images.shape}, {labels.shape}")
            if images.dtype != paddle.float32 or labels.dtype != paddle.int64:
                raise TypeError(f"类型异常：{images.dtype}, {labels.dtype}")
            if batch_index == 0:
                print(f"{split:5} 首批图像 {list(images.shape)}，标签 {list(labels.shape)}，{images.place}")
            counts.update(labels.numpy().tolist())
        # expected 按均匀划分计算每个编号该出现多少次：每类张数 = 子集总张数 // 26。
        expected = {i: size // NUM_CLASSES for i in range(NUM_CLASSES)}
        if sum(counts.values()) != size or counts != expected:
            raise ValueError(f"{split} 标签分布或读取数量有误：{counts}")
        print(f"      共 {size:,} 张，{len(counts)} 类，每类 {counts[0]} 张，"
              f"{len(loader)} 批，尾批 {n} 张")
    print("全部批次通过形状、类型和标签计数检查。")


if __name__ == "__main__":
    main()
