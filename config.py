"""英文盲文 26 分类实验的公共配置。所有路径都相对于本文件所在的工程目录。"""

# 【公共配置】Path 拼接路径时适配系统分隔符；用脚本自身位置定位项目，不依赖从哪个目录启动。
from pathlib import Path


# ROOT_DIR 是本文件所在的项目根；SOURCE_DIR 指原始解压图像，DATA_DIR 指划分完后的目录。
ROOT_DIR = Path(__file__).resolve().parent
SOURCE_DIR = ROOT_DIR / "source_braille" / "extracted" / "Dataset" / "images"
DATA_DIR = ROOT_DIR / "data"
# TRAIN/VAL/TEST 三个路径分别指训练、验证和测试子集；DEMO_DIR 只放展示样本，不是正式测试路径。
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
TEST_DIR = DATA_DIR / "test"
DEMO_DIR = ROOT_DIR / "demo_samples"
# MODELS_DIR 存权重及模型记录；RESULTS_DIR 存实验输出，STATS_PATH 是统计 JSON，FIGURE_PATH 是分布图。
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
STATS_PATH = RESULTS_DIR / "dataset_stats.json"
FIGURE_PATH = RESULTS_DIR / "fig1_dataset_distribution.png"

# 下标就是交叉熵使用的整数标签，三个子集和后续三种网络共用这一顺序。
# CLASS_NAMES 的固定顺序把 a–z 转成 0–25；CLASS_NAMES_CN 用字母键生成界面显示名；NUM_CLASSES 决定末层输出数。
CLASS_NAMES = tuple("abcdefghijklmnopqrstuvwxyz")
CLASS_NAMES_CN = {letter: f"字母 {letter.upper()}" for letter in CLASS_NAMES}
NUM_CLASSES = 26
# SPLIT_RATIOS 是训练/验证/测试比例；SEED 是随机种子，为可复查而固定，不能保证不同设备位级一致。
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42

# IMAGE_SIZE 是标准网络空间尺寸；MEAN 与 STD 按 R/G/B 顺序给出，逐通道执行 (x−均值)/标准差。
IMAGE_SIZE = (224, 224)  # 高、宽
MEAN = (0.485, 0.456, 0.406)  # ImageNet RGB 均值，输入像素已缩放到 [0, 1]
STD = (0.229, 0.224, 0.225)

# 后续模型对比的起始超参数，尚未根据验证集调优。
# BATCH_SIZE 是一批样本数，NUM_WORKERS=0 表示主进程读取；EPOCHS 每组遍历训练集的次数。
BATCH_SIZE = 32
NUM_WORKERS = 0  # Windows 默认在主进程读取，便于调试和复现
EPOCHS = 50
# 下两项是公共默认学习率和正则强度；批量实验的实际学习率/衰减由对应实验配置决定。
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
