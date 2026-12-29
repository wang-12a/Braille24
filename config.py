"""英文盲文 26 分类实验的公共配置。所有路径都相对于本文件所在的工程目录。"""

from pathlib import Path


# ROOT_DIR 是项目目录。其余路径从这里拼，不受终端当前所在目录影响。
ROOT_DIR = Path(__file__).resolve().parent
# SOURCE_DIR 放解压后的原始照片；DATA_DIR 放已经分好的数据。
SOURCE_DIR = ROOT_DIR / "source_braille" / "extracted" / "Dataset" / "images"
DATA_DIR = ROOT_DIR / "data"
# TRAIN_DIR 更新模型参数，VAL_DIR 选最佳轮次和实验，TEST_DIR 只做最终评估。
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
TEST_DIR = DATA_DIR / "test"
# DEMO_DIR 放答辩演示样本；MODELS_DIR 放模型权重和元数据，RESULTS_DIR 放统计、曲线和预测结果。
DEMO_DIR = ROOT_DIR / "demo_samples"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
# STATS_PATH 是数据集统计的 JSON，FIGURE_PATH 是画出来的样本分布图。
STATS_PATH = RESULTS_DIR / "dataset_stats.json"
FIGURE_PATH = RESULTS_DIR / "fig1_dataset_distribution.png"

# 下标就是交叉熵使用的整数标签，三个子集和后续三种网络共用这一顺序。
# CLASS_NAMES 把编号 0～25 对应到 a～z；CLASS_NAMES_CN 把每个字母转成界面的显示文本。
CLASS_NAMES = tuple("abcdefghijklmnopqrstuvwxyz")
CLASS_NAMES_CN = {letter: f"字母 {letter.upper()}" for letter in CLASS_NAMES}
NUM_CLASSES = 26
# SPLIT_RATIOS 是每类的训练、验证、测试比例；SEED 给随机数生成器提供固定起点。
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42

# IMAGE_SIZE 是网络输入的高和宽。MEAN、STD 按 R/G/B 分开；单个像素标准化为 (像素值/255 − 对应通道均值) / 对应通道标准差。
IMAGE_SIZE = (224, 224)  # 高、宽
MEAN = (0.485, 0.456, 0.406)  # ImageNet RGB 均值，输入像素已缩放到 [0, 1]
STD = (0.229, 0.224, 0.225)

# 后续模型对比的起始超参数，尚未根据验证集调优。
# BATCH_SIZE 是每批图片数；NUM_WORKERS 是数据读取子进程数；EPOCHS 是遍历训练集的次数。
BATCH_SIZE = 32
NUM_WORKERS = 0  # Windows 默认在主进程读取，便于调试和复现
EPOCHS = 50
# LEARNING_RATE 是基础步长，WEIGHT_DECAY 控制权重衰减强度。24 组实验实际使用的值见 run_24_experiments.py 的 settings。
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
