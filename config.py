"""英文盲文 26 分类实验的公共配置。所有路径都相对于本文件所在的工程目录。"""

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
SOURCE_DIR = ROOT_DIR / "source_braille" / "extracted" / "Dataset" / "images"
DATA_DIR = ROOT_DIR / "data"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
TEST_DIR = DATA_DIR / "test"
DEMO_DIR = ROOT_DIR / "demo_samples"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
STATS_PATH = RESULTS_DIR / "dataset_stats.json"
FIGURE_PATH = RESULTS_DIR / "fig1_dataset_distribution.png"

# 下标就是交叉熵使用的整数标签，三个子集和后续三种网络共用这一顺序。
CLASS_NAMES = tuple("abcdefghijklmnopqrstuvwxyz")
CLASS_NAMES_CN = {letter: f"字母 {letter.upper()}" for letter in CLASS_NAMES}
NUM_CLASSES = 26
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42

IMAGE_SIZE = (224, 224)  # 高、宽
MEAN = (0.485, 0.456, 0.406)  # ImageNet RGB 均值，输入像素已缩放到 [0, 1]
STD = (0.229, 0.224, 0.225)

# 后续模型对比的起始超参数，尚未根据验证集调优。
BATCH_SIZE = 32
NUM_WORKERS = 0  # Windows 默认在主进程读取，便于调试和复现
EPOCHS = 50
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
