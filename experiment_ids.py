"""Experiment identifiers and validation-based selection."""
# 答辩定位：这里定义编号与选代表的规则，不依赖测试准确率。
from pathlib import Path
import json

# E 是 AlexNet，S 是 ResNet50，各生成 01–12 共 24 个编号；PROTOCOL 是历史文件保留的版本字符串，不是组数。
SERIES = {"E": "alexnet", "S": "resnet50"}
EXPERIMENT_IDS = tuple(f"{family}{i:02d}" for family in SERIES for i in range(1, 13))
# PROTOCOL 是记录版本标签；TREATMENTS 按编号描述对应的超参数实验，最后一项是组合设置。
PROTOCOL = "team48-v1"
TREATMENTS = ("基准", "学习率 0.5×", "学习率 2×", "Adam", "Momentum · 学习率 10×",
              "批大小 16", "批大小 64", "弱正则", "强正则", "LeakyReLU", "标签平滑", "组合调参")


# directory 指训练结果目录；output 逐一收集当前版本的历史记录。
def records(directory):
    output = {}
    # code 为试验编号，path 是其历史 JSON；文件存在时解析成 row，仅保留协议一致的记录。
    for code in EXPERIMENT_IDS:
        path = Path(directory) / f"history_{code}.json"
        if path.is_file():
            row = json.loads(path.read_text(encoding="utf-8"))
            if row.get("protocol") == PROTOCOL:
                output[code] = row
    return output


# results 为编号到实验记录的映射；每个有结果的系列返回一个代表实验编号。
def representatives(results):
    # ids 只收集该系列的编号。min 依次比较负验证准确率（越小越准）、验证损失（越小越好）、编号（完全并列时稳定选取）。
    return {family: min(ids, key=lambda code: (-results[code]["best_val_acc"],
                                                results[code]["best_val_loss"], code))
            for family in SERIES if (ids := [code for code in results if code.startswith(family)])}
