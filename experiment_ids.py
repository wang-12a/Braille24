"""Experiment identifiers and validation-based selection."""
from pathlib import Path
import json

# SERIES 把编号首字母翻成模型名：E 是 AlexNet，S 是 ResNet50。
SERIES = {"E": "alexnet", "S": "resnet50"}
# EXPERIMENT_IDS 列出 E01～E12 和 S01～S12。family 是首字母，i 是补足两位的组号。
EXPERIMENT_IDS = tuple(f"{family}{i:02d}" for family in SERIES for i in range(1, 13))
# PROTOCOL 是写在结果里的协议标记。名字沿用 team48-v1；当前是否纳入，仍由上面的 24 个编号决定。
PROTOCOL = "team48-v1"
# TREATMENTS 按组号列出实验设置名称；组号 1 取下标 0。
TREATMENTS = ("基准", "学习率 0.5×", "学习率 2×", "Adam", "Momentum · 学习率 10×",
              "批大小 16", "批大小 64", "弱正则", "强正则", "LeakyReLU", "标签平滑", "组合调参")


# 从 directory 读取当前协议的训练历史。返回字典：实验编号 → 训练记录；没找到文件或协议不符就跳过。
def records(directory):
    output = {}
    for code in EXPERIMENT_IDS:
        # code 是要查的实验编号，path 是对应的 JSON 路径，row 是读出来的一条实验记录，output 收集通过检查的记录。
        path = Path(directory) / f"history_{code}.json"
        if path.is_file():
            row = json.loads(path.read_text(encoding="utf-8"))
            if row.get("protocol") == PROTOCOL:
                output[code] = row
    return output


# 从 results 里给每种模型挑一组代表实验。返回首字母 → 实验编号。没有记录的模型不会出现在结果里。
def representatives(results):
    # ids 是当前模型的候选编号。min 先比负的验证准确率（准确率高的排前面），再比验证损失，最后按编号排。
    return {family: min(ids, key=lambda code: (-results[code]["best_val_acc"],
                                                results[code]["best_val_loss"], code))
            for family in SERIES if (ids := [code for code in results if code.startswith(family)])}
