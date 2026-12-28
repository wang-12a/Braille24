"""Experiment identifiers and validation-based selection."""
from pathlib import Path
import json

SERIES = {"E": "alexnet", "S": "resnet50"}
EXPERIMENT_IDS = tuple(f"{family}{i:02d}" for family in SERIES for i in range(1, 13))
PROTOCOL = "team48-v1"
TREATMENTS = ("基准", "学习率 0.5×", "学习率 2×", "Adam", "Momentum · 学习率 10×",
              "批大小 16", "批大小 64", "弱正则", "强正则", "LeakyReLU", "标签平滑", "组合调参")


def records(directory):
    output = {}
    for code in EXPERIMENT_IDS:
        path = Path(directory) / f"history_{code}.json"
        if path.is_file():
            row = json.loads(path.read_text(encoding="utf-8"))
            if row.get("protocol") == PROTOCOL:
                output[code] = row
    return output


def representatives(results):
    return {family: min(ids, key=lambda code: (-results[code]["best_val_acc"],
                                                results[code]["best_val_loss"], code))
            for family in SERIES if (ids := [code for code in results if code.startswith(family)])}
