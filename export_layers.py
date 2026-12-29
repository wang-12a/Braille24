"""Trace the two architectures using real Paddle forward passes."""
import gc
import math

import paddle
from paddle import nn

import config as cfg
from experiment_ids import SERIES, representatives
from run_24_experiments import build, json_write, settings
from experiment_ids import records


def fmt(value):
    # value 是尺寸、层设置或占位符；函数只负责把它变成表格可显示的文字。
    if isinstance(value, (tuple, list)):
        # tuple/list 的所有项用 x 连接，例如 (3, 224, 224) 变成 3x224x224。
        return "x".join(map(str, value))
    return str(value)


def trace(code):
    # code 是实验编号。用它的配置搭一份网络，跑一次前向并返回层清单和参数数目。
    # model 是刚建的网络；_ 是这里不需要的图像预处理函数。
    model, _ = build(code, settings(code))
    # 进入评估模式，关掉 Dropout；导出结构不需要训练或加载训练权重。
    model.eval()
    # layers 每行记录一个实际执行的层，顺序等于它们执行的顺序。
    layers = []

    def hook(layer, inputs, output):
        # hook 在一层完成前向后执行：layer 是层对象，inputs 是输入参数元组，output 是输出张量。
        # name 是层类型名；conv 表示是否为卷积，只有卷积填写输出通道数一栏。
        name = type(layer).__name__
        conv = isinstance(layer, nn.Conv2D)
        # size 优先读层的卷积核或池化窗口大小；都读不到便显示 -。
        size = getattr(layer, "_kernel_size", getattr(layer, "ksize", getattr(layer, "kernel_size", "-")))
        if isinstance(layer, nn.AdaptiveAvgPool2D):
            # 自适应池化以目标尺寸定义。表里写输出的高和宽，不把它误读成固定卷积核。
            size = "x".join(map(str, output.shape[-2:]))
        if isinstance(layer, nn.Linear):
            # 全连接没有高宽，这里记录输出向量含几个数。
            size = output.shape[-1]
        # 跳过第 0 维的批大小。其余几列依次记录层名、输入、输出、核或输出尺寸、步长、填充、卷积输出通道。
        layers.append([name, fmt(inputs[0].shape[1:]), fmt(output.shape[1:]), fmt(size),
                       fmt(getattr(layer, "_stride", getattr(layer, "stride", "-"))),
                       fmt(getattr(layer, "_padding", getattr(layer, "padding", "-"))),
                       int(output.shape[1]) if conv else None])

    # layer 是模型的一层子模块。只跟踪下面列出的卷积、全连接与池化层，不把激活计作一层。
    for layer in model.sublayers():
        if isinstance(layer, (nn.Conv2D, nn.Linear, nn.MaxPool2D, nn.AvgPool2D, nn.AdaptiveAvgPool2D)):
            layer.register_forward_post_hook(hook)
    # side 是输入正方形边长：兼容 A/R 的旧分支取 28，本次 E/S 都取 224。
    side = 28 if code[0] in "AR" else 224
    with paddle.no_grad():
        # 用一张全零 RGB 图触发所有钩子，检查输出确实是 1 张图 × 26 个分数。
        assert list(model(paddle.zeros([1, 3, side, side])).shape) == [1, 26]
    # p 是一个参数张量，元素数等于各维长度相乘。count 把所有可求梯度的参数元素数加起来。
    count = sum(math.prod(p.shape) for p in model.parameters() if not p.stop_gradient)
    print(f"{code}: {count:,} params, {len(layers)} traced layers")
    # 返回编号、输入边长、可训练参数数和有序层表，方便写进 layers.json。
    return {"experiment": code, "input_size": side, "trainable_parameters": count, "layers": layers}


def export():
    # 用 CPU 生成 F2 结构页用的 layers.json；不接收参数，也不返回结果。
    paddle.set_device("cpu")
    # best 把系列字母映射到其代表编号；table 存每个系列导出的结构数据。
    best = representatives(records(cfg.RESULTS_DIR))
    table = {}
    for family in SERIES:
        # family 是系列字母。有代表编号就跟踪代表，没有就用该系列 01 作结构样本。
        table[family] = trace(best.get(family, family + "01"))
        # 每追踪完一个系列，回收上一份网络创建的临时对象。
        gc.collect()
    # 这两行以本项目 26 类分类头的参数计数做自检，发现层被意外改动会报错。
    assert table["S"]["trainable_parameters"] == 23561306
    assert table["E"]["trainable_parameters"] == 57110362
    # 将整个结构表写进 results/layers.json，供 GUI 的层表页面读取。
    json_write(cfg.RESULTS_DIR / "layers.json", table)


if __name__ == "__main__":
    export()
