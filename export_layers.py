"""Trace the two architectures using real Paddle forward passes."""
# 答辩定位：用实际前向运行提取结构图和逐层参数表的数据，输出 results/layers.json。
import gc
import math

import paddle
from paddle import nn

import config as cfg
from experiment_ids import SERIES, representatives
from run_24_experiments import build, json_write, settings
from experiment_ids import records


# value 是待显示的尺寸、步长、填充等字段；元组或列表的每项转成文本，用 x 连接；标量直接转文本。
def fmt(value):
    if isinstance(value, (tuple, list)):
        return "x".join(map(str, value))
    return str(value)


# code 是实验编号。用同配置构建模型 model；下划线忽略无需使用的图像变换。layers 保存执行中收集的层记录。
def trace(code):
    model, _ = build(code, settings(code))
    model.eval()
    layers = []

    # hook 在每次目标层前向之后执行：layer 为层对象，inputs 为输入元组，output 为输出张量。
    def hook(layer, inputs, output):
        # name 是层类型名；conv 标记是否卷积。size 优先取卷积核属性，不同层实现的属性名不同，找不到用短横线。
        name = type(layer).__name__
        conv = isinstance(layer, nn.Conv2D)
        size = getattr(layer, "_kernel_size", getattr(layer, "ksize", getattr(layer, "kernel_size", "-")))
        # 自适应平均池化这里记输出高×宽，而不是固定卷积核；线性层记最后一维输出宽度。
        if isinstance(layer, nn.AdaptiveAvgPool2D):
            size = "x".join(map(str, output.shape[-2:]))
        if isinstance(layer, nn.Linear):
            size = output.shape[-1]
        # 去掉第一维批大小后记录输入和输出尺寸；依次附上核尺寸、步长、填充。卷积额外写输出通道数，非卷积用 None。
        layers.append([name, fmt(inputs[0].shape[1:]), fmt(output.shape[1:]), fmt(size),
                       fmt(getattr(layer, "_stride", getattr(layer, "stride", "-"))),
                       fmt(getattr(layer, "_padding", getattr(layer, "padding", "-"))),
                       int(output.shape[1]) if conv else None])

    # 遍历子层，为卷积、线性和几种池化安装后置钩子；因此输出只包括实际跑过的这些类型，不包含激活等所有模块。
    for layer in model.sublayers():
        if isinstance(layer, (nn.Conv2D, nn.Linear, nn.MaxPool2D, nn.AvgPool2D, nn.AdaptiveAvgPool2D)):
            layer.register_forward_post_hook(hook)
    side = 28 if code[0] in "AR" else 224
    # 关闭梯度，用 1 张三通道全零图跑一次，断言返回 1×26；全零图只是量形状，不用于测试准确率。
    with paddle.no_grad():
        assert list(model(paddle.zeros([1, 3, side, side])).shape) == [1, 26]
    # p 为各参数张量；未停梯度才计入，每个张量的参数数是其形状各维乘积。
    count = sum(math.prod(p.shape) for p in model.parameters() if not p.stop_gradient)
    print(f"{code}: {count:,} params, {len(layers)} traced layers")
    # 返回实验编号、输入尺寸、参数总数以及逐层数组，供演示结构表使用。
    return {"experiment": code, "input_size": side, "trainable_parameters": count, "layers": layers}


# 固定在 CPU 导出；best 是各系列的验证赢家，table 是最终的系列→结构记录。
def export():
    paddle.set_device("cpu")
    best = representatives(records(cfg.RESULTS_DIR))
    table = {}
    # 优先追踪赢家；若尚无代表则用该系列 01。每次追踪后回收该模型相关对象。
    for family in SERIES:
        table[family] = trace(best.get(family, family + "01"))
        gc.collect()
    # 核对两个标准模型的可训练参数量，防止导出时误加载其他结构。
    assert table["S"]["trainable_parameters"] == 23561306
    assert table["E"]["trainable_parameters"] == 57110362
    json_write(cfg.RESULTS_DIR / "layers.json", table)


# 直接运行脚本时才执行导出。
if __name__ == "__main__":
    export()
