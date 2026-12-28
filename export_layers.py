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
    if isinstance(value, (tuple, list)):
        return "x".join(map(str, value))
    return str(value)


def trace(code):
    model, _ = build(code, settings(code))
    model.eval()
    layers = []

    def hook(layer, inputs, output):
        name = type(layer).__name__
        conv = isinstance(layer, nn.Conv2D)
        size = getattr(layer, "_kernel_size", getattr(layer, "ksize", getattr(layer, "kernel_size", "-")))
        if isinstance(layer, nn.AdaptiveAvgPool2D):
            size = "x".join(map(str, output.shape[-2:]))
        if isinstance(layer, nn.Linear):
            size = output.shape[-1]
        layers.append([name, fmt(inputs[0].shape[1:]), fmt(output.shape[1:]), fmt(size),
                       fmt(getattr(layer, "_stride", getattr(layer, "stride", "-"))),
                       fmt(getattr(layer, "_padding", getattr(layer, "padding", "-"))),
                       int(output.shape[1]) if conv else None])

    for layer in model.sublayers():
        if isinstance(layer, (nn.Conv2D, nn.Linear, nn.MaxPool2D, nn.AvgPool2D, nn.AdaptiveAvgPool2D)):
            layer.register_forward_post_hook(hook)
    side = 28 if code[0] in "AR" else 224
    with paddle.no_grad():
        assert list(model(paddle.zeros([1, 3, side, side])).shape) == [1, 26]
    count = sum(math.prod(p.shape) for p in model.parameters() if not p.stop_gradient)
    print(f"{code}: {count:,} params, {len(layers)} traced layers")
    return {"experiment": code, "input_size": side, "trainable_parameters": count, "layers": layers}


def export():
    paddle.set_device("cpu")
    best = representatives(records(cfg.RESULTS_DIR))
    table = {}
    for family in SERIES:
        table[family] = trace(best.get(family, family + "01"))
        gc.collect()
    assert table["S"]["trainable_parameters"] == 23561306
    assert table["E"]["trainable_parameters"] == 57110362
    json_write(cfg.RESULTS_DIR / "layers.json", table)


if __name__ == "__main__":
    export()
