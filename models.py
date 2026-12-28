"""三种盲文分类网络及训练组件。所有网络给出未归一化的 [B, 26] 分数。"""

import paddle
from paddle import nn
from paddle.vision import models as vision

from paddle.vision.models.alexnet import AlexNet
from config import NUM_CLASSES, WEIGHT_DECAY


MODEL_NAMES = ("alexnet", "resnet50", "resnet50_modified")
ACTIVATIONS = {"relu": nn.ReLU, "leaky_relu": nn.LeakyReLU, "gelu": nn.GELU}
OPTIMIZERS = ("Adam", "AdamW", "Momentum")
SCHEDULERS = ("cosine", "step", "none")


class TunableAlexNet(AlexNet):
    def forward(self, inputs):
        x = self._conv2(self._conv1(inputs))
        x = self.activation(self._conv3(x))
        x = self.activation(self._conv4(x))
        x = paddle.flatten(self._conv5(x), start_axis=1)
        x = self.activation(self._fc6(self._drop1(x)))
        x = self.activation(self._fc7(self._drop2(x)))
        return self._fc8(x)


def build_model(model_name, num_classes=NUM_CLASSES, pretrained=True, activation="relu",
                dropout=None, hidden_dim=256):
    """先以 ImageNet 原始结构载入权重，再替换分类层，避免 1000 类参数形状冲突。"""
    name = model_name.lower()
    if name not in MODEL_NAMES or num_classes < 1:
        raise ValueError(f"模型名或类别数无效：{model_name}, {num_classes}")

    # 卷积核在局部区域共享权重，浅层可检测点的边缘，深层组合成点位模式。
    # 最大池化保留局部最强响应并缩小特征图，平均池化则汇总区域内的整体响应。
    # 分类末层的 26 个神经元依次对应 a 到 z，每个给出一个分数，预测取最大值。
    if name == "alexnet":
        model = vision.alexnet(pretrained=pretrained)
        # 11×11 大卷积核先降采样，后续卷积细化特征，保留原来的两层 4096 维全连接。
        model._fc8 = nn.Linear(4096, num_classes)
        model.__class__ = TunableAlexNet
        model.activation = ACTIVATIONS[activation]()
        for block in (model._conv1, model._conv2, model._conv5):
            block.relu = ACTIVATIONS[activation]()
        if dropout is not None:
            model._drop1.p = model._drop2.p = dropout
    else:
        # 残差块将变换结果与捷径分支相加，帮助梯度传播。全局平均池化输出 2048 维。
        model = vision.resnet50(pretrained=pretrained)
        if name == "resnet50":
            # 原版仅替换全连接输出层，作为改进版的对照。
            model.fc = nn.Linear(2048, num_classes)
            if activation != "relu":
                for layer in (model, *model.sublayers()):
                    if isinstance(getattr(layer, "relu", None), nn.ReLU):
                        layer.relu = ACTIVATIONS[activation]()
        else:
            dropout = 0.4 if dropout is None else dropout
            if activation not in ACTIVATIONS or not 0 <= dropout < 1 or hidden_dim < 1:
                raise ValueError("请检查激活函数、Dropout 比例 [0, 1) 和隐藏层宽度")
            # 隐藏层重新组合骨干特征，BatchNorm1D 按通道归一化以稳定训练。
            # ReLU 截断负值，LeakyReLU 为负值保留小斜率，GELU 用平滑函数调节响应。
            # Dropout 仅在训练时随机丢弃特征，第二次比例减半以保留更多分类信息。
            model.fc = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(2048, hidden_dim),
                nn.BatchNorm1D(hidden_dim),
                ACTIVATIONS[activation](),
                nn.Dropout(dropout / 2),
                nn.Linear(hidden_dim, num_classes),
            )
    model.num_classes = num_classes
    return model


def build_loss(loss_name="ce", label_smoothing=0.0):
    if loss_name.lower() not in ("ce", "cross_entropy"):
        raise ValueError(f"未知损失函数：{loss_name}")
    if not 0 <= label_smoothing < 1:
        raise ValueError("label_smoothing 需在 [0, 1) 内")
    # 交叉熵在内部对 logits 计算 log-softmax。直接传入整数标签，无需先做 softmax。
    # 平滑系数为 ε 时，把目标分布中 ε 的权重分给均匀分布，缓解过度自信。
    return nn.CrossEntropyLoss(label_smoothing=label_smoothing)


def build_optimizer(model, optimizer_name="AdamW", lr=1e-4, weight_decay=WEIGHT_DECAY):
    """AdamW 将权重衰减和梯度更新解耦，Momentum 借助历史梯度的累积方向更新。"""
    kwargs = dict(learning_rate=lr, parameters=model.parameters(), weight_decay=weight_decay)
    name = optimizer_name.lower()
    if name == "adam":
        return paddle.optimizer.Adam(**kwargs)
    if name == "adamw":
        return paddle.optimizer.AdamW(**kwargs)
    if name == "momentum":
        return paddle.optimizer.Momentum(momentum=0.9, **kwargs)
    raise ValueError(f"未知优化器：{optimizer_name}")


def build_scheduler(scheduler_name, optimizer, epochs):
    """绑定到已有优化器，每轮训练结束调用一次 scheduler.step()。"""
    name = scheduler_name.lower()
    lr = optimizer.get_lr()
    if name == "none":
        return None
    if name == "cosine":
        scheduler = paddle.optimizer.lr.CosineAnnealingDecay(lr, T_max=epochs)
    elif name == "step":
        scheduler = paddle.optimizer.lr.StepDecay(lr, step_size=max(1, epochs // 3), gamma=0.1)
    else:
        raise ValueError(f"未知学习率调度器：{scheduler_name}")
    optimizer.set_lr_scheduler(scheduler)
    return scheduler
