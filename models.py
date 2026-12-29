"""三种盲文分类网络及训练组件。所有网络给出未归一化的 [B, 26] 分数。"""

# 【标准模型及公共训练组件】vision 提供 Paddle 预建 AlexNet/ResNet50，AlexNet 类用于扩展前向接口；公共常量给默认输出类数和衰减。
import paddle
from paddle import nn
from paddle.vision import models as vision

from paddle.vision.models.alexnet import AlexNet
from config import NUM_CLASSES, WEIGHT_DECAY


# 工厂支持的模型名；本次正式双系列实验只用 alexnet 和 resnet50。
MODEL_NAMES = ("alexnet", "resnet50", "resnet50_modified")
ACTIVATIONS = {"relu": nn.ReLU, "leaky_relu": nn.LeakyReLU, "gelu": nn.GELU}
OPTIMIZERS = ("Adam", "AdamW", "Momentum")
SCHEDULERS = ("cosine", "step", "none")


# TunableAlexNet 复用飞桨已有层，只在这里接上可配置激活。inputs 是 [批量,3,高,宽]。
class TunableAlexNet(AlexNet):
    def forward(self, inputs):
        # x 在前向中逐级更新。入口两个卷积块、后续卷积和最后的池化都复用基类构件。
        x = self._conv2(self._conv1(inputs))
        x = self.activation(self._conv3(x))
        x = self.activation(self._conv4(x))
        # start_axis=1 保留第 0 维批量；标准 224 输入展平长度为 256×6×6。
        x = paddle.flatten(self._conv5(x), start_axis=1)
        # 依次 Dropout→全连接→激活两次；最后 fc8 直接输出类别分数，不加激活或 Softmax。
        x = self.activation(self._fc6(self._drop1(x)))
        x = self.activation(self._fc7(self._drop2(x)))
        return self._fc8(x)


# model_name 选骨架，num_classes 选输出，pretrained 决定是否载入预训练；activation/dropout 控制相应层，hidden_dim 只在 modified 分支使用。
def build_model(model_name, num_classes=NUM_CLASSES, pretrained=True, activation="relu",
                dropout=None, hidden_dim=256):
    """先以 ImageNet 原始结构载入权重，再替换分类层，避免 1000 类参数形状冲突。"""
    # name 统一小写；遇未知模型或非正类别数直接拒绝。
    name = model_name.lower()
    if name not in MODEL_NAMES or num_classes < 1:
        raise ValueError(f"模型名或类别数无效：{model_name}, {num_classes}")

    # 卷积核在局部区域共享权重，浅层可检测点的边缘，深层组合成点位模式。
    # 最大池化保留局部最强响应并缩小特征图，平均池化则汇总区域内的整体响应。
    # 分类末层的 26 个神经元依次对应 a 到 z，每个给出一个分数，预测取最大值。
    if name == "alexnet":
        # model 是现成网络实例，先按 ImageNet 原结构载入再替换最终层；这样不把千类分类头的形状硬塞给 26 类头。
        model = vision.alexnet(pretrained=pretrained)
        # 11×11 大卷积核先降采样，后续卷积细化特征，保留原来的两层 4096 维全连接。
        model._fc8 = nn.Linear(4096, num_classes)
        # 把该实例的 Python 类切换为前面的可调子类；替换可调卷积块内激活，block 是每个含 relu 的已有模块。
        model.__class__ = TunableAlexNet
        model.activation = ACTIVATIONS[activation]()
        for block in (model._conv1, model._conv2, model._conv5):
            block.relu = ACTIVATIONS[activation]()
        # 传入 dropout 才覆写两处 p，否则沿用模型默认。
        if dropout is not None:
            model._drop1.p = model._drop2.p = dropout
    else:
        # 残差块将变换结果与捷径分支相加，帮助梯度传播。全局平均池化输出 2048 维。
        # 非 AlexNet 使用 ResNet50 骨架。标准分支仅换 fc；如果要求其他激活，就遍历骨架的子层替换已有 ReLU。
        model = vision.resnet50(pretrained=pretrained)
        if name == "resnet50":
            # 原版仅替换全连接输出层，作为改进版的对照。
            model.fc = nn.Linear(2048, num_classes)
            if activation != "relu":
                for layer in (model, *model.sublayers()):
                    if isinstance(getattr(layer, "relu", None), nn.ReLU):
                        layer.relu = ACTIVATIONS[activation]()
        else:
            # modified 属于工厂里的可选替代分类头，不在本项目的 E/S 24 组对照中。
            dropout = 0.4 if dropout is None else dropout
            if activation not in ACTIVATIONS or not 0 <= dropout < 1 or hidden_dim < 1:
                raise ValueError("请检查激活函数、Dropout 比例 [0, 1) 和隐藏层宽度")
            # 隐藏层重新组合骨干特征，BatchNorm1D 按通道归一化以稳定训练。
            # ReLU 截断负值，LeakyReLU 为负值保留小斜率，GELU 用平滑函数调节响应。
            # Dropout 仅在训练时随机丢弃特征，第二次比例减半以保留更多分类信息。
            # 分类头把 2048 维压到 hidden_dim，做一维批归一化和激活，再以一半比例 Dropout，最后输出 num_classes。
            model.fc = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(2048, hidden_dim),
                nn.BatchNorm1D(hidden_dim),
                ACTIVATIONS[activation](),
                nn.Dropout(dropout / 2),
                nn.Linear(hidden_dim, num_classes),
            )
    # 把类别数记在实例，供后续调用者读取。
    model.num_classes = num_classes
    return model


# loss_name 支持交叉熵两种写法；label_smoothing 是平滑系数，0 表示不开。
def build_loss(loss_name="ce", label_smoothing=0.0):
    if loss_name.lower() not in ("ce", "cross_entropy"):
        raise ValueError(f"未知损失函数：{loss_name}")
    if not 0 <= label_smoothing < 1:
        raise ValueError("label_smoothing 需在 [0, 1) 内")
    # 交叉熵在内部对 logits 计算 log-softmax。直接传入整数标签，无需先做 softmax。
    # 平滑系数为 ε 时，把目标分布中 ε 的权重分给均匀分布，缓解过度自信。
    return nn.CrossEntropyLoss(label_smoothing=label_smoothing)


# model 提供待更新参数；optimizer_name 是算法名称；lr 可能是数字或调度对象，weight_decay 是正则强度。
def build_optimizer(model, optimizer_name="AdamW", lr=1e-4, weight_decay=WEIGHT_DECAY):
    """AdamW 将权重衰减和梯度更新解耦，Momentum 借助历史梯度的累积方向更新。"""
    # kwargs 汇集三个优化器共用实参，**kwargs 按名称展开；Momentum 常数 0.9 控制历史方向保留。
    kwargs = dict(learning_rate=lr, parameters=model.parameters(), weight_decay=weight_decay)
    name = optimizer_name.lower()
    if name == "adam":
        return paddle.optimizer.Adam(**kwargs)
    if name == "adamw":
        return paddle.optimizer.AdamW(**kwargs)
    if name == "momentum":
        return paddle.optimizer.Momentum(momentum=0.9, **kwargs)
    raise ValueError(f"未知优化器：{optimizer_name}")


# scheduler_name 选学习率方案；optimizer 是已建好的优化器，epochs 提供衰减周期长度。lr 读当前初始值。
def build_scheduler(scheduler_name, optimizer, epochs):
    """绑定到已有优化器，每轮训练结束调用一次 scheduler.step()。"""
    name = scheduler_name.lower()
    lr = optimizer.get_lr()
    # none 保持当前学习率。cosine 在总轮数范围内做余弦退火；step 每 max(1,epochs//3) 轮乘 0.1。
    if name == "none":
        return None
    if name == "cosine":
        scheduler = paddle.optimizer.lr.CosineAnnealingDecay(lr, T_max=epochs)
    elif name == "step":
        scheduler = paddle.optimizer.lr.StepDecay(lr, step_size=max(1, epochs // 3), gamma=0.1)
    else:
        raise ValueError(f"未知学习率调度器：{scheduler_name}")
    # 绑定 scheduler 后优化器取调度后的学习率，调用者拿返回值在每轮末推进。
    optimizer.set_lr_scheduler(scheduler)
    return scheduler
