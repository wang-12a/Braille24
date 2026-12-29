"""三种盲文分类网络及训练组件。所有网络给出未归一化的 [B, 26] 分数。"""

import paddle
from paddle import nn
from paddle.vision import models as vision

from paddle.vision.models.alexnet import AlexNet
from config import NUM_CLASSES, WEIGHT_DECAY


# build_model 接受的模型名。24 组正式实验只用 alexnet 和 resnet50。
MODEL_NAMES = ("alexnet", "resnet50", "resnet50_modified")
# 激活函数名 → Paddle 的层类型；取出类型后加 () 才会创建一层。
ACTIVATIONS = {"relu": nn.ReLU, "leaky_relu": nn.LeakyReLU, "gelu": nn.GELU}
# 配置可选的优化器名：用哪种规则根据梯度更新参数。
OPTIMIZERS = ("Adam", "AdamW", "Momentum")
# 配置可选的调度器名：学习率按余弦、按固定步长下降，或不变。
SCHEDULERS = ("cosine", "step", "none")


class TunableAlexNet(AlexNet):
    def forward(self, inputs):
        # inputs 是一批预处理后的图片，形状 [B, 3, 224, 224]，B 是本批图数，3 是 RGB。
        # x 是中间结果。先跑第 1 层再跑第 2 层；这两个块内部已经有卷积、激活和最大池化。
        # 卷积输出 = 对窗口内各通道的「输入值 × 卷积权重」求和，再加对应输出通道的偏置。
        # 池化输出 = 窗口内最大值；窗口滑动后得到更小的特征图。
        x = self._conv2(self._conv1(inputs))
        # 第 3 层卷积后做激活。若 activation 为 ReLU，就逐元素取 max(0, x)。
        x = self.activation(self._conv3(x))
        # 第 4 层也是先卷积、再激活。这里的 x 已经是特征图，不是原图像素。
        x = self.activation(self._conv4(x))
        # 第 5 层块输出 [B, 256, 6, 6]；start_axis=1 从通道轴开始合并，每张图变成 256×6×6=9216 个数。
        x = paddle.flatten(self._conv5(x), start_axis=1)
        # _drop1 先处理第 1 个全连接层的输入：训练时每个特征以概率 p 置零，保留值除以 (1−p)。
        # 验证、测试、现场预测调用 eval() 后，Dropout 原样放行。E01 的 p=0.15。
        # _fc6 把 9216 个输入变成 4096 个输出；每个输出 yⱼ=Σᵢ xᵢwᵢⱼ+bⱼ，接着做激活。
        x = self.activation(self._fc6(self._drop1(x)))
        # _drop2 用另一张随机掩码处理前一层输出；_fc7 仍输出 4096 个数，再做激活。
        x = self.activation(self._fc7(self._drop2(x)))
        # _fc8 将每张图的 4096 个特征变成 26 个分数。这里返回 [B, 26] logits，不计算概率。
        return self._fc8(x)


def build_model(model_name, num_classes=NUM_CLASSES, pretrained=True, activation="relu",
                dropout=None, hidden_dim=256):
    """先以 ImageNet 原始结构载入权重，再替换分类层，避免 1000 类参数形状冲突。"""
    # model_name 选骨干；num_classes 是输出数（本项目默认 26）；pretrained 决定是否载入 ImageNet 权重。
    # activation 选激活函数；dropout 是训练时的置零概率；hidden_dim 仅在改进版 ResNet 的分类头使用。
    # name 是统一小写后的名字，用来分支判断。函数返回可直接前向计算的 Paddle 模型。
    name = model_name.lower()
    if name not in MODEL_NAMES or num_classes < 1:
        raise ValueError(f"模型名或类别数无效：{model_name}, {num_classes}")

    # 卷积核在局部区域共享权重，浅层可检测点的边缘，深层组合成点位模式。
    # 最大池化保留局部最强响应并缩小特征图，平均池化则汇总区域内的整体响应。
    # 分类末层的 26 个神经元依次对应 a 到 z，每个给出一个分数，预测取最大值。
    # AlexNet：加载原始骨干和前两层全连接，再把最后一层从 1000 类换成盲文类别数。
    if name == "alexnet":
        model = vision.alexnet(pretrained=pretrained)
        # 11×11 大卷积核先降采样，后续卷积细化特征，保留原来的两层 4096 维全连接。
        model._fc8 = nn.Linear(4096, num_classes)
        # 用 TunableAlexNet.forward 处理这套已建好的层，不重建刚加载的权重。
        model.__class__ = TunableAlexNet
        # 这个实例给 _conv3、_conv4 与 _fc6、_fc7 后的激活调用。
        model.activation = ACTIVATIONS[activation]()
        # block 是内部自带激活的 1、2、5 号卷积块，分别替换其中的 relu。
        for block in (model._conv1, model._conv2, model._conv5):
            block.relu = ACTIVATIONS[activation]()
        # 没传 dropout 就保留 Paddle 默认值；传入数值时，两处 Dropout 用相同概率。
        if dropout is not None:
            model._drop1.p = model._drop2.p = dropout
    else:
        # 残差块将变换结果与捷径分支相加，帮助梯度传播。全局平均池化输出 2048 维。
        # model 是 ResNet50。残差块先算主支路 F(x)，再与捷径 S(x) 逐元素相加，最后激活。
        # S(x) 在形状相同的时候等于 x；通道或分辨率不同时用投影匹配形状。全局均值将每通道压成一个数。
        model = vision.resnet50(pretrained=pretrained)
        if name == "resnet50":
            # 原版仅替换全连接输出层，作为改进版的对照。
            # 2048 是全局池化后的特征数；新的 fc 每张图输出 num_classes 个分数。
            model.fc = nn.Linear(2048, num_classes)
            if activation != "relu":
                # layer 逐个指向模型或内部的层，只换已有 relu 且确实是 ReLU 的层。
                for layer in (model, *model.sublayers()):
                    if isinstance(getattr(layer, "relu", None), nn.ReLU):
                        layer.relu = ACTIVATIONS[activation]()
        # 下面是保留在工厂里的改进版头，不属于 E/S 的正式 24 组实验。
        else:
            # 改进版没传 dropout 时用 0.4。隐藏层宽度至少为 1，置零概率必须在 [0,1)。
            dropout = 0.4 if dropout is None else dropout
            if activation not in ACTIVATIONS or not 0 <= dropout < 1 or hidden_dim < 1:
                raise ValueError("请检查激活函数、Dropout 比例 [0, 1) 和隐藏层宽度")
            # 隐藏层重新组合骨干特征，BatchNorm1D 按通道归一化以稳定训练。
            # ReLU 截断负值，LeakyReLU 为负值保留小斜率，GELU 用平滑函数调节响应。
            # Dropout 仅在训练时随机丢弃特征，第二次比例减半以保留更多分类信息。
            model.fc = nn.Sequential(
                nn.Dropout(dropout),
                # 把池化后的 2048 个数投影到 hidden_dim 个数。
                nn.Linear(2048, hidden_dim),
                # 对每个隐藏特征单独做 BN：y=γ·(x−μ)/sqrt(σ²+ε)+β；μ、σ² 训练时来自当前批，预测用运行统计。
                nn.BatchNorm1D(hidden_dim),
                # 激活默认 ReLU；LeakyReLU 给负半轴留斜率，GELU 用 x·Φ(x) 平滑缩放。
                ACTIVATIONS[activation](),
                # 第二次置零概率等于第一次的一半；两处都只在训练时生效。
                nn.Dropout(dropout / 2),
                # 将 hidden_dim 个隐藏特征映射为 num_classes 个 logits。
                nn.Linear(hidden_dim, num_classes),
            )
    # 保存类别数属性，返回配置完成的模型。
    model.num_classes = num_classes
    return model


def build_loss(loss_name="ce", label_smoothing=0.0):
    # 按 loss_name 创建分类损失层；ce 和 cross_entropy 是同一个选项。
    if loss_name.lower() not in ("ce", "cross_entropy"):
        raise ValueError(f"未知损失函数：{loss_name}")
    # label_smoothing 是标签平滑系数 ε，不是 Dropout 概率。
    if not 0 <= label_smoothing < 1:
        raise ValueError("label_smoothing 需在 [0, 1) 内")
    # 交叉熵在内部对 logits 计算 log-softmax。直接传入整数标签，无需先做 softmax。
    # 平滑系数为 ε 时，把目标分布中 ε 的权重分给均匀分布，缓解过度自信。
    # C 为类别数，目标 qⱼ=(1−ε)·1[j=真类]+ε/C；单图损失 L=−Σⱼ qⱼ log softmax(z)ⱼ。
    # z 是模型原始分数。返回的损失层内部做 log-softmax，调用者直接给 z 和真实类别编号。
    return nn.CrossEntropyLoss(label_smoothing=label_smoothing)


def build_optimizer(model, optimizer_name="AdamW", lr=1e-4, weight_decay=WEIGHT_DECAY):
    """AdamW 将权重衰减和梯度更新解耦，Momentum 借助历史梯度的累积方向更新。"""
    # model 提供待更新的参数；lr 是学习率数值或调度器；weight_decay 控制权重衰减强度。
    # kwargs 把这三项打包给所选优化器；name 是 optimizer_name 的小写形式。
    kwargs = dict(learning_rate=lr, parameters=model.parameters(), weight_decay=weight_decay)
    name = optimizer_name.lower()
    if name == "adam":
        # Adam 用梯度的一阶、二阶滑动平均调整步幅；二阶大时分母 sqrt(v̂)+ε 会压小步幅。
        return paddle.optimizer.Adam(**kwargs)
    if name == "adamw":
        # AdamW 把衰减和 Adam 更新分开。衰减项可写成 −lr·weight_decay·参数值。
        return paddle.optimizer.AdamW(**kwargs)
    if name == "momentum":
        # Momentum 的历史方向系数为 0.9：不计正则时 vₜ=0.9vₜ₋₁+gₜ，再做 wₜ₊₁=wₜ−lr·vₜ。
        return paddle.optimizer.Momentum(momentum=0.9, **kwargs)
    raise ValueError(f"未知优化器：{optimizer_name}")


def build_scheduler(scheduler_name, optimizer, epochs):
    """绑定到已有优化器，每轮训练结束调用一次 scheduler.step()。"""
    # scheduler_name 选规则，optimizer 是要绑定的优化器，epochs 是总轮数。
    name = scheduler_name.lower()
    # lr 读出优化器当前学习率；作为后续调度的起点。
    lr = optimizer.get_lr()
    if name == "none":
        # none 返回 None，保持原优化器的学习率不变。
        return None
    if name == "cosine":
        # 余弦下降：lr(t)=lr_min+(lr−lr_min)·(1+cos(πt/epochs))/2；t 是推进轮数，默认 lr_min=0。
        scheduler = paddle.optimizer.lr.CosineAnnealingDecay(lr, T_max=epochs)
    elif name == "step":
        # step 每 k=max(1, epochs//3) 轮乘 0.1，即 lr(t)=lr·0.1^floor(t/k)。
        scheduler = paddle.optimizer.lr.StepDecay(lr, step_size=max(1, epochs // 3), gamma=0.1)
    else:
        raise ValueError(f"未知学习率调度器：{scheduler_name}")
    # 把 scheduler 挂进 optimizer 并返回，训练循环可以每轮调用 step()。
    optimizer.set_lr_scheduler(scheduler)
    return scheduler
