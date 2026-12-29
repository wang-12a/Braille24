"""Run the paired 24-run protocol. Resume at the first incomplete run."""
import argparse
import csv
import gc
import json
import math
import random
import shutil
from time import perf_counter

import numpy as np
import paddle
from PIL import Image


import config as cfg
from braille_aug import augment
from dataset import BrailleDataset, build_transforms
from experiment_ids import EXPERIMENT_IDS, PROTOCOL, SERIES, TREATMENTS, records
from models import build_model, build_optimizer

# BASE_LR 是 E（AlexNet）和 S（ResNet50）的基准学习率，均为 0.0001。
BASE_LR = dict(E=1e-4, S=1e-4)


# 把实验编号 code 翻成训练参数。比如 S06 的 S 指 ResNet50，06 指批大小改为 16。
def settings(code):
    family, number = code[0], int(code[1:])
    # family 是编号首字母，number 是编号末尾的数字。下面先填基准设置，再按组号覆盖指定项目。
    return dict(model=SERIES[family], epochs=50,
                # lr = 基准学习率 × 倍数：第 2、3、5 组分别用 0.5、2、10 倍，其余用基准值。
                lr=BASE_LR[family] * {2: .5, 3: 2, 5: 10}.get(number, 1),
                optimizer={4: "Adam", 5: "Momentum", 12: "Adam"}.get(number, "AdamW"),
                batch_size={6: 16, 7: 64}.get(number, 32), scheduler="cosine",
                activation="leaky_relu" if number == 10 else "relu",
                # Dropout 只给 AlexNet 设置；例如 E01 的 0.15 指训练时有 15% 的概率把单个特征置零。验证、测试和预测时关闭。
                dropout=None if family == "S" else {8: .10, 9: .35, 12: .10}.get(number, .15),
                # S08、S09、S12 用不同权重衰减；AlexNet 在这几组改的是 Dropout，不是权重衰减。
                weight_decay={8: 1e-5, 9: 1e-3, 12: 1e-5}.get(number, 1e-4) if family == "S" else 1e-4,
                # 第 11 组标签平滑设为 0.05。训练目标从独热标签 y 改成 0.95y + 0.05/26。
                label_smoothing=.05 if number == 11 else 0, hidden_dim=256,
                pretrained=family in ("E","S"), seed=cfg.SEED, treatment=TREATMENTS[number-1])


class OnlineDataset(BrailleDataset):
    # 取一张训练图片：index 查到路径 path 和标签 label，source 是打开的图片；增强后再预处理，返回图像张量和 int64 标签。
    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as source:
            image = augment(source.convert("RGB"), label)
        return self.transform(image), np.int64(label)


# 按 conf 建网络和预处理。pretrained 决定是否先载入预训练权重；code 是实验编号，这个函数没有读取它。
def build(code, conf, pretrained=False):
    return build_model(conf["model"], pretrained=pretrained, activation=conf["activation"],
                       dropout=conf["dropout"], hidden_dim=conf["hidden_dim"]), build_transforms()


# 从 root 建 DataLoader；transform 是预处理，batch 是每批张数。只有训练目录用 OnlineDataset 和随机打乱。
def loader(root, transform, batch):
    training = root == cfg.TRAIN_DIR
    data = (OnlineDataset if training else BrailleDataset)(root, transform)
    return paddle.io.DataLoader(data, batch_size=batch, shuffle=training, num_workers=0)


# 把 value 写到 path 对应的 JSON。temp 是同名临时文件，写完整后再替换目标。
def json_write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


@paddle.no_grad()
# 用 model 跑完 batches。返回一份指标和一份逐图预测；with_predictions=False 时第二份为空。eval 关闭 Dropout，并让 BN 使用已保存的统计值。
def evaluate(model, batches, with_predictions=False):
    model.eval()
    # confusion 的行是真实标签，列是预测标签；total_loss 累加逐图损失，predictions 保存需要导出的预测。
    confusion = np.zeros((26, 26), dtype=np.int64)
    total_loss = 0.
    predictions = []
    # images 是一批图，labels 是真实编号。logits[i,j] 是第 i 张图对第 j 类的原始分数。
    for images, labels in batches:
        logits = model(images)
        # 交叉熵按张求和再累加：一张图的损失是 −ln(真实类别的 Softmax 值)。这里没做标签平滑。
        total_loss += float(paddle.nn.functional.cross_entropy(logits, labels, reduction="sum"))
        # 对每张图的 26 个分数做 Softmax：p[j] = exp(logit[j]) / Σ_k exp(logit[k])。
        probabilities = paddle.nn.functional.softmax(logits, axis=1)
        # pred 是每张图得分最高的类，actual 是真实类。同一对 (actual, pred) 一次出现就加 1。
        pred = probabilities.argmax(axis=1).numpy()
        actual = labels.numpy()
        np.add.at(confusion, (actual, pred), 1)
        # predictions 按读取顺序记 (真实编号, 预测编号, 最高 Softmax 值)。最高值是模型给的分数，不是实测正确概率。
        if with_predictions:
            predictions.extend(zip(actual, pred, probabilities.max(axis=1).numpy()))
    # hits 是每类预测正确数；truth 是每类实际出现数（行和）；predicted 是被模型判为各类别的张数（列和，也计入判错的）。
    hits = confusion.diagonal()
    truth, predicted = confusion.sum(axis=1), confusion.sum(axis=0)

    # num、denom 是 26 个类别各自的分子和分母。分母为 0 的类给 0 分，最后对 26 类等权取平均。
    def ratio(num, denom):
        return np.divide(num, denom, out=np.zeros(26), where=denom != 0).mean().item()

    # count 是总张数。准确率 = 正确总数/count，平均损失 = 损失总和/count。
    count = int(truth.sum())
    return dict(accuracy=float(hits.sum()/count), loss=total_loss/count,
                # 对单个类别：精确率 = hits/predicted，召回率 = hits/truth，F1 = 2×hits/(truth+predicted)。再分别取宏平均。
                precision=ratio(hits, predicted), recall=ratio(hits, truth),
                f1=ratio(2*hits, truth+predicted), count=count, correct=int(hits.sum())), predictions


# 把逐图预测写入 path。batches 提供测试图片路径，predictions 给出对应标签和分数；两边长度不一致就报错。
def save_predictions(path, batches, predictions):
    # temp 是临时 CSV 路径。stream 是文件句柄，writer 逐行写出，完成后再替换目标。
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("file", "true_label", "pred_label", "confidence"))
        # image 是图像路径；label 是真实编号，pred 是预测编号，confidence 是最高 Softmax 值。写出的是相对测试集根目录的路径和字母。
        for (image, _), (label, pred, confidence) in zip(batches.dataset.samples, predictions, strict=True):
            writer.writerow((image.relative_to(cfg.TEST_DIR).as_posix(), cfg.CLASS_NAMES[label],
                             cfg.CLASS_NAMES[pred], float(confidence)))
    temp.replace(path)


# 训练编号为 code 的一组实验，device 是 CPU 或 GPU 的设备名。返回最佳轮次、指标和训练历史，并保存权重。
def train(code, device):
    # conf 是该组设置。同一个 seed 分别交给 Python、NumPy 和飞桨，方便复现实验的随机过程。
    conf = settings(code)
    random.seed(conf["seed"])
    np.random.seed(conf["seed"])
    paddle.seed(conf["seed"])
    # model 是网络，transform 是输入预处理；train_batches 用来更新参数，val_batches 用来挑权重。
    model, transform = build(code, conf, conf["pretrained"])
    train_batches, val_batches = [
        loader(root, transform, conf["batch_size"]) for root in (cfg.TRAIN_DIR, cfg.VAL_DIR)]
    assert tuple(len(b.dataset) for b in (train_batches, val_batches)) == (1092, 234)
    # scheduler 按余弦曲线降学习率：lr(t) = lr_min + (lr_start−lr_min)×(1+cos(πt/T_max))/2。这里 T_max 是总轮数。
    scheduler = paddle.optimizer.lr.CosineAnnealingDecay(conf["lr"], T_max=conf["epochs"])
    # optimizer 根据反向传播算出的梯度更新模型参数，使用 scheduler 的当前步长。
    optimizer = build_optimizer(model, conf["optimizer"], scheduler, conf["weight_decay"])
    # amp 表示本次是否开 GPU 混合精度。scaler 在反传前放大损失，减少半精度小梯度变成 0 的情况。
    amp = device.startswith("gpu") and code[0] in ("E","S")
    scaler = paddle.amp.GradScaler(init_loss_scaling=1024) if amp else None
    # history 记每轮指标；best 是当前最佳 (正确张数, 负验证损失)。weights 是最终权重路径，pending 是训练过程中反复覆盖的临时文件。
    history = []
    best = (-1, -math.inf)
    weights = cfg.MODELS_DIR / f"{code}_best.pdparams"
    pending = weights.with_suffix(".tmp")
    # started 记录训练计时起点。epoch 从 1 到 50，每轮开始先切回训练模式。
    started = perf_counter()
    print(f"{code} {conf}", flush=True)
    for epoch in range(1, conf["epochs"] + 1):
        model.train()
        # loss_sum 是本轮逐样本损失总和，correct 是本轮预测正确的张数。
        loss_sum = paddle.zeros([])
        correct = paddle.zeros([], dtype="int64")
        for images, labels in train_batches:
            # logits 是本批的分类分数，loss 是这一批的平均交叉熵。label_smoothing 非零时，使用这个实验设定的平滑标签。
            with paddle.amp.auto_cast(enable=amp):
                logits = model(images)
                loss = paddle.nn.functional.cross_entropy(logits, labels, label_smoothing=conf["label_smoothing"])
            # 普通模式直接反传和更新；混合精度先得到 scaled（放大后的损失），再由 scaler 管理梯度缩放和更新。每批结束清掉梯度。
            if scaler is None:
                loss.backward()
                optimizer.step()
            else:
                scaled = scaler.scale(loss)
                scaled.backward()
                scaler.minimize(optimizer, scaled)
            optimizer.clear_grad()
            # loss 是批平均值，乘 len(labels) 才是这批的损失总和。detach 只取统计值，不把统计累加进反传图。
            loss_sum += loss.detach() * len(labels)
            # argmax(axis=1) 取每张图最高分的类编号；与真实标签相等计 1，不相等计 0。
            correct += (logits.detach().argmax(axis=1) == labels).sum()
        # val 是这一轮的验证结果。entry 记录本轮学习率和指标；训练准确率和训练平均损失都按 1092 张求平均。
        val, _ = evaluate(model, val_batches)
        entry = dict(epoch=epoch, lr=scheduler.get_lr(), train_acc=float(correct)/1092,
                     train_loss=float(loss_sum)/1092, val_acc=val["accuracy"], val_loss=val["loss"])
        history.append(entry)
        # score 先比验证集正确张数，正确数相同再选损失较小的。best_entry 保存胜出那轮的记录。
        score = (val["correct"], -val["loss"])
        if score > best:
            best, best_entry = score, entry
            paddle.save(model.state_dict(), str(pending))
        # 本轮统计和权重保存完后，把调度器走一步，给下一轮更新学习率。
        scheduler.step()
        print(f"{code} {epoch}/{conf['epochs']} val={val['correct']}/234 loss={val['loss']:.5f}", flush=True)
    # seconds 是结束时间减 started。result 收集本次配置、最佳验证表现、参数量和每轮指标。
    seconds = perf_counter() - started
    result = dict(protocol=PROTOCOL, experiment=code, model=conf["model"], config=conf, device=device,
                  # 每块可训练参数的数量是各维尺寸相乘；把这些数量相加得到参数总量，冻结参数不计。
                  trainable_parameters=sum(math.prod(p.shape) for p in model.parameters() if not p.stop_gradient),
                  class_names=cfg.CLASS_NAMES, best_epoch=best_entry["epoch"],
                  best_val_acc=best_entry["val_acc"], best_val_loss=best_entry["val_loss"],
                  seconds=seconds, history=history)
    # 把最佳权重从临时名改为正式名。元数据文件不含逐轮历史，history_*.json 才包含完整历史。
    pending.replace(weights)
    json_write(cfg.MODELS_DIR / f"{code}_meta.json", {k:v for k,v in result.items() if k!="history"})
    json_write(cfg.RESULTS_DIR / f"history_{code}.json", result)
    return result


# 直接运行本文件只训练 S01；从断点续跑其余实验使用 train50.py。
if __name__ == "__main__":
    paddle.set_device("gpu:0")
    train("S01","gpu:0")
