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

# 两组实验的基准学习率都是 0.0001；特定编号在 settings 中乘倍率。
BASE_LR = dict(E=1e-4, S=1e-4)


def settings(code):
    # 编号首字母区分 AlexNet（E）和 ResNet50（S），末尾两位指定第几组超参数。
    family, number = code[0], int(code[1:])
    # E/S 相同序号对应同一组对照；余弦调度和 50 轮固定，特殊项按序号覆盖默认值。
    # 学习率倍率只在 02、03、05 改；批大小指一次反向传播前喂给模型的图像数。
    # Dropout 仅给 AlexNet 分类头配置；weight_decay 是权重衰减，label_smoothing 是标签平滑。
    return dict(model=SERIES[family], epochs=50,
                lr=BASE_LR[family] * {2: .5, 3: 2, 5: 10}.get(number, 1),
                optimizer={4: "Adam", 5: "Momentum", 12: "Adam"}.get(number, "AdamW"),
                batch_size={6: 16, 7: 64}.get(number, 32), scheduler="cosine",
                activation="leaky_relu" if number == 10 else "relu",
                dropout=None if family == "S" else {8: .10, 9: .35, 12: .10}.get(number, .15),
                weight_decay={8: 1e-5, 9: 1e-3, 12: 1e-5}.get(number, 1e-4) if family == "S" else 1e-4,
                label_smoothing=.05 if number == 11 else 0, hidden_dim=256,
                pretrained=family in ("E","S"), seed=cfg.SEED, treatment=TREATMENTS[number-1])


class OnlineDataset(BrailleDataset):
    def __getitem__(self, index):
        # index 找到图片的磁盘路径与 0–25 的字母编号；同一标签下在线修改图像外观。
        path, label = self.samples[index]
        with Image.open(path) as source:
            image = augment(source.convert("RGB"), label)
        # 返回预处理后的图片及 int64 分类编号，供交叉熵直接使用。
        return self.transform(image), np.int64(label)


def build(code, conf, pretrained=False):
    # 按实验配置创建网络；训练可加载预训练参数，同时返回模型使用的图像变换。
    return build_model(conf["model"], pretrained=pretrained, activation=conf["activation"],
                       dropout=conf["dropout"], hidden_dim=conf["hidden_dim"]), build_transforms()


def loader(root, transform, batch):
    # 只有训练目录使用在线增强和打乱；验证/测试走普通数据集，顺序固定。
    training = root == cfg.TRAIN_DIR
    data = (OnlineDataset if training else BrailleDataset)(root, transform)
    return paddle.io.DataLoader(data, batch_size=batch, shuffle=training, num_workers=0)


def json_write(path, value):
    # 先写同目录临时文件，完成后再替换正式文件，避免留下一份写了一半的结果。
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


@paddle.no_grad()
def evaluate(model, batches, with_predictions=False):
    model.eval()
    # 矩阵的行是真实字母、列是预测字母；对角线是预测正确的数量。
    confusion = np.zeros((26, 26), dtype=np.int64)
    total_loss = 0.
    predictions = []
    for images, labels in batches:
        # logits 是每张图对应的 26 个原始分类分数，不是概率。
        logits = model(images)
        # 逐批累加所有样本交叉熵，最后除以样本总数而不是批次数。
        total_loss += float(paddle.nn.functional.cross_entropy(logits, labels, reduction="sum"))
        # Softmax 把 26 个分数转成和为 1 的数；argmax 取分数最高的预测类。
        probabilities = paddle.nn.functional.softmax(logits, axis=1)
        pred = probabilities.argmax(axis=1).numpy()
        actual = labels.numpy()
        # 每个（真实类，预测类）对应的格子加 1；同一批重复命中同格也会逐条计数。
        np.add.at(confusion, (actual, pred), 1)
        if with_predictions:
            predictions.extend(zip(actual, pred, probabilities.max(axis=1).numpy()))
    # hits 是每类真阳性；truth 是各类真实数量，predicted 是模型判成各类的数量。
    hits = confusion.diagonal()
    truth, predicted = confusion.sum(axis=1), confusion.sum(axis=0)

    def ratio(num, denom):
        # 每类先算一个比值再对 26 类平均；分母为零的类别按 0 处理。
        return np.divide(num, denom, out=np.zeros(26), where=denom != 0).mean().item()

    count = int(truth.sum())
    # 准确率是总命中/总样本；宏精确率、宏召回率分别按预测数、真实数作分母。
    # 每类 F1 = 2×真阳性/(真实数+预测数)，再在 26 类上取平均。
    return dict(accuracy=float(hits.sum()/count), loss=total_loss/count,
                precision=ratio(hits, predicted), recall=ratio(hits, truth),
                f1=ratio(2*hits, truth+predicted), count=count, correct=int(hits.sum())), predictions


def save_predictions(path, batches, predictions):
    # 先写同目录临时文件，完成后再替换正式文件，避免留下一份写了一半的结果。
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("file", "true_label", "pred_label", "confidence"))
        # 按测试集顺序把图片路径和逐图预测配成一对；strict 检查两边条数一致。
        for (image, _), (label, pred, confidence) in zip(batches.dataset.samples, predictions, strict=True):
            writer.writerow((image.relative_to(cfg.TEST_DIR).as_posix(), cfg.CLASS_NAMES[label],
                             cfg.CLASS_NAMES[pred], float(confidence)))
    temp.replace(path)


def train(code, device):
    # conf 保存本次超参数；三个随机种子分别控制 Python、NumPy 与 Paddle 随机状态。
    conf = settings(code)
    random.seed(conf["seed"])
    np.random.seed(conf["seed"])
    paddle.seed(conf["seed"])
    model, transform = build(code, conf, conf["pretrained"])
    train_batches, val_batches = [
        loader(root, transform, conf["batch_size"]) for root in (cfg.TRAIN_DIR, cfg.VAL_DIR)]
    assert tuple(len(b.dataset) for b in (train_batches, val_batches)) == (1092, 234)
    # 余弦调度在 50 轮内改变学习率，优化器每轮更新前使用当前学习率。
    scheduler = paddle.optimizer.lr.CosineAnnealingDecay(conf["lr"], T_max=conf["epochs"])
    optimizer = build_optimizer(model, conf["optimizer"], scheduler, conf["weight_decay"])
    # GPU 上可开启混合精度；缩放小梯度，减少低精度下变成 0 的情况。
    amp = device.startswith("gpu") and code[0] in ("E","S")
    scaler = paddle.amp.GradScaler(init_loss_scaling=1024) if amp else None
    history = []
    # 比较键先看验证集答对几张，再看验证损失的相反数；越大越好。
    best = (-1, -math.inf)
    weights = cfg.MODELS_DIR / f"{code}_best.pdparams"
    pending = weights.with_suffix(".tmp")
    started = perf_counter()
    print(f"{code} {conf}", flush=True)
    for epoch in range(1, conf["epochs"] + 1):
        model.train()
        # 当前训练轮从零累计总损失与正确图片数。
        loss_sum = paddle.zeros([])
        correct = paddle.zeros([], dtype="int64")
        for images, labels in train_batches:
            with paddle.amp.auto_cast(enable=amp):
                logits = model(images)
                # 交叉熵用真实标签和原始分类分数计算训练误差；不先做 Softmax。
                loss = paddle.nn.functional.cross_entropy(logits, labels, label_smoothing=conf["label_smoothing"])
            # 普通精度直接反传并更新；混合精度先放大 loss，由 scaler 协调更新。
            if scaler is None:
                loss.backward()
                optimizer.step()
            else:
                scaled = scaler.scale(loss)
                scaled.backward()
                scaler.minimize(optimizer, scaled)
            # 清除本批的梯度，防止意外累加到下一批。
            optimizer.clear_grad()
            # 每批平均损失乘批内样本数再累加，让最后一个小批次权重正确。
            loss_sum += loss.detach() * len(labels)
            correct += (logits.detach().argmax(axis=1) == labels).sum()
        # 训练完这一轮只用验证集衡量 checkpoint，不用测试集选轮。
        val, _ = evaluate(model, val_batches)
        # 用 1092 张训练图计算平均损失/准确率，并记录本轮验证结果。
        entry = dict(epoch=epoch, lr=scheduler.get_lr(), train_acc=float(correct)/1092,
                     train_loss=float(loss_sum)/1092, val_acc=val["accuracy"], val_loss=val["loss"])
        history.append(entry)
        # tuple 按先后字段比较；验证正确数相同时选择损失较低的权重。
        score = (val["correct"], -val["loss"])
        if score > best:
            best, best_entry = score, entry
            paddle.save(model.state_dict(), str(pending))
        scheduler.step()
        print(f"{code} {epoch}/{conf['epochs']} val={val['correct']}/234 loss={val['loss']:.5f}", flush=True)
    seconds = perf_counter() - started
    # 每个参数张量各维乘积是元素数，只统计允许更新的参数；另记录用时和逐轮曲线。
    result = dict(protocol=PROTOCOL, experiment=code, model=conf["model"], config=conf, device=device,
                  trainable_parameters=sum(math.prod(p.shape) for p in model.parameters() if not p.stop_gradient),
                  class_names=cfg.CLASS_NAMES, best_epoch=best_entry["epoch"],
                  best_val_acc=best_entry["val_acc"], best_val_loss=best_entry["val_loss"],
                  seconds=seconds, history=history)
    # 训练完成后保存最佳轮的权重及元数据；历史曲线单独写入 results。
    pending.replace(weights)
    json_write(cfg.MODELS_DIR / f"{code}_meta.json", {k:v for k,v in result.items() if k!="history"})
    json_write(cfg.RESULTS_DIR / f"history_{code}.json", result)
    return result


if __name__ == "__main__":
    paddle.set_device("gpu:0")
    # 这个文件直接启动时只训练 S01，不会自动重跑全部 24 个实验。
    train("S01","gpu:0")
