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

BASE_LR = dict(E=1e-4, S=1e-4)


def settings(code):
    family, number = code[0], int(code[1:])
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
        path, label = self.samples[index]
        with Image.open(path) as source:
            image = augment(source.convert("RGB"), label)
        return self.transform(image), np.int64(label)


def build(code, conf, pretrained=False):
    return build_model(conf["model"], pretrained=pretrained, activation=conf["activation"],
                       dropout=conf["dropout"], hidden_dim=conf["hidden_dim"]), build_transforms()


def loader(root, transform, batch):
    training = root == cfg.TRAIN_DIR
    data = (OnlineDataset if training else BrailleDataset)(root, transform)
    return paddle.io.DataLoader(data, batch_size=batch, shuffle=training, num_workers=0)


def json_write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


@paddle.no_grad()
def evaluate(model, batches, with_predictions=False):
    model.eval()
    confusion = np.zeros((26, 26), dtype=np.int64)
    total_loss = 0.
    predictions = []
    for images, labels in batches:
        logits = model(images)
        total_loss += float(paddle.nn.functional.cross_entropy(logits, labels, reduction="sum"))
        probabilities = paddle.nn.functional.softmax(logits, axis=1)
        pred = probabilities.argmax(axis=1).numpy()
        actual = labels.numpy()
        np.add.at(confusion, (actual, pred), 1)
        if with_predictions:
            predictions.extend(zip(actual, pred, probabilities.max(axis=1).numpy()))
    hits = confusion.diagonal()
    truth, predicted = confusion.sum(axis=1), confusion.sum(axis=0)

    def ratio(num, denom):
        return np.divide(num, denom, out=np.zeros(26), where=denom != 0).mean().item()

    count = int(truth.sum())
    return dict(accuracy=float(hits.sum()/count), loss=total_loss/count,
                precision=ratio(hits, predicted), recall=ratio(hits, truth),
                f1=ratio(2*hits, truth+predicted), count=count, correct=int(hits.sum())), predictions


def save_predictions(path, batches, predictions):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("file", "true_label", "pred_label", "confidence"))
        for (image, _), (label, pred, confidence) in zip(batches.dataset.samples, predictions, strict=True):
            writer.writerow((image.relative_to(cfg.TEST_DIR).as_posix(), cfg.CLASS_NAMES[label],
                             cfg.CLASS_NAMES[pred], float(confidence)))
    temp.replace(path)


def train(code, device):
    conf = settings(code)
    random.seed(conf["seed"])
    np.random.seed(conf["seed"])
    paddle.seed(conf["seed"])
    model, transform = build(code, conf, conf["pretrained"])
    train_batches, val_batches = [
        loader(root, transform, conf["batch_size"]) for root in (cfg.TRAIN_DIR, cfg.VAL_DIR)]
    assert tuple(len(b.dataset) for b in (train_batches, val_batches)) == (1092, 234)
    scheduler = paddle.optimizer.lr.CosineAnnealingDecay(conf["lr"], T_max=conf["epochs"])
    optimizer = build_optimizer(model, conf["optimizer"], scheduler, conf["weight_decay"])
    amp = device.startswith("gpu") and code[0] in ("E","S")
    scaler = paddle.amp.GradScaler(init_loss_scaling=1024) if amp else None
    history = []
    best = (-1, -math.inf)
    weights = cfg.MODELS_DIR / f"{code}_best.pdparams"
    pending = weights.with_suffix(".tmp")
    started = perf_counter()
    print(f"{code} {conf}", flush=True)
    for epoch in range(1, conf["epochs"] + 1):
        model.train()
        loss_sum = paddle.zeros([])
        correct = paddle.zeros([], dtype="int64")
        for images, labels in train_batches:
            with paddle.amp.auto_cast(enable=amp):
                logits = model(images)
                loss = paddle.nn.functional.cross_entropy(logits, labels, label_smoothing=conf["label_smoothing"])
            if scaler is None:
                loss.backward()
                optimizer.step()
            else:
                scaled = scaler.scale(loss)
                scaled.backward()
                scaler.minimize(optimizer, scaled)
            optimizer.clear_grad()
            loss_sum += loss.detach() * len(labels)
            correct += (logits.detach().argmax(axis=1) == labels).sum()
        val, _ = evaluate(model, val_batches)
        entry = dict(epoch=epoch, lr=scheduler.get_lr(), train_acc=float(correct)/1092,
                     train_loss=float(loss_sum)/1092, val_acc=val["accuracy"], val_loss=val["loss"])
        history.append(entry)
        score = (val["correct"], -val["loss"])
        if score > best:
            best, best_entry = score, entry
            paddle.save(model.state_dict(), str(pending))
        scheduler.step()
        print(f"{code} {epoch}/{conf['epochs']} val={val['correct']}/234 loss={val['loss']:.5f}", flush=True)
    seconds = perf_counter() - started
    result = dict(protocol=PROTOCOL, experiment=code, model=conf["model"], config=conf, device=device,
                  trainable_parameters=sum(math.prod(p.shape) for p in model.parameters() if not p.stop_gradient),
                  class_names=cfg.CLASS_NAMES, best_epoch=best_entry["epoch"],
                  best_val_acc=best_entry["val_acc"], best_val_loss=best_entry["val_loss"],
                  seconds=seconds, history=history)
    pending.replace(weights)
    json_write(cfg.MODELS_DIR / f"{code}_meta.json", {k:v for k,v in result.items() if k!="history"})
    json_write(cfg.RESULTS_DIR / f"history_{code}.json", result)
    return result


if __name__ == "__main__":
    paddle.set_device("gpu:0")
    train("S01","gpu:0")
