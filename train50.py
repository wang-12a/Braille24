"""Launch from Braille50. Resume completed runs and evaluate validation winners."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent
os.environ["PADDLE_HOME"] = str(ROOT / "cache")
import csv
import gc
import json
import traceback
import msvcrt
import paddle
import paddle.utils.download as download
download.WEIGHTS_HOME = str(ROOT / "cache")
import run_24_experiments as exp
from experiment_ids import records, representatives
from config import RESULTS_DIR, MODELS_DIR, TEST_DIR
from PIL import Image, ImageDraw


def curve(code, history):
    image = Image.new("RGB", (1000, 450), "white")
    draw = ImageDraw.Draw(image)
    for offset, metric in [(40, "acc"), (540, "loss")]:
        ymax = 1 if metric == "acc" else max(row[key + metric] for row in history for key in ("train_", "val_"))
        draw.text((offset, 12), f"{code}   {metric}    top = {ymax:.3f}", fill="black")
        draw.rectangle((offset, 45, offset+420, 390), outline="gray")
        for j, (key, color) in enumerate([("train_", "blue"), ("val_", "green")]):
            draw.line([(offset+420*i/49, 390-345*row[key+metric]/ymax) for i,row in enumerate(history)], fill=color, width=3)
            draw.text((offset+100*j,405), key+metric, fill=color)
        draw.text((offset+360,405),"50 epochs",fill="black")
    image.save(RESULTS_DIR / f"curve_{code}.png")


def summary(runs):
    temp = RESULTS_DIR / "progress.tmp"
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow("编号 模型 轮数 最佳轮 验证准确率 验证损失 参数量 秒 学习率 优化器 批大小 激活 Dropout 权重衰减 标签平滑 预训练".split())
        for code, rec in runs.items():
            c = rec["config"]
            writer.writerow([code,rec["model"],len(rec["history"]),rec["best_epoch"],rec["best_val_acc"],
                rec["best_val_loss"], rec["trainable_parameters"],rec["seconds"],c["lr"],c["optimizer"],
                c["batch_size"],c["activation"],c["dropout"],c["weight_decay"],c["label_smoothing"],c["pretrained"]])
            if not (RESULTS_DIR / f"curve_{code}.png").exists():
                curve(code, rec["history"])
    try:
        temp.replace(RESULTS_DIR / "progress.csv")
    except PermissionError:
        print("Close progress.csv to refresh")


def finish(family, runs):
    chosen = representatives(runs)[family]
    out = RESULTS_DIR / f"winner_{family}.json"
    if out.exists() and json.loads(out.read_text(encoding="utf8"))["code"] == chosen:
        return
    rec = runs[chosen]
    model, transform = exp.build(chosen, rec["config"])
    model.set_state_dict(paddle.load(str(MODELS_DIR / f"{chosen}_best.pdparams")))
    batches = exp.loader(TEST_DIR, transform, 16)
    scores, predictions = exp.evaluate(model, batches, True)
    assert scores["count"] == 234
    exp.save_predictions(RESULTS_DIR / f"preds_{chosen}.csv", batches, predictions)
    result = dict(code=chosen, validation=rec["best_val_acc"], parameters=rec["trainable_parameters"], test=scores)
    exp.json_write(out, result)
    print(result, flush=True)


def main():
    paddle.set_device("gpu:0")
    runs = records(RESULTS_DIR)
    assert all(len(r["history"]) == 50 for r in runs.values())
    summary(runs)
    for family in "ES":
        for i in range(1,13):
            code = f"{family}{i:02d}"
            if code in runs:
                continue
            assert family == "S"
            try:
                exp.train(code, "gpu:0")
            except Exception:
                traceback.print_exc()
                print("Failed:",code,flush=True)
                break
            runs = records(RESULTS_DIR)
            summary(runs)
            gc.collect()
            paddle.device.cuda.empty_cache()
        if sum(k.startswith(family) for k in runs)==12:
            finish(family,runs)
            gc.collect()
            paddle.device.cuda.empty_cache()
    print("completed",len(runs),flush=True)
    if len(runs)!=24:
        raise RuntimeError("Check errors and restart for missing runs")


if __name__ == "__main__":
    with (RESULTS_DIR / "batch.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        main()
