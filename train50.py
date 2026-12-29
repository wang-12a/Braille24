"""Launch from Braille50. Resume completed runs and evaluate validation winners."""
import os
from pathlib import Path
# ROOT 是这份脚本所在的项目目录。预训练权重、训练结果都从这个目录找。
ROOT = Path(__file__).resolve().parent
# PADDLE_HOME 指向项目里的 cache 文件夹，避免把飞桨缓存写到用户主目录。
os.environ["PADDLE_HOME"] = str(ROOT / "cache")
import csv
import gc
import json
import traceback
import msvcrt
import paddle
import paddle.utils.download as download
# WEIGHTS_HOME 是飞桨实际查找预训练权重的目录，这里也设到 cache。
download.WEIGHTS_HOME = str(ROOT / "cache")
import run_24_experiments as exp
from experiment_ids import records, representatives
from config import RESULTS_DIR, MODELS_DIR, TEST_DIR
from PIL import Image, ImageDraw


# 给一组实验画训练曲线。code 是实验编号，history 按轮保存训练和验证指标。结果写成 PNG，没有返回值。
def curve(code, history):
    # image 是 1000×450 的白底图，draw 在这张图上画框、曲线和文字。
    image = Image.new("RGB", (1000, 450), "white")
    draw = ImageDraw.Draw(image)
    # offset 是图表左边的横坐标。左图画准确率 acc，右图画损失 loss。
    for offset, metric in [(40, "acc"), (540, "loss")]:
        # ymax 是纵轴上限。准确率用 1；损失取训练和验证 50 轮里的最大值。row 是一轮的记录，key 是 train_ 或 val_。
        ymax = 1 if metric == "acc" else max(row[key + metric] for row in history for key in ("train_", "val_"))
        draw.text((offset, 12), f"{code}   {metric}    top = {ymax:.3f}", fill="black")
        draw.rectangle((offset, 45, offset+420, 390), outline="gray")
        # j 是图例编号；key 选训练或验证记录，color 是对应的线色。
        for j, (key, color) in enumerate([("train_", "blue"), ("val_", "green")]):
            # i 从 0 数到 49。横坐标 x = offset + 420×i/49；纵坐标 y = 390 − 345×指标值/ymax。图像坐标向下为正，所以指标越大，点越靠上。
            draw.line([(offset+420*i/49, 390-345*row[key+metric]/ymax) for i,row in enumerate(history)], fill=color, width=3)
            draw.text((offset+100*j,405), key+metric, fill=color)
        draw.text((offset+360,405),"50 epochs",fill="black")
    image.save(RESULTS_DIR / f"curve_{code}.png")


# 把 runs 里的已完成实验写入 progress.csv；该实验还没生成曲线时，顺手补画。runs 的键是实验编号，值是对应的训练记录。
def summary(runs):
    # temp 是临时文件路径。先把完整表写到这里，再替换旧表，避免读到只写了一半的 CSV。
    temp = RESULTS_DIR / "progress.tmp"
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        # stream 是打开的临时文件；writer 把表头和每条实验记录写成 CSV 行。
        writer = csv.writer(stream)
        writer.writerow("编号 模型 轮数 最佳轮 验证准确率 验证损失 参数量 秒 学习率 优化器 批大小 激活 Dropout 权重衰减 标签平滑 预训练".split())
        for code, rec in runs.items():
            # code 是实验编号，rec 是该实验的结果，c 是它实际用的超参数。
            c = rec["config"]
            writer.writerow([code,rec["model"],len(rec["history"]),rec["best_epoch"],rec["best_val_acc"],
                rec["best_val_loss"], rec["trainable_parameters"],rec["seconds"],c["lr"],c["optimizer"],
                c["batch_size"],c["activation"],c["dropout"],c["weight_decay"],c["label_smoothing"],c["pretrained"]])
            if not (RESULTS_DIR / f"curve_{code}.png").exists():
                curve(code, rec["history"])
    try:
        # 如果 Excel 正占用 progress.csv，Windows 可能不让替换。先关表，下次生成时会重试。
        temp.replace(RESULTS_DIR / "progress.csv")
    except PermissionError:
        print("Close progress.csv to refresh")


# 用 family（E 或 S）的验证集第一名做一次正式测试。runs 是所有已完成的训练记录；把测试指标和逐图预测写到 results。
def finish(family, runs):
    # chosen 是验证集选出来的实验编号；out 是该模型家族的正式测试报告。
    chosen = representatives(runs)[family]
    out = RESULTS_DIR / f"winner_{family}.json"
    if out.exists() and json.loads(out.read_text(encoding="utf8"))["code"] == chosen:
        return
    # rec 是获胜实验的训练记录。model 按其中的设置建结构，transform 是对应的输入预处理。下一行再从文件装入最佳轮次的参数。
    rec = runs[chosen]
    model, transform = exp.build(chosen, rec["config"])
    model.set_state_dict(paddle.load(str(MODELS_DIR / f"{chosen}_best.pdparams")))
    # batches 按每批 16 张读取固定测试集；scores 是汇总指标，predictions 是逐张预测。
    batches = exp.loader(TEST_DIR, transform, 16)
    scores, predictions = exp.evaluate(model, batches, True)
    assert scores["count"] == 234
    exp.save_predictions(RESULTS_DIR / f"preds_{chosen}.csv", batches, predictions)
    # result 记录实验编号、验证准确率、参数量和测试指标。正式测试成绩不参与选择 chosen。
    result = dict(code=chosen, validation=rec["best_val_acc"], parameters=rec["trainable_parameters"], test=scores)
    exp.json_write(out, result)
    print(result, flush=True)


# 从已有结果接着跑：跳过已完成的编号，补齐 S 系列，然后测试 E 和 S 各自的第一名。
def main():
    paddle.set_device("gpu:0")
    # runs 只收录当前协议的历史记录；下面检查已有记录是否都跑满 50 轮。
    runs = records(RESULTS_DIR)
    assert all(len(r["history"]) == 50 for r in runs.values())
    summary(runs)
    for family in "ES":
        # family 决定模型家族，i 从 1 到 12，code 补两位数字，如 S03。
        for i in range(1,13):
            code = f"{family}{i:02d}"
            if code in runs:
                continue
            # 这份续跑脚本只补 S 系列。若缺 E 系列的结果，断言直接报错，不会在这里重训。
            assert family == "S"
            try:
                exp.train(code, "gpu:0")
            except Exception:
                traceback.print_exc()
                print("Failed:",code,flush=True)
                break
            runs = records(RESULTS_DIR)
            summary(runs)
            # 回收 Python 不再使用的对象，并释放飞桨留着备用的 GPU 显存。
            gc.collect()
            paddle.device.cuda.empty_cache()
        # sum 对该家族的已完成实验计数。凑齐 12 组，才做这一家的正式测试。
        if sum(k.startswith(family) for k in runs)==12:
            finish(family,runs)
            gc.collect()
            paddle.device.cuda.empty_cache()
    print("completed",len(runs),flush=True)
    if len(runs)!=24:
        raise RuntimeError("Check errors and restart for missing runs")


if __name__ == "__main__":
    # lock 是 Windows 下的批处理锁。用非阻塞方式锁住 1 个字节，避免两份进程同时写同一组权重和报告。
    with (RESULTS_DIR / "batch.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        main()
