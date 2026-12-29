"""Launch from Braille50. Resume completed runs and evaluate validation winners."""
# 答辩定位：完整实验的 Windows 批量入口。它负责续跑、生成曲线与汇总表、按验证表现选代表模型、在测试集上评估。
import os
from pathlib import Path
# ROOT 取脚本目录的绝对路径；将 Paddle 缓存定位到工程下的 cache，不依赖运行命令的当前目录。
ROOT = Path(__file__).resolve().parent
os.environ["PADDLE_HOME"] = str(ROOT / "cache")
import csv
import gc
import json
import traceback
import msvcrt
import paddle
import paddle.utils.download as download
# WEIGHTS_HOME 指预训练权重的下载缓存。exp 是训练实验模块别名。
download.WEIGHTS_HOME = str(ROOT / "cache")
import run_24_experiments as exp
from experiment_ids import records, representatives
from config import RESULTS_DIR, MODELS_DIR, TEST_DIR
from PIL import Image, ImageDraw


# code 是实验编号；history 是训练记录，每个元素对应一轮。函数把准确率和损失各画在一块画布区域。
def curve(code, history):
    # image 是 1000×450 的白图，draw 是绘图句柄。
    image = Image.new("RGB", (1000, 450), "white")
    draw = ImageDraw.Draw(image)
    # offset 是各面板的横坐标起点；metric 是要画的 acc 或 loss。
    for offset, metric in [(40, "acc"), (540, "loss")]:
        # ymax 是纵轴上限：准确率固定为 1，损失取训练和验证全部轮次的最大值。
        ymax = 1 if metric == "acc" else max(row[key + metric] for row in history for key in ("train_", "val_"))
        draw.text((offset, 12), f"{code}   {metric}    top = {ymax:.3f}", fill="black")
        draw.rectangle((offset, 45, offset+420, 390), outline="gray")
        # key 用 train_ / val_ 选字段，color 决定线颜色，j 用于错开两项图例。
        for j, (key, color) in enumerate([("train_", "blue"), ("val_", "green")]):
            # i 为从 0 开始的轮序号，row 为这一轮数据。x=起点+420×i/49（50 点跨 49 间隔）；像素 y 向下增长，所以 y=390−345×数值/上限。
            draw.line([(offset+420*i/49, 390-345*row[key+metric]/ymax) for i,row in enumerate(history)], fill=color, width=3)
            draw.text((offset+100*j,405), key+metric, fill=color)
        # 图例页脚写明 50 轮；保存的 curve_编号.png 用于比较训练过程。
        draw.text((offset+360,405),"50 epochs",fill="black")
    image.save(RESULTS_DIR / f"curve_{code}.png")


# runs 是以编号为键的完整训练记录；汇总生成 progress.csv 和缺失的曲线。
def summary(runs):
    # temp 先接收完整 CSV；utf-8-sig 带 BOM，便于 Windows 表格软件识别中文。
    temp = RESULTS_DIR / "progress.tmp"
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow("编号 模型 轮数 最佳轮 验证准确率 验证损失 参数量 秒 学习率 优化器 批大小 激活 Dropout 权重衰减 标签平滑 预训练".split())
        # code 是编号，rec 是对应实验记录；c 是其中的配置。表里并排写最佳轮、验证指标、耗时与超参。
        for code, rec in runs.items():
            c = rec["config"]
            writer.writerow([code,rec["model"],len(rec["history"]),rec["best_epoch"],rec["best_val_acc"],
                rec["best_val_loss"], rec["trainable_parameters"],rec["seconds"],c["lr"],c["optimizer"],
                c["batch_size"],c["activation"],c["dropout"],c["weight_decay"],c["label_smoothing"],c["pretrained"]])
            # 缺曲线时才绘制，已有曲线不在这一步重画。
            if not (RESULTS_DIR / f"curve_{code}.png").exists():
                curve(code, rec["history"])
    # 最后替换正式表；PermissionError 常见于表被其他程序占用，这时提示关闭后刷新。
    try:
        temp.replace(RESULTS_DIR / "progress.csv")
    except PermissionError:
        print("Close progress.csv to refresh")


# family 为系列首字母，runs 是全体实验记录。先按验证指标选该系列代表，再用测试集评估。
def finish(family, runs):
    # chosen 是选出的编号，out 是赢家摘要 JSON。若已有相同编号的结果则跳过，避免重复测试。
    chosen = representatives(runs)[family]
    out = RESULTS_DIR / f"winner_{family}.json"
    if out.exists() and json.loads(out.read_text(encoding="utf8"))["code"] == chosen:
        return
    # rec 为选中实验的配置与统计。按相同配置创建 model、transform，再载入最佳轮保存的权重。
    rec = runs[chosen]
    model, transform = exp.build(chosen, rec["config"])
    model.set_state_dict(paddle.load(str(MODELS_DIR / f"{chosen}_best.pdparams")))
    # batches 是每批 16 张的测试加载器；scores 为汇总指标，predictions 为逐图真值、预测与信心。
    batches = exp.loader(TEST_DIR, transform, 16)
    scores, predictions = exp.evaluate(model, batches, True)
    assert scores["count"] == 234
    # 保存每图预测，result 保存代表编号、验证准确率、参数量及测试指标；测试分数不回头改选择。
    exp.save_predictions(RESULTS_DIR / f"preds_{chosen}.csv", batches, predictions)
    result = dict(code=chosen, validation=rec["best_val_acc"], parameters=rec["trainable_parameters"], test=scores)
    exp.json_write(out, result)
    print(result, flush=True)


# 调度入口读取现有记录、遍历 E/S 各 12 组；最后要求合计 24 组。
def main():
    # gpu:0 表示第一块 GPU；runs 只包含符合当前协议的历史文件。先确认已有记录各有 50 轮。
    paddle.set_device("gpu:0")
    runs = records(RESULTS_DIR)
    assert all(len(r["history"]) == 50 for r in runs.values())
    summary(runs)
    # family 是系列前缀，i 是组编号；:02d 将 1 转成 01。
    for family in "ES":
        for i in range(1,13):
            code = f"{family}{i:02d}"
            if code in runs:
                continue
            # 当前入口只补齐 S 系列；如果缺 E 记录会断言失败，不会误判整个批次完成。
            assert family == "S"
            # 对缺失编号尝试训练；失败后打印调用栈和编号，退出该系列内层循环，不把失败算作完成。
            try:
                exp.train(code, "gpu:0")
            except Exception:
                traceback.print_exc()
                print("Failed:",code,flush=True)
                break
            # 重新从结果目录读取 runs，再刷新表与曲线；回收对象并释放 Paddle 的空闲 CUDA 缓存，为后续运行留空间。
            runs = records(RESULTS_DIR)
            summary(runs)
            gc.collect()
            paddle.device.cuda.empty_cache()
        # 统计当前系列前缀匹配的记录数；只有恰满 12 组才执行 finish。
        if sum(k.startswith(family) for k in runs)==12:
            finish(family,runs)
            gc.collect()
            paddle.device.cuda.empty_cache()
    print("completed",len(runs),flush=True)
    # 不到 24 组视为尚未跑完，提示检查报错后重启；已有记录在下次会被跳过。
    if len(runs)!=24:
        raise RuntimeError("Check errors and restart for missing runs")


# 直接运行本脚本时拿 batch.lock 的非阻塞文件锁，防止两个 Windows 批量任务同时写同一批输出。
if __name__ == "__main__":
    with (RESULTS_DIR / "batch.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        main()
