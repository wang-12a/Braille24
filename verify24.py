from pathlib import Path
import json, csv, statistics, gc, os
# 把 CPU 算子的 OpenMP 线程设成 1，后面量的是单线程推理时间。
os.environ["OMP_NUM_THREADS"]="1"
from experiment_ids import records, representatives
from predict_demo import BraillePredictor
from export_layers import export
import projector
import tkinter as tk

# results 是结果目录；runs 是读出的实验记录。先检查共 24 组，而且每组都记录了 50 轮。
results=Path('results')
runs=records(results)
assert len(runs)==24 and all(len(row['history'])==50 for row in runs.values())
# i 是配对组号，e 和 s 分别是同组 AlexNet 和 ResNet50 的配置。
for i in range(1,13):
    e,s=[runs[f'{k}{i:02}']['config'] for k in 'ES']
    # diff 收集两组取值不同的字段。模型名、Dropout 和设置名称预期不同，先排除；8、9、12 组还允许权重衰减不同。
    diff={k for k in e if e[k]!=s[k]}-{'model','dropout','treatment'}
    assert diff==({'weight_decay'} if i in (8,9,12) else set()) and s['dropout'] is None
# 导出用来展示的网络层信息。keys 是两种网络各自在验证集上选出的实验编号。
export()
keys=list(representatives(runs).values())
# speed 保存每个模型的 CPU 中位耗时和正确数，table 收集最终 CSV 的数据行。
speed={}
table=[]
# samples 是按路径排序的全部测试 JPG，长度应为 234。
samples=sorted(p for p in Path('data/test').rglob('*') if p.suffix.lower()=='.jpg')
assert len(samples)==234
# key 是待测实验编号。win 是该模型之前生成的正式测试报告，m 是报告中的 GPU 测试指标。
for key in keys:
    win=json.loads((results/f'winner_{key[0]}.json').read_text('utf8'))
    assert win['code']==key
    m=win['test']
    # engine 将这组实验的最佳权重装入 CPU 推理器。先跑 5 张图预热，不把这 5 次耗时记入统计。
    engine=BraillePredictor(key,device='cpu')
    for p in samples[:5]:
        engine.predict(p)
    # times 收集全部正式测试图片的耗时（毫秒），correct 统计 CPU 猜对多少张。
    times=[]
    correct=0
    # p 是当前图片；v 是推理结果。预测字母与图片父目录名相同就给 correct 加 1。
    for p in samples:
        v=engine.predict(p)
        correct+=int(v['pred_upper']==p.parent.name.upper())
        times.append(v['latency_ms'])
    # ms 是 times 的中位数，表示一次单图 CPU 推理的典型耗时。
    ms=statistics.median(times)
    speed[key]=dict(ms=ms,correct=correct)
    print(key,'CPU',speed[key],'GPU',m,flush=True)
    # 这一行汇总模型、最佳轮、验证准确率、正式 GPU 测试指标、训练成本，以及本次 CPU 耗时和正确数。
    table.append([key,runs[key]['model'],runs[key]['best_epoch'],win['validation'],m['correct'],m['count'],m['accuracy'],m['precision'],m['recall'],m['f1'],win['parameters'],runs[key]['seconds'],ms,correct])
    # 完成当前模型后，释放推理器再测下一个。
    del engine
    gc.collect()
# 把表头和 table 写进最终对比 CSV。UTF-8 BOM 便于 Windows Excel 识别中文。
with (results/'最终对比.csv').open('w',encoding='utf-8-sig',newline='') as stream:
    writer=csv.writer(stream)
    writer.writerow('编号 模型 最佳轮 验证准确率 测试正确 测试总数 测试准确率 宏精确率 宏召回率 宏F1 参数量 训练秒数 CPU中位毫秒 CPU正确数'.split())
    writer.writerows(table)
# speed.json 先写临时文件再替换，避免界面读到半个 JSON。
(results/'speed.tmp').write_text(json.dumps(speed),'utf8')
(results/'speed.tmp').replace(results/'speed.json')
# root 是 Tk 窗口，先隐藏。之后逐个调用页面切换，检查演示程序能否正常走下来。
root=tk.Tk()
root.withdraw()
# 将界面的 showerror 替换成抛出异常。title 是弹窗标题，msg 是错误内容；测试碰到错误就停止，不等人点关闭。
projector.messagebox.showerror=lambda title,msg: (_ for _ in ()).throw(RuntimeError(msg))
# a 是演示界面实例，a.reps 应与验证集选出的 keys 一致。
a=projector.BrailleDemoApp(root)
assert a.reps==keys
# 对每个代表模型检查切换权重，再打开结构细节和混淆矩阵。
for key in keys:
    a.switch(0)
    a.choose(key)
    assert a.predictor.exp_name==key
    a.switch(1)
    a.toggle_detail()
    a.switch(2)
    a.toggle_matrix()
# 依次切到实验对照、总览等页面；j 是实验组编号，每组都载入一次，再走一次演示中的下一步。
a.switch(3)
for j in range(len(projector.GROUPS)):a.set_group(j)
a.switch(4)
a.switch(5)
a.step(1)
root.destroy()
print('UI OK',keys)
# 只比较 CPU/GPU 的总正确数是否一致。row[4] 是 GPU 正确数，row[-1] 是 CPU 正确数；这里没有比较逐图预测。
assert all(row[4]==row[-1] for row in table),'CPU and GPU correct counts differ'
print('VERIFIED 24 x 50',flush=True)
