from pathlib import Path
import json, csv, statistics, gc, os
# 限制 OpenMP 线程数，记录更容易重复对照的 CPU 推理时间。
os.environ["OMP_NUM_THREADS"]="1"
from experiment_ids import records, representatives
from predict_demo import BraillePredictor
from export_layers import export
import projector
import tkinter as tk

# results 是历史、候选和复核表的目录；runs 将实验编号映射到训练记录。
results=Path('results')
runs=records(results)
# 先检查标准模型共 24 组，且每组的完整历史正好 50 轮。
assert len(runs)==24 and all(len(row['history'])==50 for row in runs.values())
for i in range(1,13):
    # 同一序号的 E、S 配成一组对照；e、s 分别是两种模型的训练配置。
    e,s=[runs[f'{k}{i:02}']['config'] for k in 'ES']
    # 找出两份配置不一样的键，扣除设计上允许不同的模型、Dropout 和实验描述。
    diff={k for k in e if e[k]!=s[k]}-{'model','dropout','treatment'}
    # 除了第 8、9、12 组允许 weight_decay 不同，其余额外差异会让复核失败。
    assert diff==({'weight_decay'} if i in (8,9,12) else set()) and s['dropout'] is None
# 导出各层数据供演示页面读取；keys 是选出的代表实验编号。
export()
keys=list(representatives(runs).values())
# speed 存各编号的延迟和正确数；table 是最终对比表逐行内容。
speed={}
table=[]
# 固定测试图片的遍历顺序供两种代表模型复用；照片所在文件夹名是真实字母。
samples=sorted(p for p in Path('data/test').rglob('*') if p.suffix.lower()=='.jpg')
assert len(samples)==234
for key in keys:
    # 读取该系列胜出模型记录，检查文件登记的编号与当前代表编号一致。
    win=json.loads((results/f'winner_{key[0]}.json').read_text('utf8'))
    assert win['code']==key
    # m 是已经保存的正式测试指标；engine 是当前加载到 CPU 的推理器。
    m=win['test']
    engine=BraillePredictor(key,device='cpu')
    # 先用五张图预热；预热耗时不加入最终列表。
    for p in samples[:5]:
        engine.predict(p)
    # times 记录测试图逐张用时，correct 记录判断正确的张数。
    times=[]
    correct=0
    for p in samples:
        # v 是单张预测结果；将大写预测字母与真实分类目录名进行比较。
        v=engine.predict(p)
        correct+=int(v['pred_upper']==p.parent.name.upper())
        times.append(v['latency_ms'])
    # 取单张延迟的中位数作为典型值，减少偶发慢帧的影响。
    ms=statistics.median(times)
    speed[key]=dict(ms=ms,correct=correct)
    print(key,'CPU',speed[key],'GPU',m,flush=True)
    # 每行同时保存验证结果、原测试指标、模型参数量以及 CPU 复测指标。
    table.append([key,runs[key]['model'],runs[key]['best_epoch'],win['validation'],m['correct'],m['count'],m['accuracy'],m['precision'],m['recall'],m['f1'],win['parameters'],runs[key]['seconds'],ms,correct])
    # 切换模型前释放当前推理器；gc.collect 请求清理不可达对象。
    del engine
    gc.collect()
# 使用 UTF-8 BOM 写对比 CSV，保留中文表头。
with (results/'最终对比.csv').open('w',encoding='utf-8-sig',newline='') as stream:
    writer=csv.writer(stream)
    writer.writerow('编号 模型 最佳轮 验证准确率 测试正确 测试总数 测试准确率 宏精确率 宏召回率 宏F1 参数量 训练秒数 CPU中位毫秒 CPU正确数'.split())
    writer.writerows(table)
# CPU 结果先写临时文件，再替换正式 speed.json。
(results/'speed.tmp').write_text(json.dumps(speed),'utf8')
(results/'speed.tmp').replace(results/'speed.json')
# 创建并隐藏 Tk 窗口；下方直接切换页面与控件来检查演示程序。
root=tk.Tk()
root.withdraw()
# 把 GUI 弹窗错误转成异常，便于脚本直接报错而不是卡在对话框。
projector.messagebox.showerror=lambda title,msg: (_ for _ in ()).throw(RuntimeError(msg))
# a 是答辩演示程序，先核对它读取的代表模型清单。
a=projector.BrailleDemoApp(root)
assert a.reps==keys
# 遍历两种代表模型，检查切换、详情和混淆矩阵页面。
for key in keys:
    a.switch(0)
    a.choose(key)
    assert a.predictor.exp_name==key
    a.switch(1)
    a.toggle_detail()
    a.switch(2)
    a.toggle_matrix()
a.switch(3)
# 逐个选中实验分组，检查切换不会报错。
for j in range(len(projector.GROUPS)):a.set_group(j)
a.switch(4)
a.switch(5)
a.step(1)
root.destroy()
print('UI OK',keys)
# 比较每个模型在表中的原测试正确数与 CPU 复测正确数；这里只断言总数相等。
assert all(row[4]==row[-1] for row in table),'CPU and GPU correct counts differ'
print('VERIFIED 24 x 50',flush=True)
