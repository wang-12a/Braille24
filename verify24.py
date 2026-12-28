from pathlib import Path
import json, csv, statistics, gc, os
os.environ["OMP_NUM_THREADS"]="1"
from experiment_ids import records, representatives
from predict_demo import BraillePredictor
from export_layers import export
import projector
import tkinter as tk

results=Path('results')
runs=records(results)
assert len(runs)==24 and all(len(row['history'])==50 for row in runs.values())
for i in range(1,13):
    e,s=[runs[f'{k}{i:02}']['config'] for k in 'ES']
    diff={k for k in e if e[k]!=s[k]}-{'model','dropout','treatment'}
    assert diff==({'weight_decay'} if i in (8,9,12) else set()) and s['dropout'] is None
export()
keys=list(representatives(runs).values())
speed={}
table=[]
samples=sorted(p for p in Path('data/test').rglob('*') if p.suffix.lower()=='.jpg')
assert len(samples)==234
for key in keys:
    win=json.loads((results/f'winner_{key[0]}.json').read_text('utf8'))
    assert win['code']==key
    m=win['test']
    engine=BraillePredictor(key,device='cpu')
    for p in samples[:5]:
        engine.predict(p)
    times=[]
    correct=0
    for p in samples:
        v=engine.predict(p)
        correct+=int(v['pred_upper']==p.parent.name.upper())
        times.append(v['latency_ms'])
    ms=statistics.median(times)
    speed[key]=dict(ms=ms,correct=correct)
    print(key,'CPU',speed[key],'GPU',m,flush=True)
    table.append([key,runs[key]['model'],runs[key]['best_epoch'],win['validation'],m['correct'],m['count'],m['accuracy'],m['precision'],m['recall'],m['f1'],win['parameters'],runs[key]['seconds'],ms,correct])
    del engine
    gc.collect()
with (results/'最终对比.csv').open('w',encoding='utf-8-sig',newline='') as stream:
    writer=csv.writer(stream)
    writer.writerow('编号 模型 最佳轮 验证准确率 测试正确 测试总数 测试准确率 宏精确率 宏召回率 宏F1 参数量 训练秒数 CPU中位毫秒 CPU正确数'.split())
    writer.writerows(table)
(results/'speed.tmp').write_text(json.dumps(speed),'utf8')
(results/'speed.tmp').replace(results/'speed.json')
root=tk.Tk()
root.withdraw()
projector.messagebox.showerror=lambda title,msg: (_ for _ in ()).throw(RuntimeError(msg))
a=projector.BrailleDemoApp(root)
assert a.reps==keys
for key in keys:
    a.switch(0)
    a.choose(key)
    assert a.predictor.exp_name==key
    a.switch(1)
    a.toggle_detail()
    a.switch(2)
    a.toggle_matrix()
a.switch(3)
for j in range(len(projector.GROUPS)):a.set_group(j)
a.switch(4)
a.switch(5)
a.step(1)
root.destroy()
print('UI OK',keys)
assert all(row[4]==row[-1] for row in table),'CPU and GPU correct counts differ'
print('VERIFIED 24 x 50',flush=True)
