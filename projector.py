"""课堂投影界面。按 F1–F6 换页，F11 切换全屏。"""
# `tk` 是界面工具包；`Image` 读图，`ImageTk` 把图片交给 Tk 显示。`csv` 和 `json` 读已有实验结果。
import argparse
import csv
import json
import math
import tkinter as tk
from tkinter import filedialog, messagebox, font
from pathlib import Path
from PIL import Image, ImageTk
# `cfg` 提供数据目录。筛查图片、载入权重和计算预测都在 `predict_demo.py`；这里负责把结果画出来。
import config as cfg
from predict_demo import confidence_level, MIN_CONFIDENCE, prepare_input, BraillePredictor, list_available_experiments
from experiment_ids import SERIES, records, representatives

# `GROUPS` 是 F4 的分组菜单。每项是 (名字, 实验编号列表)；`None` 表示显示各系列代表。`family` 是系列字母，`first/last` 是组内编号范围；`02d` 把 1 写成 01。
GROUPS = [("模型对比", None)] + [
    (f"{family}{first:02d}–{last:02d}", tuple(f"{family}{i:02d}" for i in range(first, last + 1)))
    for family in SERIES for first, last in ((1, 6), (7, 12))
]

# `CUSTOM_DEMO_PLACEHOLDER` 放在示例菜单状态里，表示当前图来自本地，不是用菜单选的示例。
CUSTOM_DEMO_PLACEHOLDER = "（当前为本地自定义图像）"
# `TITLE` 的下标 0–5 对应 F1–F6。`NAMES` 把训练记录里的模型键换成界面显示名。
TITLE = ['图片预测','模型结构','训练曲线','实验对比','项目概览','对照分析']
NAMES = {'alexnet':'AlexNet 标准版',
         'resnet50': 'ResNet50 标准版'}
# `RULE` 是分隔线颜色，`BLUE` 用于训练曲线，`TEAL` 用于验证曲线；页面标题线也会复用这两种颜色。
RULE='#b7bec6'
BLUE='#164cbb'
TEAL='#007560'

# 读 `path` 指向的 CSV，返回一组字典。`f` 是打开的文件，`DictReader` 用表头当字典键。`utf-8-sig` 会跳过文件头的 BOM。
def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

# `v` 是 0 到 1 的比例。返回 `100 × v`，保留两位小数再加百分号；空字符串表示没记录，显示为横线。
def pct(v):
    return f'{float(v):.2%}' if v!='' else '—'

# 读取并核对训练日志、权重、测试明细和分层数据。把这五份数据交给界面；文件对不上时抛错，不画一张可能误导人的表。
def load_projector_data():
    # `runs` 按实验编号存训练日志，`winners` 按系列存验证集选出的编号，`rows` 存界面要显示的每行数据。循环里的 `key` 是编号，`run` 是该组日志。
    runs = records(cfg.RESULTS_DIR)
    winners = representatives(runs)
    rows = {}
    for key, run in runs.items():
        # `c` 是当前组的训练配置。`key[0]` 取系列字母。只有该编号是本系列代表且有正式结果文件，才把 `winner` 里保存的 `test` 指标读入。
        c = run['config']
        test = {}
        if winners[key[0]] == key and (cfg.RESULTS_DIR / f'winner_{key[0]}.json').exists():
            winner = json.loads((cfg.RESULTS_DIR / f'winner_{key[0]}.json').read_text(encoding='utf8'))
            if winner['code'] != key:
                raise ValueError(f'{key} 与验证集选出的编号不一致')
            test = winner['test']
        # 把配置和日志抄成 `rows[key]`。例如 `best_epoch` 是验证表现最好的轮数，`best_val_acc` 是该轮准确率。非代表的测试项留空。输入边长的 A/R 分支留自旧版；本仓库正式编号是 E/S，显示 224。
        rows[key] = {
            '实验':key, '模型':run['model'], '输入边长':'28' if key[0] in 'AR' else '224',
            '轮数':c['epochs'], '最佳轮':run['best_epoch'], '验证准确率':run['best_val_acc'],
            '测试准确率':test.get('accuracy',''), '测试宏精确率':test.get('precision',''),
            '测试宏召回率':test.get('recall',''), '测试宏F1':test.get('f1',''),
            '优化器':c['optimizer'], '学习率':format(c['lr'],'.5g'), '批大小':c['batch_size'],
            '可调Dropout':str(c['dropout']) if c['dropout'] is not None else '',
            '可调激活':{'relu':'ReLU','leaky_relu':'LeakyReLU'}[c['activation']],
            '训练秒数':run['seconds'], '调度':c['scheduler'], '隐藏层设置':'',
            '权重衰减':str(c['weight_decay']), '标签平滑':str(c['label_smoothing']),
            '可训练参数':run['trainable_parameters'], '实验设置':c['treatment'].replace('组合最优','组合配置')}
    # `available` 是同时有权重和训练记录的编号；`k` 是每条权重记录的编号，其余两项不用。`reps` 只保留已经有正式测试准确率的系列代表。
    available = [k for k, _, _ in list_available_experiments() if k in rows]
    reps = [k for k in winners.values() if rows[k]['测试准确率']]
    if not reps or set(available)!=set(rows):
        raise ValueError("请检查权重及训练记录")
    # `layers` 从 layers.json 读网络每层及总参数量。`row` 是当前实验的显示行；历史记录行数要等于训练轮数，参数总量要和同系列结构记录一致。
    layers = json.loads((cfg.RESULTS_DIR / "layers.json").read_text(encoding="utf-8"))
    for key, row in rows.items():
        if len(runs[key]["history"]) != int(row["轮数"]):
            raise ValueError(f"{key} 数据与正式报表不一致")
        if key in reps:
            # `matrix` 是逐图预测 CSV，`item` 是一张图的结果；`hits` 数真实字母等于预测字母的图片。正式测试有 234 张，准确率 = hits / 234；允许 0.000001 的浮点差。
            matrix = read_csv(cfg.RESULTS_DIR / f'preds_{key}.csv')
            hits = sum(item['true_label']==item['pred_label'] for item in matrix)
            if len(matrix)!=234 or abs(hits/234-row['测试准确率'])>1e-6:
                raise ValueError(f'{key} 预测明细与测试结果不一致')
        if int(row["可训练参数"]) != layers[key[0]]["trainable_parameters"]:
            raise ValueError(f"{key} 数据与正式报表不一致")
    return runs, rows, available, reps, layers


# `BrailleDemoApp` 保存投影窗口的状态：当前哪页、哪个实验、哪张图，以及已经加载的模型。页面用原模型和结果文件，不在这里训练。
class BrailleDemoApp:
    # `root` 是调用方给的 Tk 窗口。建立 1280×720 的初始界面；可见的 Windows 窗口尝试最大化。
    def __init__(self,root):
        self.root=root
        root.title('英文盲文识别   ·   课堂演示')
        root.geometry('1280x720')
        root.minsize(800,500)
        root.configure(bg='white')
        if root.tk.call('tk','windowingsystem')=='win32' and root.state()!='withdrawn':
            root.state('zoomed')
        # `view` 是画布，`pred_main_label` 是 F1 的结果标题，`demo_var` 记当前是哪个示例或本地图。`files` 先收内置 JPG，再收外部测试 PNG。
        self.view=tk.Canvas(root,bg='white',highlightthickness=0)
        self.view.pack(fill='both',expand=True)
        self.pred_main_label=tk.Label(self.view,bg='white',fg='black',bd=0)
        self.demo_var=tk.StringVar()
        self.files=sorted(cfg.DEMO_DIR.glob('*.jpg'))
        self.files.extend(sorted((cfg.ROOT_DIR / "ext_test_samples").glob("*.png")))
        # `runs` 是训练日志，`rows` 是表格行，`available` 是可用权重编号，`reps` 是系列代表，`layers` 是分层表。当前模型 `key` 从第一个代表开始；`speed` 没找到测量文件时为空。
        self.runs, self.rows, self.available, self.reps, self.layers = load_projector_data()
        self.key = self.reps[0]
        self.speed=json.loads((cfg.RESULTS_DIR/'speed.json').read_text(encoding='utf8')) if (cfg.RESULTS_DIR/'speed.json').exists() else {}
        # `predictor` 缓存当前推理器，`current_image_path` 记当前图片路径，`result` 记预测结果。`page/group` 是主页和 F4 分组下标；`detail` 是逐层表页号，`mode` 切曲线/矩阵，`family` 切基准/代表。
        self.predictor=None
        self.current_image_path=None
        self.result=None
        self.page=self.group=0
        self.detail=self.mode=self.family=0
        for name,step in [('<Prior>',-1),('<Next>',1)]:
            root.bind(name,lambda e,d=step:self.step(d))
        # `full` 记是否全屏，`pending` 记还没执行的重画计时器，`menu` 记当前弹出菜单，`fonts` 缓存按字号和粗细生成的字体。
        self.full=False
        self.pending=None
        self.menu=None
        self.fonts={}
        # `s` 是缩放倍数，`dx/dy` 是左/上留白。循环里的 `i` 是页下标，F 键用 i + 1；`lambda` 默认参数固定每个键绑定的那一页。
        self.s=1
        self.dx=self.dy=0
        self.view.bind('<Configure>',self.resize)
        for i in range(6):
            root.bind(f'<F{i+1}>',lambda e,i=i:self.switch(i))
        root.bind('<F11>',lambda e:self.fullscreen(not self.full))
        root.bind('<Escape>',lambda e:self.fullscreen(False))
        root.bind('<Left>',lambda e:self.step(-1))
        root.bind('<Right>',lambda e:self.step(1))
        root.bind('<Control-o>',lambda e:self.open_image())
        self.load_and_predict(self.files[0],True)

    # `state` 为真就进入全屏，为假就退出。设置窗口后重画，没有单独返回值。
    def fullscreen(self,state):
        self.full=state
        self.root.attributes('-fullscreen',state)
        self.draw()

    # 窗口尺寸变化会给出 `event`，这里不读它的字段。每次先取消上一个未执行的任务，再等 55 毫秒重画，拖动窗口时不必每次都画。
    def resize(self,event):
        if self.pending:
            self.root.after_cancel(self.pending)
        self.pending=self.root.after(55,self.redraw)

    # 计时器到点后，把 `pending` 清空，再按现在的窗口尺寸重画。
    def redraw(self):
        self.pending=None
        self.draw()

    # 把设计坐标 `x, y` 换成画布像素：(round(dx + x × s), round(dy + y × s))。先缩放，再加留白。
    def xy(self,x,y):
        return (round(self.dx+x*self.s),round(self.dy+y*self.s))

    # 按设计字号 `size` 和 `bold` 粗体开关取字体。像素字号 = max(12, round(size × s))；`key` 用像素字号和粗细查缓存。传负字号给 Tk 表示按像素，不按磅。
    def face(self,size,bold=False):
        key=(max(12,round(size*self.s)),bold)
        if key not in self.fonts:
            self.fonts[key]=font.Font(root=self.root,family='Microsoft YaHei UI',size=-key[0],weight='bold' if bold else 'normal')
        return self.fonts[key]

    # 在设计坐标 `x, y` 画 `value`，返回画布元素编号。`anchor` 指定对齐点，`limit` 是设计宽度上限。`t` 是显示字符串，`f` 是字体。若超宽，留出省略号后逐字从右端删：cap = limit × s − 省略号像素宽。
    def text(self,x,y,value,size=22,bold=False,anchor='w',limit=None):
        t=str(value)
        f=self.face(size,bold)
        if limit and f.measure(t)>limit*self.s:
            cap=limit*self.s-f.measure('…')
            while t and f.measure(t)>cap:
                t=t[:-1]
            t+='…'
        return self.view.create_text(*self.xy(x,y),text=t,font=f,anchor=anchor,fill='black')

    # 从 `(x, y)` 画线到 `(u, v)`。`color` 是颜色，`dash` 是虚线间隔，`width` 是设计线宽；实际线宽 = max(1, round(width × s))。
    def line(self,x,y,u,v,color=RULE,width=1,dash=None):
        self.view.create_line(*self.xy(x,y),*self.xy(u,v),fill=color,width=max(1,round(width*self.s)),dash=dash)

    # 在 `(x, y)` 创建宽 `w` 高 `h` 的白色矩形，返回编号 `tag`。`box` 是两角 `(x, y)`、`(x+w, y+h)` 转成像素之后的坐标。
    def hit(self,x,y,w,h):
        box=(*self.xy(x,y),*self.xy(x+w,y+h))
        tag=self.view.create_rectangle(*box,outline='',fill='white')
        return tag

    # `tag` 是按钮底框编号，`fn` 是点击要执行的函数。`ids` 是当前所有画布对象，`obj` 依次取底框到最新绘制的对象，让框上的字也能点。
    def bind(self,tag,fn):
        ids=self.view.find_all()
        for obj in ids[ids.index(tag):]:
            self.view.tag_bind(obj,'<Button-1>',lambda e,f=fn:f())
            self.view.tag_bind(obj,'<Enter>',lambda e:self.view.configure(cursor='hand2'))
            self.view.tag_bind(obj,'<Leave>',lambda e:self.view.configure(cursor=''))

    # 在 `(x, y)` 画高 46、宽 `w` 的按钮。`title` 是按钮文字，`size` 是字号，`fn` 是点击动作。文字中心是 `(x+w/2, y+23)`；`active` 为真时用黑框和蓝底线标出选中状态。
    def button(self,x,y,w,title,fn,active=False,size=21):
        tag=self.hit(x,y,w,46)
        self.view.itemconfigure(tag,outline='black' if active else RULE,width=2 if active else 1)
        self.text(x+w/2,y+23,title,size,active,'center',w-10)
        if active:
            self.line(x,y+45,x+w,y+45,BLUE,4)
        self.bind(tag,fn)

    # 弹出菜单。`items` 是 (选项键, 显示文字) 的列表；选中后把键交给 `callback`。`anchor` 可指定相对画布的位置。
    def popup(self,items,callback,anchor=None):
        if self.menu:
            self.menu.destroy()
        self.menu=tk.Menu(self.root,tearoff=False,bg='white',fg='black',activebackground='#e6efff',
                          activeforeground='black',font=self.face(20))
        # `i` 是选项下标，`key` 是选项的值，`title` 是菜单文字。下标为 12、24……时另起一列。用 `k=key` 固定这一项的值，避免点哪项都读到循环最后一项。
        for i,(key,title) in enumerate(items):
            self.menu.add_command(label=title,command=lambda k=key:callback(k),columnbreak=(i > 0 and i % 12 == 0))
        try:
            # 有 `anchor` 时，先把它转成画布像素 `x, y`，再加画布在屏幕上的左上角坐标；否则用鼠标位置。退出菜单时释放鼠标捕获。
            if anchor:
                x,y=self.xy(*anchor)
                self.menu.tk_popup(self.view.winfo_rootx()+x,self.view.winfo_rooty()+y)
            else:
                self.menu.tk_popup(self.root.winfo_pointerx(),self.root.winfo_pointery())
        finally:
            self.menu.grab_release()

    # `k` 是实验编号。先从实验行取模型键，再查 `NAMES`，返回界面显示的模型名。
    def name(self,k):
        return NAMES[self.rows[k]["模型"]]

    # 返回模型菜单可选的编号。F1/F2 用各系列代表 `reps`，其余调用页面用全部记录 `rows`。
    def choices(self):
        return self.reps if self.page in (0,1) else list(self.rows)

    # 把当前实验换到 `key`。若在 F1，图片不变，用新权重再预测一次；否则只切编号并重画。新实验没测试成绩就先关矩阵。
    def choose(self,key):
        if not self.rows[key]["测试准确率"]:
            self.mode=0
        self.detail=0
        if self.page==0:
            self.load_and_predict(self.current_image_path,self.demo_var.get()!=CUSTOM_DEMO_PLACEHOLDER,key)
        else:
            self.key=key
            self.draw()

    # 跳到 `page`（从 0 开始）。跨页时清掉分层表页号，进入页面先关掉混淆矩阵。F1/F2 只展示系列代表。
    def switch(self,page):
        if self.page!=page:
            self.detail=0
        self.mode=0
        self.page=page
        if page in (0,1):
            # `k` 逐个取代表编号；`key` 选与当前模型相同类型的代表，找不到就取第一个。F1 如果当前推理器不是这个实验，先走 `choose` 重算当前图。
            key=next((k for k in self.reps if self.rows[k]['模型']==self.rows[self.key]['模型']), self.reps[0])
            if page==0 and self.predictor.exp_name!=key:
                self.choose(key)
                return
            self.key=key
        self.draw()

    # `d` 是方向，−1 往前、1 往后。F2 逐层表翻页，F5 不响应，F6 在两种对照间切换，F4 翻实验分组，F1 换图，其余情况换实验。
    def step(self,d):
        if self.page==1 and self.detail:
            self.layer_page(d)
        elif self.page==4:
            return
        elif self.page==5:
            self.family=1-self.family
            self.draw()
        elif self.page==3:
            self.set_group((self.group+d)%len(GROUPS))
        elif self.page==0:
            # `j` 是当前图在 `files` 里的下标，本地图不在列表时用 −1。新图下标 = (j+d) % 图片数。其他页面的 `a` 是可选实验列表，也是加方向再取模。
            j=self.files.index(self.current_image_path) if self.current_image_path in self.files else -1
            self.load_and_predict(self.files[(j+d)%len(self.files)],True)
        else:
            a=self.choices()
            self.choose(a[(a.index(self.key)+d)%len(a)])

    # 打开文件对话框，让用户选一张裁好的点阵图。`path` 是所选路径：取消时为空，原预测不变；有路径才交给 `load_and_predict`。
    def open_image(self):
        path=filedialog.askopenfilename(title='选择裁好的单个盲文字母',filetypes=[('图片','*.png *.jpg *.jpeg *.bmp *.webp'),('全部','*.*')])
        if path:
            self.load_and_predict(Path(path),False)

    # 读图、先筛查、通过才分类，最后让 F1 显示结果。`image_path` 是路径，`is_demo` 区分示例和本地图，`key` 指实验；省略则沿用当前实验。`path` 把字符串转成统一的路径对象。
    def load_and_predict(self,image_path,is_demo=False,key=None):
        key=key or self.key
        path=Path(image_path)
        try:
            self.root.configure(cursor='watch')
            # `engine` 是这次推理用的模型。权重没换就复用 `predictor`；要换才载入。设置 `screening=False` 是因为界面下面已经单独跑一次筛查。
            if not self.predictor or self.predictor.exp_name!=key:
                self.view.delete('all')
                self.text(640,340,f'正在加载 {key}',26,True,'center')
                self.root.update_idletasks()
                engine=BraillePredictor(exp_name=key,screening=False)
            else:
                engine=self.predictor
            # `im` 是打开的原文件，`frame` 是转成 RGB 后的图。`card` 是筛查时可能提取出的点阵卡，`valid` 决定送不送模型。`res` 是结果字典；通过时保留前 5 个候选。
            with Image.open(path) as im:
                frame=im.convert('RGB')
            # Outlined cells can also pass the generic dot check.
            card, valid = prepare_input(frame)
            res = engine.predict(path,top_k=5,prepared_card=card) if valid else {'is_braille':False}
            # `res['card']` 只记有没有提取出点阵卡。再保存本次模型、结果和 RGB 图，切到 F1。示例显示文件名，本地图用专门标记。
            res['card'] = card is not None
            self.predictor,self.result,self.frame=engine,res,frame
            self.page=0
            self.current_image_path=path
            self.demo_var.set(path.name if is_demo else CUSTOM_DEMO_PLACEHOLDER)
            # 先把 `title` 设为筛查失败。若走过模型，`level` 用最高类别分数分档：低于门槛就不显示字母，其余显示 `pred_upper`。
            title = "筛查未通过"
            if res["is_braille"]:
                level = confidence_level(res["confidence"])
                title = "无法可靠识别" if level == "reject" else f"预测结果   {res['pred_upper']}"
            self.pred_main_label.configure(text=title)
        # `error` 是失败原因。启动时连第一个模型都没载进来，就把错误抛出去；后来换图或模型失败会弹窗。无论成功失败都恢复普通光标。
        except Exception as error:
            if self.predictor is None:
                raise
            messagebox.showerror('加载失败',str(error))
        finally:
            self.root.configure(cursor='')
        self.key=self.predictor.exp_name
        self.draw()

    # 重画当前页。没有任何预测状态就先返回；否则清掉画布，再画共有导航、当前页内容和页脚。
    def draw(self):
        if self.result is None:
            return
        c=self.view
        c.delete('all')
        c.configure(cursor='')
        # `c` 是画布；`w, h` 是像素宽高，未布局时按 1280×720。为保比例取 s = min(w/1280, h/720)；左留白 dx = (w−1280s)/2，上留白 dy = (h−720s)/2。
        w,h=c.winfo_width(),c.winfo_height()
        if w<2:
            w,h=1280,720
        self.s=min(w/1280,h/720)
        self.dx,self.dy=(w-1280*self.s)/2,(h-720*self.s)/2
        self.text(32,40,'英文盲文识别',26,True)
        # `i` 是导航按钮的页下标，`title` 是按钮标题。第 i 个按钮从横坐标 212 + 152i 开始，对应 F(i+1)。
        for i,title in enumerate(TITLE):
            self.button(212+i*152,17,144,f'F{i+1}  {title}',lambda i=i:self.switch(i),self.page==i,20)
        self.button(1128,17,116,'退出全屏' if self.full else 'F11 全屏',lambda:self.fullscreen(not self.full))
        self.line(36,83,1244,83,'black',2)
        if self.page<3:
            self.button(36,103,355,f'{self.key}   {self.name(self.key)}   ▾',
                        lambda:self.popup([(k,k+'   '+self.name(k)) for k in self.choices()],self.choose,(36,150) if self.page in (0,1) else None),True)
            if self.page==0:
                self.button(420,103,176,'打开图片',self.open_image)
                self.button(610,103,190,'选择示例  ▾',lambda:self.popup([(p,p.name) for p in self.files],lambda p:self.load_and_predict(p,True)))
                self.button(814,103,148,'下一张  →',lambda:self.step(1))
                self.button(985,103,259,'切换系列代表',lambda:self.choose(
                    self.reps[(self.reps.index(self.key)+1)%len(self.reps)]))
            else:
                # `r` 是当前实验的显示行。F2 可打开逐层参数表，F3 把优化器、学习率、批大小和时长显示在这里。
                r=self.rows[self.key]
                if self.page==1:
                    self.button(412,103,186,'返回结构图' if self.detail else '逐层参数表',self.toggle_detail,True)
                    self.text(617,126,'交叉熵损失    ·    输出 26 类',21)
                else:
                    self.text(409,126,f"{r['优化器']}   LR {r['学习率']}   批大小 {r['批大小']}   {r['轮数']} 轮   {float(r['训练秒数']):.2f} 秒",20)
                self.button(990,103,120,'← 上页' if self.detail else '← 上组',lambda:self.step(-1))
                self.button(1124,103,120,'下页 →' if self.detail else '下组 →',lambda:self.step(1))
        # 用 `self.page` 下标找到对应的画图函数。F2 还看 `detail`：为 0 画结构图，否则画逐层表。`tips` 是跟各页对应的底部操作提示。
        [self.prediction,self.layer_table if self.detail else self.structure,self.curves,self.compare,self.overview,self.improvements][self.page]()
        self.line(36,666,1244,666)
        tips=['← → 切换示例    ·    Ctrl + O 打开单字符图片','← → 翻页    ·    尺寸按通道 × 高 × 宽排列' if self.detail else '点击逐层参数表查看卷积、池化与全连接层','← → 切换实验    ·    仅展示实际记录的训练与评估结果','← → 翻页    ·    点击实验行查看训练曲线','F2 网络结构    ·    F4 实验结果    ·    F1 现场预测','← → 切换改进方向    ·    点击实验编号查看训练曲线']
        self.text(36,694,tips[self.page],19)
        self.text(1244,694,'训练 1,092     验证 234     测试 234',19,False,'e')

    # 画 F1。左边显示原图预览，右边显示筛查或预测结果。`r` 是当前推理结果。
    def prediction(self):
        r=self.result
        self.line(515,185,515,635)
        self.text(36,195,'输入图像',25,True)
        self.text(478,195,'%d × %d'%self.frame.size,21,False,'e')
        # `side` 是预览最长边像素数，`im` 是原图副本，`scale = side / max(原图宽, 原图高)`；每条边 `v` 乘同一个比例，取整且至少 1 像素。放大用最近邻，缩小用 Lanczos。
        side=int(325*self.s)
        im=self.frame.copy()
        scale=side/max(im.size)
        im=im.resize(tuple(max(1,int(v*scale)) for v in im.size),Image.Resampling.NEAREST if scale>=1 else Image.Resampling.LANCZOS)
        # `self.photo` 留住 Tk 图片对象，避免离开函数后图片被回收。缩放只为了界面显示，推理不读这张预览副本。
        self.photo=ImageTk.PhotoImage(im,master=self.root)
        self.view.create_image(*self.xy(255,398),image=self.photo)
        self.text(255,594,self.current_image_path.name,20,False,'center',438)
        self.text(255,632,self.predictor.preprocessing,20,False,'center',448)
        self.pred_main_label.configure(font=self.face(42,True))
        self.view.create_window(*self.xy(558,215),window=self.pred_main_label,anchor='w')
        # `is_braille` 为假时是筛查就没通过。筛查通过后才看 `level`：`reject` 是模型算了但最高分低于门槛，`review` 则显示字母并提示核对。
        if not r['is_braille']:
            self.line(560,265,1244,265)
            self.text(560,327,'无法确认图中有单个英文盲文字符',29,True)
            self.text(560,390,'请裁剪到一个完整的点阵，或选择另一张图片。',22)
            self.button(560,456,210,'重新选择图片',self.open_image,True)
            return
        level = confidence_level(r['confidence'])
        if level == 'reject':
            self.line(560,265,1244,265)
            self.text(560,327,f"最高置信度低于 {MIN_CONFIDENCE:.0%}，暂不显示字母",28,True)
            self.text(560,390,'请换一张清晰、完整的单字符盲文图片。',22)
            self.button(560,456,210,'重新选择图片',self.open_image,True)
            return
        self.text(1242,217,format(r['confidence'],'.2%'),42,True,'e')
        if level == 'review':
            self.text(1242,274,'置信度较低，请核对',21,True,'e')
        self.text(560,274,f"推理耗时 {r['latency_ms']:.1f} ms      设备 {self.predictor.device}",22)
        self.line(560,304,1244,304)
        self.text(560,339,'候选字母概率',24,True)
        # `j` 是候选顺序，`item` 记该字母和 Softmax 分数。第 j 行在 y = 391 + 52j，分数条长度 = 473 × `prob`；第一名用青色，分数极小时只写百分数。
        for j,item in enumerate(r['top_k']):
            y=391+j*52
            self.text(560,y,item['letter_upper'],26,True)
            self.line(609,y,1082,y,'#e4e8eb',16)
            if item['prob']>0.0001:
                self.line(609,y,609+473*item['prob'],y,TEAL if j==0 else BLUE,16)
            self.text(1240,y,format(item['prob'],'.2%'),24,j==0,'e')

    # 画 F2 的结构总图。`r` 是当前实验行，`m` 是模型键，`size` 是输入边长，`params` 是可训练参数量。`small` 检查旧版 A/R 编号，`hidden` 在本函数没有用到。
    def structure(self):
        r=self.rows[self.key]
        m=r['模型']
        small=self.key[0] in 'AR'
        size=r['输入边长']
        hidden=r['隐藏层设置']
        params=int(r['可训练参数'])
        # `stages` 记 AlexNet 的三段，`res` 记 ResNet50 的三段；`blocks` 再把输入和 26 类输出接在两端。这里只画说明框，前向计算在模型代码里。
        stages={
          'alexnet':[('卷积 1–2','11×11 与 5×5','最大池化'),('卷积 3–5','连续 3×3','展平为 9,216 维'),('全连接','4,096 → 4,096','预训练特征')]}
        res=[('浅层卷积','7×7 卷积','最大池化'),('残差阶段','3 / 4 / 6 / 3 块','全局平均池化'),('分类头','2,048 维特征','线性层')]
        blocks=[('输入',size+'×'+size+' RGB','训练集标准化' if small else 'ImageNet 标准化')]+stages.get(m,res)+[('输出','26 个分数','A 至 Z')]
        self.text(36,208,self.name(self.key)+'   /   前向计算',31,True)
        self.text(1243,208,f'可训练参数   {params:,}',25,True,'e')
        # `j` 是第几个说明框，`title/a/b` 是框内标题和两行文字。左边坐标 x = 36 + 249j，宽 212，文字放在 x+106；前四框画指向下一框的箭头。
        for j,(title,a,b) in enumerate(blocks):
            x=36+249*j
            self.view.create_rectangle(*self.xy(x,265),*self.xy(x+212,454),outline='black',width=2)
            self.line(x,265,x+212,265,TEAL if j in (0,4) else BLUE,5)
            self.text(x+106,307,title,25,True,'center')
            self.text(x+106,368,a,21,False,'center',205)
            self.text(x+106,411,b,20,False,'center',205)
            if j<4:
                self.text(x+230,357,'→',26,True,'center')
        # `details` 按模型键保存额外说明，`s` 是其中一行，`j` 决定上下两行的位置。正式 E/S 两系列都从预训练权重微调。
        details={
          'alexnet':('保留官方预训练网络的 5 层卷积与两个 4,096 维隐藏层。','最后的全连接层改为 26 个输出，与英文字母逐一对应。'),
          'resnet50':('四个阶段共 16 个残差块。捷径分支与卷积分支相加后传入下一层。','全局平均池化后，用线性层把 2,048 维特征映射到 26 类。'),
        }
        for j,s in enumerate(details[m]):
            self.text(36,511+49*j,s,23,j==0)
        self.text(36,621,('从零训练' if small else '预训练后微调')+'    /    交叉熵损失    /    推理时使用 Softmax 计算类别概率',22)

    # F3 在曲线（0）和混淆矩阵（1）之间切换。更新 `mode = 1−mode` 后重画。
    def toggle_matrix(self):
        self.mode=1-self.mode
        self.draw()

    # 画当前实验的混淆矩阵。`k` 是实验号，`r` 是汇总指标，`rows` 是逐张测试结果。
    def matrix(self):
        k=self.key
        r=self.rows[k]
        rows=read_csv(cfg.RESULTS_DIR/f'preds_{k}.csv')
        # `pairs` 把每行 `v` 减成三项：真实标签、预测标签、文件路径。`letters` 决定 A 到 Z 顺序；`counts` 建 26 行、每行 26 个零；`errors` 存错例。
        pairs=[(v['true_label'],v['pred_label'],v['file']) for v in rows]
        letters='abcdefghijklmnopqrstuvwxyz'
        counts=[[0]*26 for _ in letters]
        errors=[]
        # `t` 是真实字母，`p` 是预测字母，`f` 是图路径。一张图就给 counts[真实类下标][预测类下标] 加 1；t ≠ p 时记入错例。
        for t,p,f in pairs:
            counts[letters.index(t)][letters.index(p)]+=1
            if t!=p:
                errors.append((t,p,f))
        # Share a count scale across both models (nine test images per class).
        palette = ('#f7fbff','#dcecff','#c4dff6','#a4cfee','#7db7df',
                   '#529bcf','#307fbd','#1764ab','#0b4a91','#062f69')
        x0,y0,step = 98,209,17
        # 在 `(x, y)` 写字母或样本数 `value`。`color` 是字色，实际字号至少 9 像素；负号告诉 Tk 这个值按像素算。
        def label(x,y,value,color='black'):
            self.view.create_text(*self.xy(x,y), text=value, fill=color,
                font=('Arial',-max(9,round(13*self.s)),'bold'))
        self.text(319,171,'预测类别',19,True,'center')
        self.view.create_text(*self.xy(48,430),text='真实类别',angle=90,
                              font=self.face(19,True),fill='black')
        # `x0, y0` 是矩阵左上角，`step` 是格子边长。`j` 是真实类别行，`i` 是预测类别列，`n` 是格内张数。格的左上角 = (x0+i×step, y0+j×step)；颜色用第 min(n,9) 档。
        for j,letter in enumerate(letters):
            y=y0+j*step
            label(x0+(j+.5)*step,195,letter.upper())
            label(81,y+step/2,letter.upper())
            for i,n in enumerate(counts[j]):
                x=x0+i*step
                self.view.create_rectangle(*self.xy(x,y),*self.xy(x+step,y+step),
                    fill=palette[min(n,9)],outline='#cbd9e8' if not n else 'white')
                if n:
                    label(x+step/2,y+step/2,n,'white' if n>=6 else 'black')
        self.text(598,193,'样本数',17,True,'center')
        # 色标共 10 格。`n` 是张数，`color` 是对应颜色，每格高 = 26 × step / 10，9 张在最上方。
        for n,color in enumerate(palette):
            y=y0+(9-n)*step*26/10
            self.view.create_rectangle(*self.xy(579,y),*self.xy(601,y+step*26/10),
                                       fill=color,outline='#cbd9e8')
            self.text(613,y+step*26/20,n,16,True)
        self.text(672,198,'测试集混淆矩阵',29,True)
        self.button(1040,174,198,'返回曲线',self.toggle_matrix)
        self.text(672,258,'颜色越深，样本越多。空白格表示 0 张。',21)
        # 正确张数 = 所有样本数 − 错例数。准确率和三个宏平均指标直接读汇总记录。`i` 是显示列下标，`title` 是列标题，`name` 是指标键。
        self.text(672,307,f"答对 {len(pairs)-len(errors)} / {len(pairs)}    ·    准确率 {pct(r['测试准确率'])}",25,True)
        for i,(title,name) in enumerate([('Precision','测试宏精确率'),('Recall','测试宏召回率'),('F1','测试宏F1')]):
            self.text(672+190*i,365,title,21)
            self.text(672+190*i,404,pct(r[name]),26,True)
        self.line(672,448,1244,448)
        # 按钮最多放 6 个错例。`i%3` 是列号，`i//3` 是行号。点按钮会把 `f` 对应的测试图送到 F1，用当前系列的代表再测一次。
        if errors:
            self.text(672,487,f'共 {len(errors)} 张错例，点击后用系列代表复测',21,True)
            for i,(t,p,f) in enumerate(errors[:6]):
                self.button(672+186*(i%3),523+59*(i//3),169,f'{t.upper()} → {p.upper()}',
                    lambda f=f:self.load_and_predict(cfg.TEST_DIR/f,False,next(rep for rep in self.reps if rep[0]==k[0])))
        else:
            self.text(672,493,'本次测试全部正确，每个字母 9 张。',23,True)
            self.text(672,544,'增强样本可能相似，实拍识别能力需另行验证。',21)

    # 画 F3。代表实验才有测试明细，所以 `mode` 开启且该实验有测试成绩时才改画矩阵；其余情况用训练日志画两幅曲线。
    def curves(self):
        if self.mode and self.rows[self.key]['测试准确率']:
            self.matrix()
            return
        if self.rows[self.key]['测试准确率']:
            self.button(610,177,205,'混淆矩阵与错例',self.toggle_matrix)
        else:
            self.text(615,200,'本组仅做验证',20)

        # `k` 是当前实验号，`r` 是汇总行，`data` 是每轮日志，`best` 是验证选中的轮号（从 1 开始）。
        k=self.key
        r=self.rows[k]
        data=self.runs[k]['history']
        best=int(r['最佳轮'])
        self.text(36,201,f"最佳验证准确率   {pct(r['验证准确率'])}     ·     第 {best} 轮",28,True)
        # 每项图例是 `(起点 x, 颜色 col, 文字 t, 虚线样式 dash)`。蓝实线画训练，青虚线画验证。
        for x,col,t,dash in [(855,BLUE,'训练集',None),(1060,TEAL,'验证集',(9,5))]:
            self.line(x,201,x+50,201,col,4,dash)
            self.text(x+62,201,t,22)
        # `idx=0` 画准确率，`idx=1` 画交叉熵损失。`keys` 是训练和验证的日志字段；`series` 分别按轮收集两组数。`left/right` 定义 485 宽的绘图区。
        for idx,(title,keys) in enumerate([('准确率',('train_acc','val_acc')),('交叉熵损失',('train_loss','val_loss'))]):
            left=115+620*idx
            right=left+485
            self.text(left,265,title,25,True)
            series=[[float(t[key]) for t in data] for key in keys]
            # `top` 是 y 轴上限：准确率固定为 1；损失把最大读数向上凑到 0.4 的倍数，至少 0.4。轮下标 `i` 映射为 X(i) = left + 485i/(总轮数−1)；指标 `v` 映射为 Y(v) = 566−253v/top，因为屏幕向下是正方向。
            top=1 if idx==0 else max(0.4,math.ceil(max(map(max,series))*2.5)*0.4)
            X=lambda i:left+485*i/(len(data)-1)
            Y=lambda v:566-253*v/top
            # `j` 数 0 到 4。第 j 根横向网格线对应 value = top × j / 4；准确率轴显示百分比，损失轴显示小数。
            for j in range(5):
                value=top*j/4
                self.line(left,Y(value),right,Y(value),'#c6cbd0')
                self.text(left-11,Y(value),format(value,'.0%' if idx==0 else '.1f'),19,False,'e')
            # `best` 是从 1 开始的轮号，找数组和横坐标时都用 best−1。竖虚线画在最佳轮，圆圈标记该轮的验证指标。
            self.line(X(best-1),305,X(best-1),566,'black',2,(3,5))
            # `m=0` 是训练，`m=1` 是验证；`values` 是该曲线每轮指标，`points` 把 (轮下标 i, 指标 v) 经 X/Y 和窗口缩放换成实际像素。
            for m,values in enumerate(series):
                points=[self.xy(X(i),Y(v)) for i,v in enumerate(values)]
                self.view.create_line(*points,fill=[BLUE,TEAL][m],width=max(2,4*self.s),dash=(10,5) if m else None)
            x,y=X(best-1),Y(series[1][best-1])
            self.view.create_oval(*self.xy(x-6,y-6),*self.xy(x+6,y+6),fill='white',outline='black',width=3)
            for i in [1]+list(range(5,len(data)+1,5)):
                self.text(X(i-1),591,i,19,False,'center')
            self.text(right+16,593,'轮',18)
        # `schedule` 把日志里的学习率调度键换成中文。`info` 是底部说明，包含激活、Dropout 或权重衰减、标签平滑，以及最佳轮的验证损失。
        schedule={'cosine':'余弦衰减','step':'阶梯衰减','constant':'恒定'}.get(r['调度'],r['调度'])
        info=[schedule,'激活 '+(r['可调激活'] or 'ReLU'),('Dropout '+r['可调Dropout'] if r['可调Dropout'] else '权重衰减 '+r['权重衰减']), '标签平滑 '+r['标签平滑'],'验证损失 %.4f'%float(data[best-1]['val_loss'])]
        if r['隐藏层设置']:
            info.append('隐藏层 '+r['隐藏层设置'])
        self.text(640,638,'   /   '.join(info),20,False,'center')

    # `g` 是 F4 新选的分组下标。记住它，重画表。
    def set_group(self,g):
        self.group=g
        self.draw()

    # 从 F4/F6 点进 F3。`k` 是实验号；点的是矩阵按钮时 `matrix=True`，切页后再打开矩阵。
    def drill(self,k,matrix=False):
        self.key=k
        self.switch(2)
        if matrix:
            self.toggle_matrix()

    # 画 F4 上方的分组按钮和下方对照表。循环里 `i` 是分组下标，`name` 是按钮文字，`_` 表示暂时不用编号列表。
    def compare(self):
        for i,(name,_) in enumerate(GROUPS):
            self.button(36+i*135,103,126,name,lambda i=i:self.set_group(i),self.group==i,18)
        # `ids` 是当前组要显示的实验号；默认组没有编号列表，就用 `reps`。`cols` 记录各列的左边坐标；`x/t` 是列位置和标题。
        ids=GROUPS[self.group][1] or self.reps
        cols=[46,119,375,500,610,735,865,985,1090]
        for x,t in zip(cols,['编号','模型 / 实验设置','秒数','最佳轮','验证准确率','测试准确率','Precision','Recall','F1']):
            self.text(x,196,t,18,True)
        self.line(36,225,1244,225,'black',2)
        # `i` 是行下标，`k` 是实验号，`r` 是该组的显示数据。行中心 y = 255 + 56i。`tag` 是整行点击框，`label` 在默认页显示网络名，在分组页显示实验设置。
        for i,k in enumerate(code for code in ids if code in self.rows):
            r=self.rows[k]
            y=255+56*i
            tag=self.hit(36,y-26,1120,52)
            label=self.name(k) if self.group==0 else r['实验设置']
            # `fields` 按 `cols` 的顺序放单元格内容，`f` 依次是需要转成百分比的指标键。`x/t` 是这一格的位置和值。点整行看曲线，系列代表另有矩阵按钮。
            fields=[k,label,format(float(r['训练秒数']),'.2f'),r['最佳轮']]+[
                pct(r[f]) for f in ('验证准确率','测试准确率','测试宏精确率','测试宏召回率','测试宏F1')]
            for x,t in zip(cols,fields):
                self.text(x,y,t,19,k==self.key or x==735)
            self.line(36,y+28,1244,y+28)
            self.bind(tag,lambda k=k:self.drill(k))
            if k in self.reps:
                self.button(1156,y-23,88,'矩阵',lambda k=k:self.drill(k,True),size=16)
        if len(self.reps)<2:
            self.text(36,586,f'已完成 {len(self.rows)}/24 组。训练期间重新打开程序可更新记录。',18,True)
        self.text(36,620,'点击行查看曲线。每系列按验证准确率、验证损失选出代表，测试指标只展示代表组。',20)

    # F2 结构图和逐层表互切。`detail=0` 画总图；切进逐层表时从第 1 页开始。
    def toggle_detail(self):
        self.detail=0 if self.detail else 1
        self.draw()

    # `k` 是当前实验号。用首字母查同系列的逐层记录，返回层列表。
    def layer_list(self):
        k=self.key
        return self.layers[k[0]]['layers']

    # 逐层表每页 8 层，`d` 为翻页方向。总页数 = ceil(层数/8)；新页 = 1 + ((当前页−1+d) % 总页数)。先转零基下标取模，再加回 1。
    def layer_page(self,d):
        self.detail=1+(self.detail-1+d)%math.ceil(len(self.layer_list())/8)
        self.draw()

    # 画 F2 逐层表。`rows` 是导出的层记录，`nc` 数卷积，`nf` 数线性层，池化数 = 总层数−nc−nf；`act` 是本实验的激活名称。
    def layer_table(self):
        rows=self.layer_list()
        nc=sum(t[0]=='Conv2D' for t in rows)
        nf=sum(t[0]=='Linear' for t in rows)
        act=self.rows[self.key]['可调激活'] or 'ReLU'
        self.text(36,190,f'卷积 {nc} 层    池化 {len(rows)-nc-nf} 层    全连接 {nf} 层    ·    激活 {act}',24,True)
        self.text(1240,190,f'第 {self.detail} / {math.ceil(len(rows)/8)} 页',22,True,'e')
        xs=[43,113,325,530,732,893,1025,1136]
        for x,t in zip(xs,['序号','操作','输入','输出','核大小','步长','填充','输出数']):
            self.text(x,240,t,21,True)
        labels={'Conv2D':'卷积','Linear':'全连接','AvgPool2D':'平均池化','AdaptiveAvgPool2D':'自适应平均池化','MaxPool2D':'最大池化'}
        # `start = (页号−1) × 8`，查当前页最多 8 行。每行 `name` 是操作，`a/b` 是输入/输出形状，`k` 是卷积核栏记录，`stride` 是步长，`pad` 是填充，`channels` 是输出数。
        start=(self.detail-1)*8
        for i,(name,a,b,k,stride,pad,channels) in enumerate(rows[start:start+8]):
            y=285+44*i
            self.line(36,y-22,1244,y-22)
            # `kernel` 整理核大小的显示：全连接没有核，`auto` 显示自适应，单个核边长写成 k×k。输出数未单列时取 `b` 中第一项。
            kernel='—' if name=='Linear' else '自适应' if k=='auto' else k+'×'+k if k.isdigit() else k
            for x,v in zip(xs,[str(start+i+1),labels.get(name,name),a,b,kernel,stride,pad,str(channels or b.split('x')[0])]):
                self.text(x,y,v.replace('x','×'),21)
        self.text(36,639,'按前向执行顺序列出，含并行分支。卷积输出数为卷积核个数，全连接输出数为神经元个数。',19)

    # 画 F5 项目概览，展示样本分割、类别和实验安排。数字直接写在画面里，不是在本函数重新统计数据集。
    def overview(self):
        self.text(36,132,'基于飞桨的英文盲文点阵图像识别',32,True)
        self.text(1244,132,'26 类    /    2 种网络结构    /    24 组实验',22,True,'e')
        self.text(36,184,'将单个盲文字符的六个点位作为识别线索，用卷积网络提取空间特征，输出概率最高的英文字母。',22)
        self.line(36,222,1244,222,'black',2)
        self.text(36,256,'数据来源   Braille Character Dataset',24,True)
        self.text(1242,256,'原图 28 × 28 RGB    ·    同编号的三种变体放在同一集合',20,False,'e')
        # `name` 是集合名，`n` 是总张数，`count` 是每类张数，`rate` 是百分比。每组都满足 n = 26×count；第 `j` 张卡从 x = 36 + 306j 开始。
        for j,(name,n,count,rate) in enumerate([('全部',1560,60,100),('训练集',1092,42,70),('验证集',234,9,15),('测试集',234,9,15)]):
            x=36+j*306
            self.line(x,298,x+270,298,BLUE if j==1 else TEAL,4)
            self.text(x,332,name+'   '+str(rate)+'%',21,True)
            self.text(x,383,f'{n:,} 张',32,True)
            self.text(x+260,383,f'每类 {count} 张',19,False,'e')
        self.text(36,449,'全部类别',22,True)
        # `ch` 是字母，`j` 是它在 A–Z 里的下标；每向右一个字母走 40 个设计单位。
        for j,ch in enumerate('ABCDEFGHIJKLMNOPQRSTUVWXYZ'):
            self.text(210+j*40,449,ch,23,True,'center')
        self.line(36,490,1244,490,'black',2)
        self.text(36,535,'AlexNet 与 ResNet50 各 12 组，每组 50 轮。9 组对齐共同参数，08、09、12 组分别研究正则化。',22)
        self.text(36,585,'训练在线增强包括印刷点阵、照片染色、轻微几何扰动、光照变化、模糊与噪声。',22)
        self.text(36,635,'验证集用于选权重和系列代表。验证、测试和现场推理使用确定性预处理。',20)

    # 把 F6 的选择设成 `i`，然后重画。0 对应 E01/S01 基准，1 对应验证集选出来的系列代表。
    def select_family(self,i):
        self.family=i
        self.draw()

    # 画 F6：基准页对照共同配置下的验证成绩；代表页展示各系列入选模型的正式测试和 CPU 单图速度。
    def improvements(self):
        for i,name in enumerate(['基准对照','最优模型']):
            self.button(36+272*i,106,250,name,lambda i=i:self.select_family(i),i==self.family)
        # `best` 为真时看系列代表，`ids` 取 `reps`；否则只看 E01 和 S01。表格最后一列也随之换成测试准确率或验证损失。
        best=self.family==1
        ids=self.reps if best else ['E01','S01']
        self.text(1240,129,f'已完成 {len(self.rows)} / 24 组训练',21,False,'e')
        self.text(36,204,'各系列按验证表现选出的模型' if best else '共同配置下的验证表现',30,True)
        # `cols` 存列坐标；`x/v` 是位置和显示值。`i` 是比较表行号，`k` 是实验号，`r` 是该组数据；没有记录的编号略过。
        cols=[36,185,432,645,828,1036]
        for x,v in zip(cols,['编号','网络','参数量','最佳轮','验证准确率','测试准确率' if best else '验证损失']):
            self.text(x,267,v,21,True)
        for i,k in enumerate(ids):
            if k not in self.rows:continue
            r=self.rows[k]
            for x,v in zip(cols,[k,self.name(k),format(r['可训练参数'],','),str(r['最佳轮']),pct(r['验证准确率']),pct(r['测试准确率']) if best else format(self.runs[k]['best_val_loss'],'.5f')]):
                self.text(x,321+i*60,v,21,True)
        self.line(36,422,1244,422)
        if best:
            # 代表页用 round(准确率 × 234) 还原正确张数，再显示宏 F1 和记录里的 CPU 单图中位耗时；`lines` 收集底部说明。
            lines=[f"{k}   测试正确 {round(self.rows[k]['测试准确率']*234)} / 234     宏 F1  {pct(self.rows[k]['测试宏F1'])}     CPU 单图中位耗时  "+(format(self.speed[k]['ms'],'.2f')+' ms' if k in self.speed else '待测') for k in ids]
            lines+=['样本量有限，单次训练的差异不能证明某种网络普遍更优。','外部图片另经点位筛查和标准化，演示结果不计入测试成绩。']
        else:
            lines=['两组均采用 ImageNet 预训练、224×224 输入、AdamW、学习率 0.0001、批大小 32。','保留网络自身结构。AlexNet 使用 Dropout 0.15，ResNet50 不额外添加 Dropout。','08、09、12 组分别调整 Dropout 和权重衰减，不直接比较正则强度。','05 同时改变优化器和学习率，12 同时改变优化器和正则化。']
        if len(self.reps)<2:lines.insert(0,'ResNet50 尚未完成全部实验，最终测试结果待选模后展示。')
        for i,line in enumerate(lines):
            self.text(36,454+i*45,line,20,i==0,'w',1200)


# 命令行入口。带 `--check-data` 只读文件、核对报表并打印数量，不打开界面；不带开关才启动投影窗口。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-data", action="store_true", help="检查六页共用数据")
    if parser.parse_args().check_data:
        # `rows` 用来数实验，`reps` 用来数系列代表，`layers` 用来数结构；两个 `_` 是这一分支不用的日志和权重列表。
        _, rows, _, reps, layers = load_projector_data()
        print(f"已加载 {len(rows)} 组训练数据、{len(reps)} 个代表模型、{len(layers)} 种结构")
        return
    # `root` 是 Tk 根窗口；`app` 在这个窗口里创建界面。`mainloop` 等待键盘、鼠标和窗口事件，关窗后才结束。
    root=tk.Tk()
    app=BrailleDemoApp(root)
    root.mainloop()

# 直接运行 `projector.py` 时进入 `main()`；被 `gui_demo.py` 导入时不会再打开一个窗口。
if __name__=='__main__':
    main()

