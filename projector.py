"""课堂投影界面。按 F1–F6 换页，F11 切换全屏。"""
# argparse 解析命令行开关；csv/json 读取训练导出表；math 用于图表和分页；Tkinter 绘制界面，Pillow 读取和缩放图像。
import argparse
import csv
import json
import math
import tkinter as tk
from tkinter import filedialog, messagebox, font
from pathlib import Path
from PIL import Image, ImageTk
# cfg 提供项目路径；预测模块负责预处理、门槛与推理；实验模块负责找各系列代表。
import config as cfg
from predict_demo import confidence_level, MIN_CONFIDENCE, prepare_input, BraillePredictor, list_available_experiments
from experiment_ids import SERIES, records, representatives

# F4 第一项显示模型对比，其余把 E、S 各分成 01–06 和 07–12；02d 将编号补成两位。
GROUPS = [("模型对比", None)] + [
    (f"{family}{first:02d}–{last:02d}", tuple(f"{family}{i:02d}" for i in range(first, last + 1)))
    for family in SERIES for first, last in ((1, 6), (7, 12))
]

# F1 自选图用专门标记，不把本地文件误标成内置样本。
CUSTOM_DEMO_PLACEHOLDER = "（当前为本地自定义图像）"
# 下标 0–5 对应 F1–F6：图片预测、模型结构、训练曲线、实验对比、项目概览、对照分析。
TITLE = ['图片预测','模型结构','训练曲线','实验对比','项目概览','对照分析']
NAMES = {'alexnet':'AlexNet 标准版',
         'resnet50': 'ResNet50 标准版'}
# RULE 为分隔线颜色，BLUE 为训练/强调蓝，TEAL 为验证/强调青。
RULE='#b7bec6'
BLUE='#164cbb'
TEAL='#007560'

# path 是 CSV 路径；utf-8-sig 兼容 BOM，DictReader 让每行能按列名取值。
def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

# v 是已经归一到 0–1 的比例，保留两位百分小数；空字符串是未记录，不按零显示。
def pct(v):
    return f'{float(v):.2%}' if v!='' else '—'

# 聚合训练日志、验证入选编号、模型文件和逐层数据；启动与命令行检查都走这里。
def load_projector_data():
    # runs 按实验编号存日志；winners 按家族存验证选出的代表；rows 是供界面查询的扁平行。
    runs = records(cfg.RESULTS_DIR)
    winners = representatives(runs)
    rows = {}
    for key, run in runs.items():
        # c 是当前组超参数；test 默认留空，只有代表组读取正式测试指标。key[0] 是系列字母。
        c = run['config']
        test = {}
        if winners[key[0]] == key and (cfg.RESULTS_DIR / f'winner_{key[0]}.json').exists():
            winner = json.loads((cfg.RESULTS_DIR / f'winner_{key[0]}.json').read_text(encoding='utf8'))
            if winner['code'] != key:
                raise ValueError(f'{key} 与验证集选出的编号不一致')
            test = winner['test']
        # 每行汇总该组参数、验证结果和耗时；只有验证集选出的代表组才读入正式测试成绩。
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
    # available 是既有运行记录又有可加载权重的编号；reps 要求代表模型有正式测试数据。
    available = [k for k, _, _ in list_available_experiments() if k in rows]
    reps = [k for k in winners.values() if rows[k]['测试准确率']]
    if not reps or set(available)!=set(rows):
        raise ValueError("请检查权重及训练记录")
    # layers 按系列保存每层数据；核对每组历史轮数、代表组预测明细和报告参数总数。
    layers = json.loads((cfg.RESULTS_DIR / "layers.json").read_text(encoding="utf-8"))
    for key, row in rows.items():
        if len(runs[key]["history"]) != int(row["轮数"]):
            raise ValueError(f"{key} 数据与正式报表不一致")
        if key in reps:
            # 每行是一个测试样本；布尔相等求和得到命中数，以 234 为分母核对准确率，1e-6 容许浮点误差。
            matrix = read_csv(cfg.RESULTS_DIR / f'preds_{key}.csv')
            hits = sum(item['true_label']==item['pred_label'] for item in matrix)
            if len(matrix)!=234 or abs(hits/234-row['测试准确率'])>1e-6:
                raise ValueError(f'{key} 预测明细与测试结果不一致')
        if int(row["可训练参数"]) != layers[key[0]]["trainable_parameters"]:
            raise ValueError(f"{key} 数据与正式报表不一致")
    return runs, rows, available, reps, layers


# 投影程序的状态、键盘、绘图和分类入口都集中于此类；训练与模型计算在其他模块。
class BrailleDemoApp:
    # root 是 Tk 根窗口；设置基础 1280×720 布局和最小尺寸，仅 Windows 可见窗口尝试最大化。
    def __init__(self,root):
        self.root=root
        root.title('英文盲文识别   ·   课堂演示')
        root.geometry('1280x720')
        root.minsize(800,500)
        root.configure(bg='white')
        if root.tk.call('tk','windowingsystem')=='win32' and root.state()!='withdrawn':
            root.state('zoomed')
        # view 是画布；pred_main_label 显示 F1 结果，demo_var 记当前示例标记；files 按目录收集输入样本。
        self.view=tk.Canvas(root,bg='white',highlightthickness=0)
        self.view.pack(fill='both',expand=True)
        self.pred_main_label=tk.Label(self.view,bg='white',fg='black',bd=0)
        self.demo_var=tk.StringVar()
        self.files=sorted(cfg.DEMO_DIR.glob('*.jpg'))
        self.files.extend(sorted((cfg.ROOT_DIR / "ext_test_samples").glob("*.png")))
        # runs 为原训练日志，rows 为显示行，available 为有权重的编号，reps 为各系列代表，layers 为结构数据，speed 为 CPU 复测。
        self.runs, self.rows, self.available, self.reps, self.layers = load_projector_data()
        self.key = self.reps[0]
        self.speed=json.loads((cfg.RESULTS_DIR/'speed.json').read_text(encoding='utf8')) if (cfg.RESULTS_DIR/'speed.json').exists() else {}
        # predictor 缓存已载模型；current_image_path 记当前图，result 记输出；page/group 是当前页面与对比分组。
        self.predictor=None
        self.current_image_path=None
        self.result=None
        self.page=self.group=0
        self.detail=self.mode=self.family=0
        for name,step in [('<Prior>',-1),('<Next>',1)]:
            root.bind(name,lambda e,d=step:self.step(d))
        # full 是全屏状态，pending 是窗口缩放防抖计时，menu/font 缓存分别保留菜单和字体对象。
        self.full=False
        self.pending=None
        self.menu=None
        self.fonts={}
        # s 是统一缩放比例，dx/dy 是居中留白；F1–F6 的 i 对应下标，左右键和翻页键共用 step。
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

    # state 为布尔值；更新窗口全屏属性，然后重新绘制。
    def fullscreen(self,state):
        self.full=state
        self.root.attributes('-fullscreen',state)
        self.draw()

    # event 是尺寸变化事件；取消上一次未执行的计时，55 ms 后重绘，避免拖窗口时频繁绘图。
    def resize(self,event):
        if self.pending:
            self.root.after_cancel(self.pending)
        self.pending=self.root.after(55,self.redraw)

    # 定时器到期后清掉 pending，再按当前尺寸画。
    def redraw(self):
        self.pending=None
        self.draw()

    # x/y 是设计坐标，先乘统一比例再加留白，最后四舍五入为像素。
    def xy(self,x,y):
        return (round(self.dx+x*self.s),round(self.dy+y*self.s))

    # size 是设计字号，bold 标记粗体；以实际像素字号和粗细作缓存键，至少 12 像素。Tk 负字号表示像素单位。
    def face(self,size,bold=False):
        key=(max(12,round(size*self.s)),bold)
        if key not in self.fonts:
            self.fonts[key]=font.Font(root=self.root,family='Microsoft YaHei UI',size=-key[0],weight='bold' if bold else 'normal')
        return self.fonts[key]

    # 绘制 value，anchor 决定对齐点，limit 是宽度上限；cap 先扣掉省略号的实际像素宽，逐字截短至能显示。
    def text(self,x,y,value,size=22,bold=False,anchor='w',limit=None):
        t=str(value)
        f=self.face(size,bold)
        if limit and f.measure(t)>limit*self.s:
            cap=limit*self.s-f.measure('…')
            while t and f.measure(t)>cap:
                t=t[:-1]
            t+='…'
        return self.view.create_text(*self.xy(x,y),text=t,font=f,anchor=anchor,fill='black')

    # x/y 与 u/v 为起终点，color/width/dash 控制颜色、粗细和虚线；线宽随界面缩放且至少一像素。
    def line(self,x,y,u,v,color=RULE,width=1,dash=None):
        self.view.create_line(*self.xy(x,y),*self.xy(u,v),fill=color,width=max(1,round(width*self.s)),dash=dash)

    # x/y/w/h 是点击框位置和尺寸；box 从左上与右下坐标组成，tag 是画布元素编号。
    def hit(self,x,y,w,h):
        box=(*self.xy(x,y),*self.xy(x+w,y+h))
        tag=self.view.create_rectangle(*box,outline='',fill='white')
        return tag

    # 从底层 tag 到最新绘制元素统一绑定同一个回调 fn，确保点击按钮文字也能执行；鼠标进入显示手型。
    def bind(self,tag,fn):
        ids=self.view.find_all()
        for obj in ids[ids.index(tag):]:
            self.view.tag_bind(obj,'<Button-1>',lambda e,f=fn:f())
            self.view.tag_bind(obj,'<Enter>',lambda e:self.view.configure(cursor='hand2'))
            self.view.tag_bind(obj,'<Leave>',lambda e:self.view.configure(cursor=''))

    # 按设计网格画高 46 的按钮，文字居中；active 时加强边框与底部蓝线，点击调用 fn。
    def button(self,x,y,w,title,fn,active=False,size=21):
        tag=self.hit(x,y,w,46)
        self.view.itemconfigure(tag,outline='black' if active else RULE,width=2 if active else 1)
        self.text(x+w/2,y+23,title,size,active,'center',w-10)
        if active:
            self.line(x,y+45,x+w,y+45,BLUE,4)
        self.bind(tag,fn)

    # items 是键与显示名，callback 接收选中的键；anchor 是可选画布定位点。
    def popup(self,items,callback,anchor=None):
        if self.menu:
            self.menu.destroy()
        self.menu=tk.Menu(self.root,tearoff=False,bg='white',fg='black',activebackground='#e6efff',
                          activeforeground='black',font=self.face(20))
        # 每 12 项另起一列；k=key 捕获当轮键，避免所有菜单项最终选到同一项。
        for i,(key,title) in enumerate(items):
            self.menu.add_command(label=title,command=lambda k=key:callback(k),columnbreak=(i > 0 and i % 12 == 0))
        try:
            # 指定 anchor 时换算成屏幕绝对坐标，否则出现在指针处；菜单关闭后释放鼠标捕获。
            if anchor:
                x,y=self.xy(*anchor)
                self.menu.tk_popup(self.view.winfo_rootx()+x,self.view.winfo_rooty()+y)
            else:
                self.menu.tk_popup(self.root.winfo_pointerx(),self.root.winfo_pointery())
        finally:
            self.menu.grab_release()

    # k 是实验编号；先查其模型内部键，再映射成中文显示名。
    def name(self,k):
        return NAMES[self.rows[k]["模型"]]

    # F1/F2 仅选系列代表；其余调用此方法的页面可取完整实验列表。
    def choices(self):
        return self.reps if self.page in (0,1) else list(self.rows)

    # key 是要切换的实验。F1 保留当前图并用新权重重新预测，对应答辩时 E02/S06 同图比较。
    def choose(self,key):
        if not self.rows[key]["测试准确率"]:
            self.mode=0
        self.detail=0
        if self.page==0:
            self.load_and_predict(self.current_image_path,self.demo_var.get()!=CUSTOM_DEMO_PLACEHOLDER,key)
        else:
            self.key=key
            self.draw()

    # page 是 0 起的页面号；切页清除上个视图的详情/矩阵，F1/F2 优先找同模型系列代表，否则用首个。
    def switch(self,page):
        if self.page!=page:
            self.detail=0
        self.mode=0
        self.page=page
        if page in (0,1):
            # 生成器按 reps 顺序返回首个模型类型相同的实验；若 F1 需要换模型，由 choose 重算结果后再画。
            key=next((k for k in self.reps if self.rows[k]['模型']==self.rows[self.key]['模型']), self.reps[0])
            if page==0 and self.predictor.exp_name!=key:
                self.choose(key)
                return
            self.key=key
        self.draw()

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
            # j 是当前内置样本下标；若当前是自选图则为 -1。取模让索引循环，不越界。
            j=self.files.index(self.current_image_path) if self.current_image_path in self.files else -1
            self.load_and_predict(self.files[(j+d)%len(self.files)],True)
        else:
            a=self.choices()
            self.choose(a[(a.index(self.key)+d)%len(a)])

    # F1 的打开图按钮和 Ctrl+O 共用此函数；path 是选中的文件，取消时为空，不改变预测。
    def open_image(self):
        path=filedialog.askopenfilename(title='选择裁好的单个盲文字母',filetypes=[('图片','*.png *.jpg *.jpeg *.bmp *.webp'),('全部','*.*')])
        if path:
            self.load_and_predict(Path(path),False)

    # image_path 是图片路径，is_demo 标记内置示例，key 指定实验（不传则沿用当前组）。
    def load_and_predict(self,image_path,is_demo=False,key=None):
        key=key or self.key
        path=Path(image_path)
        try:
            self.root.configure(cursor='watch')
            # 只有切换权重才新建 engine；界面已统一调用 prepare_input，所以禁用预测器内部重复筛查。
            if not self.predictor or self.predictor.exp_name!=key:
                self.view.delete('all')
                self.text(640,340,f'正在加载 {key}',26,True,'center')
                self.root.update_idletasks()
                engine=BraillePredictor(exp_name=key,screening=False)
            else:
                engine=self.predictor
            # im 是读入文件；frame 统一转 RGB。card 为可选提取卡片，valid 表示是否可继续，未通过就不调用模型。
            with Image.open(path) as im:
                frame=im.convert('RGB')
            # Outlined cells can also pass the generic dot check.
            card, valid = prepare_input(frame)
            res = engine.predict(path,top_k=5,prepared_card=card) if valid else {'is_braille':False}
            # 在结果中标记是否提取了六点卡片；保存模型、原图与结果并切到 F1。
            res['card'] = card is not None
            self.predictor,self.result,self.frame=engine,res,frame
            self.page=0
            self.current_image_path=path
            self.demo_var.set(path.name if is_demo else CUSTOM_DEMO_PLACEHOLDER)
            # 筛查失败、低分拒绝和普通预测是三种不同标题；confidence_level 按最高分划档。
            title = "筛查未通过"
            if res["is_braille"]:
                level = confidence_level(res["confidence"])
                title = "无法可靠识别" if level == "reject" else f"预测结果   {res['pred_upper']}"
            self.pred_main_label.configure(text=title)
        # 启动若没有任何模型则抛原错；后来打开或换模型失败则弹窗。finally 恢复光标。
        except Exception as error:
            if self.predictor is None:
                raise
            messagebox.showerror('加载失败',str(error))
        finally:
            self.root.configure(cursor='')
        self.key=self.predictor.exp_name
        self.draw()

    # 重绘公共导航后按 page 调度六个渲染函数；无预测状态时不绘图。
    def draw(self):
        if self.result is None:
            return
        c=self.view
        c.delete('all')
        c.configure(cursor='')
        # w/h 是实际画布宽高；取宽高缩放较小值保比例，剩余宽高各分一半为两侧/上下留白。
        w,h=c.winfo_width(),c.winfo_height()
        if w<2:
            w,h=1280,720
        self.s=min(w/1280,h/720)
        self.dx,self.dy=(w-1280*self.s)/2,(h-720*self.s)/2
        self.text(32,40,'英文盲文识别',26,True)
        # i 从 0 数起，F 键号需加 1；lambda 默认参数绑定各按钮各自的编号。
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
                # r 为当前实验行，用于显示 F2 结构入口或 F3 的优化器、学习率、批大小和时长。
                r=self.rows[self.key]
                if self.page==1:
                    self.button(412,103,186,'返回结构图' if self.detail else '逐层参数表',self.toggle_detail,True)
                    self.text(617,126,'交叉熵损失    ·    输出 26 类',21)
                else:
                    self.text(409,126,f"{r['优化器']}   LR {r['学习率']}   批大小 {r['批大小']}   {r['轮数']} 轮   {float(r['训练秒数']):.2f} 秒",20)
                self.button(990,103,120,'← 上页' if self.detail else '← 上组',lambda:self.step(-1))
                self.button(1124,103,120,'下页 →' if self.detail else '下组 →',lambda:self.step(1))
        # F1–F6 顺序对应此列表；F2 根据 detail 决定结构图或逐层表；tips 为各页页脚提示。
        [self.prediction,self.layer_table if self.detail else self.structure,self.curves,self.compare,self.overview,self.improvements][self.page]()
        self.line(36,666,1244,666)
        tips=['← → 切换示例    ·    Ctrl + O 打开单字符图片','← → 翻页    ·    尺寸按通道 × 高 × 宽排列' if self.detail else '点击逐层参数表查看卷积、池化与全连接层','← → 切换实验    ·    仅展示实际记录的训练与评估结果','← → 翻页    ·    点击实验行查看训练曲线','F2 网络结构    ·    F4 实验结果    ·    F1 现场预测','← → 切换改进方向    ·    点击实验编号查看训练曲线']
        self.text(36,694,tips[self.page],19)
        self.text(1244,694,'训练 1,092     验证 234     测试 234',19,False,'e')

    # F1：左侧是原图与预处理说明；右侧显示筛查状态、最高分、耗时和候选条。
    def prediction(self):
        r=self.result
        self.line(515,185,515,635)
        self.text(36,195,'输入图像',25,True)
        self.text(478,195,'%d × %d'%self.frame.size,21,False,'e')
        # side 是预览最长边，scale=目标最长边÷原最长边；同一比例缩放宽高。放大用最近邻，缩小用 Lanczos，仅影响显示。
        side=int(325*self.s)
        im=self.frame.copy()
        scale=side/max(im.size)
        im=im.resize(tuple(max(1,int(v*scale)) for v in im.size),Image.Resampling.NEAREST if scale>=1 else Image.Resampling.LANCZOS)
        # 保留 PhotoImage 引用以免 Tk 图片被回收；模型输入不使用这张显示缩放图。
        self.photo=ImageTk.PhotoImage(im,master=self.root)
        self.view.create_image(*self.xy(255,398),image=self.photo)
        self.text(255,594,self.current_image_path.name,20,False,'center',438)
        self.text(255,632,self.predictor.preprocessing,20,False,'center',448)
        self.pred_main_label.configure(font=self.face(42,True))
        self.view.create_window(*self.xy(558,215),window=self.pred_main_label,anchor='w')
        # 规则没通过与低置信度不同：前者不送模型，后者模型已输出但界面隐藏字母。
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
        # j 是候选排名，item 含字母与概率；y 每行加 52，条长 = 473×概率；j=0 用青色强调。
        for j,item in enumerate(r['top_k']):
            y=391+j*52
            self.text(560,y,item['letter_upper'],26,True)
            self.line(609,y,1082,y,'#e4e8eb',16)
            if item['prob']>0.0001:
                self.line(609,y,609+473*item['prob'],y,TEAL if j==0 else BLUE,16)
            self.text(1240,y,format(item['prob'],'.2%'),24,j==0,'e')

    # F2：从当前实验取模型键、输入边长、参数量，选择相应结构说明；每块显示阶段、张量/层和备注。
    def structure(self):
        r=self.rows[self.key]
        m=r['模型']
        small=self.key[0] in 'AR'
        size=r['输入边长']
        hidden=r['隐藏层设置']
        params=int(r['可训练参数'])
        # stages 给 AlexNet 准备结构说明，res 给 ResNet50；前后再拼上输入和 26 类输出。
        stages={
          'alexnet':[('卷积 1–2','11×11 与 5×5','最大池化'),('卷积 3–5','连续 3×3','展平为 9,216 维'),('全连接','4,096 → 4,096','预训练特征')]}
        res=[('浅层卷积','7×7 卷积','最大池化'),('残差阶段','3 / 4 / 6 / 3 块','全局平均池化'),('分类头','2,048 维特征','线性层')]
        blocks=[('输入',size+'×'+size+' RGB','训练集标准化' if small else 'ImageNet 标准化')]+stages.get(m,res)+[('输出','26 个分数','A 至 Z')]
        self.text(36,208,self.name(self.key)+'   /   前向计算',31,True)
        self.text(1243,208,f'可训练参数   {params:,}',25,True,'e')
        # j 是横向列号；title/a/b 分别是标题和两行说明；每列宽 212，起点相隔 249，箭头连接五块。
        for j,(title,a,b) in enumerate(blocks):
            x=36+249*j
            self.view.create_rectangle(*self.xy(x,265),*self.xy(x+212,454),outline='black',width=2)
            self.line(x,265,x+212,265,TEAL if j in (0,4) else BLUE,5)
            self.text(x+106,307,title,25,True,'center')
            self.text(x+106,368,a,21,False,'center',205)
            self.text(x+106,411,b,20,False,'center',205)
            if j<4:
                self.text(x+230,357,'→',26,True,'center')
        # 按模型键绘制两行说明：AlexNet 保留预训练卷积与隐藏层，ResNet50 强调残差相加。
        details={
          'alexnet':('保留官方预训练网络的 5 层卷积与两个 4,096 维隐藏层。','最后的全连接层改为 26 个输出，与英文字母逐一对应。'),
          'resnet50':('四个阶段共 16 个残差块。捷径分支与卷积分支相加后传入下一层。','全局平均池化后，用线性层把 2,048 维特征映射到 26 类。'),
        }
        for j,s in enumerate(details[m]):
            self.text(36,511+49*j,s,23,j==0)
        self.text(36,621,('从零训练' if small else '预训练后微调')+'    /    交叉熵损失    /    推理时使用 Softmax 计算类别概率',22)

    # mode 在 0 和 1 间切换，同一实验切换训练曲线与测试矩阵。
    def toggle_matrix(self):
        self.mode=1-self.mode
        self.draw()

    # F3 的测试详情：读取当前编号逐张测试结果，生成真实标签×预测标签矩阵。
    def matrix(self):
        k=self.key
        r=self.rows[k]
        rows=read_csv(cfg.RESULTS_DIR/f'preds_{k}.csv')
        # 每项为真实标 t、预测标 p 和相对测试图路径 f；counts 初始化 26×26 的相互独立的行。
        pairs=[(v['true_label'],v['pred_label'],v['file']) for v in rows]
        letters='abcdefghijklmnopqrstuvwxyz'
        counts=[[0]*26 for _ in letters]
        errors=[]
        # 行索引是真实标签，列索引是预测标签；每张图给对应格加一；不同的保留为错例。
        for t,p,f in pairs:
            counts[letters.index(t)][letters.index(p)]+=1
            if t!=p:
                errors.append((t,p,f))
        # Share a count scale across both models (nine test images per class).
        palette = ('#f7fbff','#dcecff','#c4dff6','#a4cfee','#7db7df',
                   '#529bcf','#307fbd','#1764ab','#0b4a91','#062f69')
        x0,y0,step = 98,209,17
        # x、y 是标注的位置；value 是字母或张数，color 是文字颜色。
        def label(x,y,value,color='black'):
            self.view.create_text(*self.xy(x,y), text=value, fill=color,
                font=('Arial',-max(9,round(13*self.s)),'bold'))
        self.text(319,171,'预测类别',19,True,'center')
        self.view.create_text(*self.xy(48,430),text='真实类别',angle=90,
                              font=self.face(19,True),fill='black')
        # j 对应真实字母的行号，同时绘制同一字母的列标题；i 对应预测字母的列号。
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
        for n,color in enumerate(palette):
            y=y0+(9-n)*step*26/10
            self.view.create_rectangle(*self.xy(579,y),*self.xy(601,y+step*26/10),
                                       fill=color,outline='#cbd9e8')
            self.text(613,y+step*26/20,n,16,True)
        self.text(672,198,'测试集混淆矩阵',29,True)
        self.button(1040,174,198,'返回曲线',self.toggle_matrix)
        self.text(672,258,'颜色越深，样本越多。空白格表示 0 张。',21)
        self.text(672,307,f"答对 {len(pairs)-len(errors)} / {len(pairs)}    ·    准确率 {pct(r['测试准确率'])}",25,True)
        for i,(title,name) in enumerate([('Precision','测试宏精确率'),('Recall','测试宏召回率'),('F1','测试宏F1')]):
            self.text(672+190*i,365,title,21)
            self.text(672+190*i,404,pct(r[name]),26,True)
        self.line(672,448,1244,448)
        # 最多列出 6 张错例；i%3 控制列、i//3 控制行。点击送 F1 以同系列代表重测。
        if errors:
            self.text(672,487,f'共 {len(errors)} 张错例，点击后用系列代表复测',21,True)
            for i,(t,p,f) in enumerate(errors[:6]):
                self.button(672+186*(i%3),523+59*(i//3),169,f'{t.upper()} → {p.upper()}',
                    lambda f=f:self.load_and_predict(cfg.TEST_DIR/f,False,next(rep for rep in self.reps if rep[0]==k[0])))
        else:
            self.text(672,493,'本次测试全部正确，每个字母 9 张。',23,True)
            self.text(672,544,'增强样本可能相似，实拍识别能力需另行验证。',21)

    # F3：非代表组只有验证记录；代表组有测试数据可打开混淆矩阵，再按 history 画训练/验证曲线。
    def curves(self):
        if self.mode and self.rows[self.key]['测试准确率']:
            self.matrix()
            return
        if self.rows[self.key]['测试准确率']:
            self.button(610,177,205,'混淆矩阵与错例',self.toggle_matrix)
        else:
            self.text(615,200,'本组仅做验证',20)

        k=self.key
        r=self.rows[k]
        data=self.runs[k]['history']
        best=int(r['最佳轮'])
        self.text(36,201,f"最佳验证准确率   {pct(r['验证准确率'])}     ·     第 {best} 轮",28,True)
        # 图例元组是起点、颜色、标签、虚线；蓝色实线训练，青色虚线验证。
        for x,col,t,dash in [(855,BLUE,'训练集',None),(1060,TEAL,'验证集',(9,5))]:
            self.line(x,201,x+50,201,col,4,dash)
            self.text(x+62,201,t,22)
        # idx=0 是准确率图，idx=1 是损失图；keys 给出训练和验证两列，series 按轮次提取数值。
        for idx,(title,keys) in enumerate([('准确率',('train_acc','val_acc')),('交叉熵损失',('train_loss','val_loss'))]):
            left=115+620*idx
            right=left+485
            self.text(left,265,title,25,True)
            series=[[float(t[key]) for t in data] for key in keys]
            # 准确率上限为 1；损失最大值向上凑到 0.4 的倍数且至少 0.4。X 将轮索引铺满 485 像素，Y 用向上增值映射到 253 像素高度。
            top=1 if idx==0 else max(0.4,math.ceil(max(map(max,series))*2.5)*0.4)
            X=lambda i:left+485*i/(len(data)-1)
            Y=lambda v:566-253*v/top
            for j in range(5):
                value=top*j/4
                self.line(left,Y(value),right,Y(value),'#c6cbd0')
                self.text(left-11,Y(value),format(value,'.0%' if idx==0 else '.1f'),19,False,'e')
            # best 是 1 起的正式轮号，数据下标减一。虚线为最佳轮，白圆为该轮的验证曲线值。
            self.line(X(best-1),305,X(best-1),566,'black',2,(3,5))
            # m=0/1 区分训练/验证；points 把 (轮索引, 指标值) 经 X/Y 再经画布缩放变为像素。
            for m,values in enumerate(series):
                points=[self.xy(X(i),Y(v)) for i,v in enumerate(values)]
                self.view.create_line(*points,fill=[BLUE,TEAL][m],width=max(2,4*self.s),dash=(10,5) if m else None)
            x,y=X(best-1),Y(series[1][best-1])
            self.view.create_oval(*self.xy(x-6,y-6),*self.xy(x+6,y+6),fill='white',outline='black',width=3)
            for i in [1]+list(range(5,len(data)+1,5)):
                self.text(X(i-1),591,i,19,False,'center')
            self.text(right+16,593,'轮',18)
        # schedule 将调度键变成人能读的名称；info 汇总激活、正则、平滑和最佳轮验证损失。
        schedule={'cosine':'余弦衰减','step':'阶梯衰减','constant':'恒定'}.get(r['调度'],r['调度'])
        info=[schedule,'激活 '+(r['可调激活'] or 'ReLU'),('Dropout '+r['可调Dropout'] if r['可调Dropout'] else '权重衰减 '+r['权重衰减']), '标签平滑 '+r['标签平滑'],'验证损失 %.4f'%float(data[best-1]['val_loss'])]
        if r['隐藏层设置']:
            info.append('隐藏层 '+r['隐藏层设置'])
        self.text(640,638,'   /   '.join(info),20,False,'center')

    # g 是 F4 分组下标；记录后重绘。
    def set_group(self,g):
        self.group=g
        self.draw()

    # k 是被点击的实验编号；从 F4/F6 转到 F3，matrix=True 直接打开对应测试矩阵。
    def drill(self,k,matrix=False):
        self.key=k
        self.switch(2)
        if matrix:
            self.toggle_matrix()

    # F4 画分组和结果表；默认代表组，选定其他分组则用固定实验编号。
    def compare(self):
        for i,(name,_) in enumerate(GROUPS):
            self.button(36+i*135,103,126,name,lambda i=i:self.set_group(i),self.group==i,18)
        # ids 是当前分组的编号；没有给编号时使用 reps。cols 是各列起始横坐标。
        ids=GROUPS[self.group][1] or self.reps
        cols=[46,119,375,500,610,735,865,985,1090]
        for x,t in zip(cols,['编号','模型 / 实验设置','秒数','最佳轮','验证准确率','测试准确率','Precision','Recall','F1']):
            self.text(x,196,t,18,True)
        self.line(36,225,1244,225,'black',2)
        # i 是显示行号，k 为实验键；r 取数据，tag 为整行点击区，label 根据分组显示模型名或实验设置。
        for i,k in enumerate(code for code in ids if code in self.rows):
            r=self.rows[k]
            y=255+56*i
            tag=self.hit(36,y-26,1120,52)
            label=self.name(k) if self.group==0 else r['实验设置']
            # fields 顺序和 cols 对齐；每列 t 转成需要的显示格式，点击行查看曲线，代表组还可打开矩阵。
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

    # 在 F2 总览图与第一页逐层表之间切换，0 表示总览。
    def toggle_detail(self):
        self.detail=0 if self.detail else 1
        self.draw()

    # 用当前实验 key 的系列字母查询导出的 layers 行。
    def layer_list(self):
        k=self.key
        return self.layers[k[0]]['layers']

    # 详情页从 1 数起；每页 8 行，ceil 求总页数，换成 0 起下标后用模运算循环，再加回一。
    def layer_page(self,d):
        self.detail=1+(self.detail-1+d)%math.ceil(len(self.layer_list())/8)
        self.draw()

    # F2 逐层表：rows 是层顺序，nc/nf 分别数卷积、全连接；其余导出操作是池化。act 是激活显示名。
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
        # start 是本页首层的零基下标；name/a/b/k/stride/pad/channels 分别是操作、输入、输出、核、步长、填充和输出数。
        start=(self.detail-1)*8
        for i,(name,a,b,k,stride,pad,channels) in enumerate(rows[start:start+8]):
            y=285+44*i
            self.line(36,y-22,1244,y-22)
            # 全连接无核、自适应层显示自适应、单个核边长显示 k×k；没有独立输出数时从输出形状取首项。
            kernel='—' if name=='Linear' else '自适应' if k=='auto' else k+'×'+k if k.isdigit() else k
            for x,v in zip(xs,[str(start+i+1),labels.get(name,name),a,b,kernel,stride,pad,str(channels or b.split('x')[0])]):
                self.text(x,y,v.replace('x','×'),21)
        self.text(36,639,'按前向执行顺序列出，含并行分支。卷积输出数为卷积核个数，全连接输出数为神经元个数。',19)

    # F5 项目概览：显示 26 类、两种正式网络、24 个对照实验及训练/验证/测试分工。
    def overview(self):
        self.text(36,132,'基于飞桨的英文盲文点阵图像识别',32,True)
        self.text(1244,132,'26 类    /    2 种网络结构    /    24 组实验',22,True,'e')
        self.text(36,184,'将单个盲文字符的六个点位作为识别线索，用卷积网络提取空间特征，输出概率最高的英文字母。',22)
        self.line(36,222,1244,222,'black',2)
        self.text(36,256,'数据来源   Braille Character Dataset',24,True)
        self.text(1242,256,'原图 28 × 28 RGB    ·    同编号的三种变体放在同一集合',20,False,'e')
        # n 是总张数，count 为每类数量，rate 为占比；j 用于数据卡片列索引。
        for j,(name,n,count,rate) in enumerate([('全部',1560,60,100),('训练集',1092,42,70),('验证集',234,9,15),('测试集',234,9,15)]):
            x=36+j*306
            self.line(x,298,x+270,298,BLUE if j==1 else TEAL,4)
            self.text(x,332,name+'   '+str(rate)+'%',21,True)
            self.text(x,383,f'{n:,} 张',32,True)
            self.text(x+260,383,f'每类 {count} 张',19,False,'e')
        self.text(36,449,'全部类别',22,True)
        # ch 是 A–Z 字母，j 决定一行排列的横坐标。
        for j,ch in enumerate('ABCDEFGHIJKLMNOPQRSTUVWXYZ'):
            self.text(210+j*40,449,ch,23,True,'center')
        self.line(36,490,1244,490,'black',2)
        self.text(36,535,'AlexNet 与 ResNet50 各 12 组，每组 50 轮。9 组对齐共同参数，08、09、12 组分别研究正则化。',22)
        self.text(36,585,'训练在线增强包括印刷点阵、照片染色、轻微几何扰动、光照变化、模糊与噪声。',22)
        self.text(36,635,'验证集用于选权重和系列代表。验证、测试和现场推理使用确定性预处理。',20)

    # i 为 F6 系列选择下标：0 AlexNet，1 ResNet；切换后立即重绘。
    # i 为 F6 模式下标：0 看 E01/S01 基准，1 看验证集选出来的代表组。
    def select_family(self,i):
        self.family=i
        self.draw()

    # F6 把共同配置下的验证表现与两种网络各自代表的测试表现分开，避免拿测试集挑模型。
    def improvements(self):
        for i,name in enumerate(['基准对照','最优模型']):
            self.button(36+272*i,106,250,name,lambda i=i:self.select_family(i),i==self.family)
        # best 表示是否切到最优模型视图；ids 记录这一页要画的实验编号。
        best=self.family==1
        ids=self.reps if best else ['E01','S01']
        self.text(1240,129,f'已完成 {len(self.rows)} / 24 组训练',21,False,'e')
        self.text(36,204,'各系列按验证表现选出的模型' if best else '共同配置下的验证表现',30,True)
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
            lines=[f"{k}   测试正确 {round(self.rows[k]['测试准确率']*234)} / 234     宏 F1  {pct(self.rows[k]['测试宏F1'])}     CPU 单图中位耗时  "+(format(self.speed[k]['ms'],'.2f')+' ms' if k in self.speed else '待测') for k in ids]
            lines+=['样本量有限，单次训练的差异不能证明某种网络普遍更优。','外部图片另经点位筛查和标准化，演示结果不计入测试成绩。']
        else:
            lines=['两组均采用 ImageNet 预训练、224×224 输入、AdamW、学习率 0.0001、批大小 32。','保留网络自身结构。AlexNet 使用 Dropout 0.15，ResNet50 不额外添加 Dropout。','08、09、12 组分别调整 Dropout 和权重衰减，不直接比较正则强度。','05 同时改变优化器和学习率，12 同时改变优化器和正则化。']
        if len(self.reps)<2:lines.insert(0,'ResNet50 尚未完成全部实验，最终测试结果待选模后展示。')
        for i,line in enumerate(lines):
            self.text(36,454+i*45,line,20,i==0,'w',1200)


# 命令入口：--check-data 只验文件与报表并打印汇总；不加开关则创建 Tk 实例并监听事件。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-data", action="store_true", help="检查六页共用数据")
    if parser.parse_args().check_data:
        # 下划线表示跳过不需要的两项；rows/reps/layers 用于打印实验、代表和结构总数。
        _, rows, _, reps, layers = load_projector_data()
        print(f"已加载 {len(rows)} 组训练数据、{len(reps)} 个代表模型、{len(layers)} 种结构")
        return
    # root 是窗口对象，app 持有 GUI 状态；mainloop 等待窗口操作直至退出。
    root=tk.Tk()
    app=BrailleDemoApp(root)
    root.mainloop()

# 直接执行时才启动，导入时只提供函数和类。
if __name__=='__main__':
    main()

