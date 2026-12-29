"""单张盲文图像推理接口与命令行演示脚本，供答辩及 GUI 复用。输入筛查默认关闭（screening=False）。"""

# argparse 解析命令行；json 读写实验记录；time 计时；Path 拼接目录和文件名。
import argparse
import json
import time
from pathlib import Path

# NumPy 负责数组计算；Paddle 加载网络并推理；PIL 读图，SciPy 负责二值图连通域等操作。
import numpy as np
import paddle
from PIL import Image
from scipy import ndimage

# cfg 提供类别、路径和尺寸；其余模块提供训练同款变换、网络构造、实验协议与各系列代表。
import config as cfg
from dataset import build_transforms
from models import build_model
from experiment_ids import PROTOCOL, records, representatives


# 枚举推理可用实验：models_dir 保存权重和元数据，results_dir 保存正式实验记录。
def list_available_experiments(models_dir=cfg.MODELS_DIR, results_dir=cfg.RESULTS_DIR):
    """扫描已保存最优权重和元信息的实验，按验证集表现排序（最优在前）。"""
    # items 的元素是（实验编号、元数据、权重路径）；formal 是按实验编号索引的正式记录。
    items = []
    formal = records(results_dir)
    # meta_path 是元数据文件；由文件名去掉 _meta 得到编号，再拼出对应的最优权重文件名。
    for meta_path in sorted(Path(models_dir).glob("*_meta.json")):
        exp_name = meta_path.stem.replace("_meta", "")
        weights_path = Path(models_dir) / f"{exp_name}_best.pdparams"
        if not weights_path.is_file():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        # 正式记录存在时，跳过未列入记录或协议不匹配的旧实验。
        if formal and (exp_name not in formal or meta.get("protocol") != PROTOCOL):
            continue
        # hist_path 指向训练历史；若有记录，hist 的测试准确率合入展示元数据。
        hist_path = Path(results_dir) / f"history_{exp_name}.json"
        if hist_path.is_file():
            hist = json.loads(hist_path.read_text(encoding="utf-8"))
            meta["test_acc"] = hist.get("test_acc")
        items.append((exp_name, meta, weights_path))
    # 先按验证准确率降序、并列再按负验证损失降序（即损失升序）；缺失值排后。
    items.sort(key=lambda x: (x[1].get("best_val_acc", -1.0), -x[1].get("best_val_loss", 1e9)), reverse=True)
    return items


# model 是已构建的网络，model_name 用来匹配分类头命名；挂钩读取分类层输入而非输出。
def _classifier_head_layer(model, model_name):
    """定位三种 CNN 末尾分类头层，便于统一挂钩提取倒数第二层表示特征。"""
    name = model_name.lower()
    if name == "alexnet":
        return model._fc8
    return model.fc


# rgb_image 是输入图；裁出前景后补成正方形，避免拉伸圆点。
def _center_crop_foreground(rgb_image):
    """标准前景居中裁剪：仅对外部非 28×28 图像去除多余白边与表格边框线，保持原始像素并居中补方。"""
    # w、h 为原始宽高；数据集原图或过小图不裁。
    w, h = rgb_image.size
    if (w, h) == (28, 28) or w < 16 or h < 16:
        return rgb_image

    # arr 为 H×W×3 数组；gray 是 RGB 均值，chroma 是单像素最亮和最暗通道之差。
    arr = np.asarray(rgb_image, dtype=np.float32)
    gray = arr.mean(axis=2)
    chroma = np.ptp(arr, axis=2)
    # bg 用灰度第 90 百分位估计亮背景；比背景暗 15 或通道跨度超 35 的像素判前景 fg。
    bg = float(np.percentile(gray, 90))
    fg = ((bg - gray) > 15.0) | (chroma > 35.0)

    # 忽略贯穿整行的水平表格线与贯穿整列的垂直表格线
    # 两个布尔数组分别标记前景占比超过 65% 的行和列；has_lines 表示是否发现此类长边框。
    row_lines = fg.mean(axis=1) > 0.65
    col_lines = fg.mean(axis=0) > 0.65
    has_lines = bool(row_lines.any() or col_lines.any())
    # clean 是独立掩码；删除长线及膨胀后的一像素邻域，不修改原始 RGB。
    clean = fg.copy()
    if row_lines.any():
        clean[ndimage.binary_dilation(row_lines, iterations=1), :] = False
    if col_lines.any():
        clean[:, ndimage.binary_dilation(col_lines, iterations=1)] = False

    # labels 是八邻域的连通域编号图，num 为数量；没有连通域就保留原图。
    labels, num = ndimage.label(clean, structure=np.ones((3, 3)))
    if num == 0:
        return rgb_image

    # min_area 是噪声阈值（至少 6 像素或图面积的 0.2%）；boxes 收集候选点框。
    min_area = max(6, int(h * w * 0.002))
    boxes = []
    # idx 对应连通域编号；sl 为（行切片、列切片）。宽高由切片终点减起点得到。
    for idx, sl in enumerate(ndimage.find_objects(labels), 1):
        if sl is None:
            continue
        ys, xs = sl
        bh, bw = ys.stop - ys.start, xs.stop - xs.start
        # 宽或高超过画面对应维度 75% 的区域不像一个点，跳过。
        if bw > 0.75 * w or bh > 0.75 * h:
            continue
        # area 只数当前编号的像素；touches_edge 检查四侧是否在边缘一像素内。
        area = int((labels[sl] == idx).sum())
        if area < min_area:
            continue
        touches_edge = ys.start <= 1 or xs.start <= 1 or ys.stop >= h - 1 or xs.stop >= w - 1
        # 点框依次存左右上下边界（左、上、右、下）、贴边标志、面积、长宽比（总不小于 1）。
        boxes.append((xs.start, ys.start, xs.stop, ys.stop, touches_edge, area, max(bw / bh, bh / bw)))

    if not boxes:
        return rgb_image

    # interior 是不贴边的候选；有足够内部候选才舍弃贴边区域。
    interior = [b for b in boxes if not b[4]]
    if len(interior) >= 2:
        boxes = interior

    # 过滤掉面积过小或细长条状的孤立噪声/表头残片，避免拉偏主体外接框
    if len(boxes) >= 3:
        # med_area 用中位数抗离群；只留不太小且长宽比不超过 1.75 的区域，至少留两个才采用。
        med_area = float(np.median([b[5] for b in boxes]))
        filtered = [b for b in boxes if b[5] >= 0.35 * med_area and b[6] <= 1.75]
        if len(filtered) >= 2:
            boxes = filtered

    # non_square 标记明显非方形；有边线、非方形或至少四个候选才裁切。
    non_square = max(w / h, h / w) > 1.20
    if not (has_lines or non_square or len(boxes) >= 4):
        return rgb_image

    # x0/y0 是合并框左上，x1/y1 是右下开区间；bw/bh 是合并框尺寸。
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes)
    y1 = max(b[3] for b in boxes)
    bw, bh = x1 - x0, y1 - y0
    if bw < 6 or bh < 6:
        return rgb_image

    # 用背景中值颜色填充成正方形并保留适当留白，保持 2×3 盲文点阵长宽比例不变形
    # bg_mask 为前景的反集；bg_rgb 在背景像素上逐通道取中值，否则填白。
    bg_mask = ~fg
    if bg_mask.any():
        bg_rgb = tuple(int(round(v)) for v in np.median(arr[bg_mask], axis=0))
    else:
        bg_rgb = (255, 255, 255)

    # crop 保留原始内容；side 为长边，pad 每侧留 16% 且至少 2 像素；ox、oy 是居中偏移。
    crop = rgb_image.crop((x0, y0, x1, y1))
    side = max(bw, bh)
    pad = max(2, int(round(side * 0.16)))
    canvas_size = side + 2 * pad
    canvas = Image.new("RGB", (canvas_size, canvas_size), bg_rgb)
    ox = (canvas_size - bw) // 2
    oy = (canvas_size - bh) // 2
    canvas.paste(crop, (ox, oy))
    return canvas


# grid 是三行两列活动点格；转置后按列扫描布尔值，生成左列 1–3、右列 4–6 的点位串。
def _english_cell(grid):
    # Validate point positions only. The network still predicts the letter.
    positions = ''.join(str(i+1) for i, value in enumerate(grid.T.flat) if value)
    # 点位串仅判断是否属于 26 个字母的合法组合，不把对应字母直接作为模型结果。
    return positions in '1 12 14 145 15 124 1245 125 24 245 13 123 134 1345 135 1234 12345 1235 234 2345 136 1236 2456 1346 13456 1356'.split()


# active 表示哪些点有效；不合法就返回 None，合法则重画一张标准 RGB 卡片。
def _render_cell(active):
    from PIL import ImageDraw
    if not _english_cell(active):
        return None
    out = Image.new('RGB',(120,160),'white')
    draw = ImageDraw.Draw(out)
    # i/j 是行列；x/y 是中心像素坐标，步长 50，半径 14；有效黑点、无效浅灰点。
    for i,j in np.ndindex(3,2):
        x,y = 35+50*j,30+50*i
        draw.ellipse((x-14,y-14,x+14,y+14),fill='black' if active[i,j] else '#cccccc')
    return out


# 大小编码路径：检测同为黑色、但有效点明显比占位点更大的六点卡片。
def _size_cell(sample):
    # Some charts mark inactive positions with smaller black dots.
    gray = sample.convert('L')
    # 背景第 90 百分位至少 180；亮底上用 128 二值化，dots 是检测到的中心和估计直径。
    if np.percentile(np.asarray(gray), 90) < 180:
        return None
    dots = _dot_components(gray.point(lambda v: 0 if v < 128 else 255).convert('RGB'))
    if len(dots) != 6:
        return None
    # 先按 y 分成三行，每行两个点按 x 排列；转置后分别得到 x、y、直径 d 的 3×2 矩阵。
    ordered = sorted(dots, key=lambda t: t[1])
    grid = np.array([sorted(ordered[i:i+2]) for i in (0, 2, 4)])
    x, y, d = grid.transpose(2, 0, 1)
    # sizes 将直径升序排列；相邻直径比最大的位置切成小点 low 和大点 high。
    sizes = np.sort(d.ravel())
    cut = 1 + np.argmax(sizes[1:] / sizes[:-1])
    low, high = sizes[:cut], sizes[cut:]
    # 大小两簇之间至少差 1.55 倍，且各簇内部尺寸不能过于分散。
    if high[0] < 1.55 * low[-1] or low[-1] > 1.4 * low[0] or high[-1] > 1.3 * high[0]:
        return None
    # gaps 汇总横向和纵向间距，pitch 取中位；排除跨度异常和相对格距过大/过小的点。
    gaps = np.r_[np.diff(x,axis=1).ravel(), np.diff(y,axis=0).ravel()]
    pitch = np.median(gaps)
    if gaps.min() < .75*pitch or gaps.max() > 1.3*pitch or not .3*pitch <= high[-1] <= 1.07*pitch:
        return None
    # ptp 是最大减最小；同列横坐标及同行纵坐标变化不能超过标准间距的 18%。
    if np.ptp(x,axis=0).max() > .18*pitch or np.ptp(y,axis=1).max() > .18*pitch:
        return None
    # 圆心还必须足够黑；最后以最小的大点直径作活动点阈值，把点阵交给重绘。
    if any(gray.getpixel((round(cx),round(cy))) >= 128 for cx,cy,_ in dots):
        return None
    return _render_cell(d >= high[0])


def _clean_dark_cell(image):
    # Retry only rejected images. A dark dot must be dark in all RGB channels.
    # sample 约束在 256×256 内，w/h 是缩略图宽高；滤掉太小或比例离谱的图。
    sample = image.convert('RGB')
    sample.thumbnail((256,256), Image.Resampling.LANCZOS)
    w,h = sample.size
    if min(w,h)<36 or not .45 <= w/h <= 1.5:
        return None
    # rgb 是缩略图数组；mask 要求最大通道都小于 120（即三个通道全暗）。
    rgb = np.asarray(sample)
    mask = rgb.max(axis=2)<120
    # mask.mean 是暗像素占比；太少或太多时不可靠。labels/n 为暗区域标签和总数。
    if not .008 < mask.mean() < .32:
        return None
    labels,n = ndimage.label(mask)
    if n>30:
        return None
    # boxes 收集面积至少 5 像素或总面积 0.065% 的区域外接框，忽略小噪点。
    boxes = [b for i,b in enumerate(ndimage.find_objects(labels),1)
             if (labels[b]==i).sum()>=max(5,mask.size*.00065)]
    if len(boxes)==7:
        # One isolated side annotation may sit beyond the six dot positions.
        # ordered 按横坐标排区域；side 正反各试一次，检查最左或最右的 y/x 标注框。
        ordered = sorted(boxes,key=lambda b:b[1].start)
        for side in (ordered,ordered[::-1]):
            y,x = side[0]
            # 标注框不能过宽过高，而且必须位于其余点阵的水平范围之外。
            if x.stop-x.start > w*.23 or y.stop-y.start > h*.35:
                continue
            rest = side[1:]
            if x.stop>min(b[1].start for b in rest) and x.start<max(b[1].stop for b in rest):
                continue
            # clean 复制暗点掩码并清掉标注框；转成黑白图后重新走六点大小校验。
            clean = mask.copy()
            clean[y,x] = False
            cell = _size_cell(Image.fromarray(np.where(clean,0,255).astype('uint8')).convert('RGB'))
            if cell is not None:
                return cell
    # Require dark dots spanning both columns and all three rows on colored charts.
    # 彩底路径要求 3–5 个暗区域，并至少 2% 像素的 RGB 通道极差超过 60。
    if 3<=len(boxes)<=5 and (np.ptp(rgb,axis=2)>60).mean()>.02:
        # clean 是隔离颜色后的纯黑白图；点数和有效连通域数必须一致，还要能排成单格。
        clean = Image.fromarray(np.where(mask,0,255).astype('uint8')).convert('RGB')
        dots = _dot_components(clean)
        if len(dots)!=len(boxes) or not _has_braille_grid(dots):
            return None
        # active 表示 3×2 点位；i/j 用相对位置映射到行列，再与对应格中心比对容差 0.12，禁止重叠。
        active = np.zeros((3,2),dtype=bool)
        for x,y,d in dots:
            i,j=int(3*y/h),int(2*x/w)
            if abs(x/w-(j+.5)/2)>.12 or abs(y/h-(i+.5)/3)>.12 or active[i,j]:
                return None
            active[i,j]=True
        # 要求左右两列、上下三行都至少占一点，否则不在该彩底补救范围。
        if active.any(0).all() and active.any(1).all():
            return _render_cell(active)
    return None


def _outlined_grid(image):
    """Retry a rejected diagram only when all six circular slots are visible."""
    gray = image.convert("L")
    gray.thumbnail((512, 512))
    a = np.asarray(gray)
    h, w = a.shape
    if min(w, h) < 36 or not .4 <= w/h <= 1.4:
        return None
    labels, count = ndimage.label(a < 218, np.ones((3, 3)))
    if count > 120:
        return None
    marks = []
    for i, (ys, xs) in enumerate(ndimage.find_objects(labels), 1):
        dy, dx = ys.stop-ys.start, xs.stop-xs.start
        if min(dx, dy) < max(6, .08*min(w,h)) or max(dx, dy) > .42*min(w,h):
            continue
        blob = labels[ys, xs] == i
        fill = ndimage.binary_fill_holes(blob).mean()
        if not (.75 <= dx/dy <= 1.33 and .56 <= fill <= .93):
            continue
        center = a[ys,xs][dy//3:dy-dy//3, dx//3:dx-dx//3]
        marks.append((xs.start+dx/2, ys.start+dy/2, (dx+dy)/2, np.median(center)))
    if len(marks) != 6:
        return None
    grid = np.array(sorted(marks, key=lambda m:m[1])).reshape(3,2,4)
    grid = np.array([row[row[:,0].argsort()] for row in grid])
    x,y,d,tone = grid.transpose(2,0,1)
    pitch = np.r_[x[:,1]-x[:,0], np.diff(y,axis=0).ravel()]
    if (d.max() > 1.4*d.min() or pitch.min() < 1.05*d.max()
            or pitch.max() > 1.6*pitch.min()
            or np.ptp(x,axis=0).max() > .3*d.min()
            or np.ptp(y,axis=1).max() > .3*d.min()):
        return None
    if not np.all((tone < 110) | (tone > 190)):
        return None
    return _render_cell(tone < 110)


# GUI 的点阵入口，返回（可选的规范卡片、是否接受）；这是筛查，不是 CNN 分类。
def prepare_input(image):
    card, valid = _prepare_standard(image)
    if valid or image.size == (28,28):
        return card,valid
    card = _clean_dark_cell(image)
    if card is None:
        card = _outlined_grid(image)
    return card,card is not None


# 常规路径：数据集原图保留原像素；外图优先检查空心占位卡，再检查大小和普通实心排列。
def _prepare_standard(image):
    if image.size == (28,28):
        return None, _visual_braille_check(image)['ok']
    card = extract_card(image)
    if card is not None:
        return card, True
    # A complete plain cell has no placeholder dots. Preserve margins.
    # sample 是保留边距的缩略图副本；w/h 控制输入比例；sized 是大小路径的可能输出。
    sample = image.copy()
    sample.thumbnail((256,256), Image.Resampling.LANCZOS)
    w,h = sample.size
    sized = _size_cell(sample) if .45 <= w/h <= 1.35 else None
    if sized is not None:
        return sized, True
    # dots 是圆形区域；网格或图幅不符就拒绝。active 保存归位后的活动点。
    dots = _dot_components(sample)
    if not _has_braille_grid(dots) or not .45 <= w/h <= 1.35:
        return None, False
    active = np.zeros((3,2),dtype=bool)
    if len(dots)==6:
        # 六点同格时，ordered 按 y 分行；colors 逐点采样 RGB，ink 用 255 减最小通道衡量墨色。
        ordered = sorted(dots,key=lambda t:t[1])
        colors = np.array([[sample.getpixel((round(x),round(y))) for x,y,d in sorted(ordered[i:i+2])] for i in (0,2,4)],dtype=float)
        ink = 255-colors.min(axis=2)
        # 最暗与最浅差不到 45 时无法区分占位；两端平均作阈值重画。
        if np.ptp(ink)<45:
            return None,False
        card = _render_cell(ink>(ink.min()+ink.max())/2)
        return card,card is not None
    # x/y/d 分别是圆心和直径；u/v 是像素中心归一化坐标。
    for x,y,d in dots:
        u,v = (x+.5)/w,(y+.5)/h
        # 点必须远离行列分界，直径占图宽 6%–48%，以免把边界噪点归错格。
        # 中心需远离行列分界，直径须占图宽 6%–48%，避免把边界杂点归入某格。
        if abs(u-.5)<.09 or abs(v-1/3)<.045 or abs(v-2/3)<.045 or not .06<=d/w<=.48:
            return None,False
        # 归一化位置乘行列数并截断为 i/j；同格重复点直接拒绝。
        i,j=int(v*3),int(u*2)
        if active[i,j]:
            return None,False
        active[i,j]=True
    card = _render_cell(active)
    return card,card is not None


# 空心占位识别：寻找相近直径的六个圆，凭圆心区域是否填满区分实心与空心。
def extract_card(image):
    """Locate one 2 by 3 grid with outlined placeholders, ignoring headers."""
    from PIL import ImageDraw
    # a 是灰度缩略图像素；level 乘亮背景第 90 百分位，依次尝试三套暗度阈值。
    sample = image.convert('L')
    sample.thumbnail((480,480))
    a = np.asarray(sample)
    if min(a.shape)<36:
        return None
    for level in (.48,.63,.35):
        mask = a < np.percentile(a,90)*level
        # labels/n 是连通域编号与总数；dots 收集候选圆心、直径和是否实心。
        labels,n = ndimage.label(mask)
        dots = []
        for idx,box in enumerate(ndimage.find_objects(labels),1):
            # box 拆出 y/x 切片；h/w 是区域高宽，过滤小点及长条。
            y,x = box
            h,w = y.stop-y.start,x.stop-x.start
            if min(h,w)<max(5,min(a.shape)*.075) or not .77<w/h<1.3:
                continue
            # part 只包含该编号像素；填孔后占框比例须介于 59% 和 91%，剔除稀碎区域和实心方块。
            part = labels[box]==idx
            if not .59<ndimage.binary_fill_holes(part).mean()<.91:
                continue
            # core 是包围框中间约三分之一的填充率；只有接近空或满的圆心才入列。
            core = part[h//3:(2*h+2)//3,w//3:(2*w+2)//3].mean()
            if core<.15 or core>.85:
                dots.append((x.start+w/2,y.start+h/2,(h+w)/2,core>.85))
        if not 6<=len(dots)<=8:
            continue
        # 候选 6–8 个；offset 滑过 y 排序后连续六点的组合，尝试忽略少量标题干扰。
        for offset in range(len(dots)-5):
            group = sorted(dots,key=lambda d:d[1])[offset:offset+6]
            # rows 将连续两点归一行并按 x 排列；grid 形状是 3×2×4，d 是平均直径。
            rows = [sorted(group[i:i+2]) for i in (0,2,4)]
            grid = np.array(rows)
            d = grid[:,:,2].mean()
            # 直径极差、同列 x 极差、同行 y 极差相对平均直径不能太大。
            if np.ptp(grid[:,:,2])>.29*d or np.ptp(grid[:,:,0],axis=0).max()>.18*d or np.ptp(grid[:,:,1],axis=1).max()>.18*d:
                continue
            # gaps 拼接横纵点距，约束在 0.96–2.6 倍直径，实心点数须是 1–5，再验证英文点位。
            gaps = np.r_[np.diff(grid[:,:,0],axis=1).flatten(),np.diff(grid[:,:,1],axis=0).flatten()]
            if gaps.min()<.96*d or gaps.max()>2.6*d or not 1<=grid[:,:,3].sum()<=5:
                continue
            return _render_cell(grid[:,:,3])
    return None

# 从 RGB 宽松找圆形斑点；返回列表，每个元素为（中心 x、中心 y、估计直径）。
def _dot_components(rgb_image):
    """Find round marks against a light background after a bounded resize."""
    # sample 限制计算尺寸；gray 是通道均值，chroma 是通道极差；background 用灰度高分位估计。
    sample = rgb_image.copy()
    sample.thumbnail((256, 256), Image.Resampling.LANCZOS)
    arr = np.asarray(sample, dtype=np.float32)
    gray = arr.mean(axis=2)
    chroma = np.ptp(arr, axis=2)
    background = float(np.percentile(gray, 90))
    # 灰度比背景低超过 20 或颜色跨度超过 45 的像素是前景；八邻域连接，对角相接也归一块。
    mask = ((background - gray) > 20) | (chroma > 45)
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3)))
    dots = []
    # index 是区域标签；box 的两个切片给出高宽，region/area 是属于此块的掩码和像素数。
    for index, box in enumerate(ndimage.find_objects(labels), 1):
        ys, xs = box
        height, width = ys.stop - ys.start, xs.stop - xs.start
        region = labels[box] == index
        area = int(region.sum())
        if area < max(4, gray.size * 0.0008):
            continue
        # fill = 点面积 ÷ 外接矩形面积；明显非圆区域使整张图判定失败。
        fill = area / (height * width)
        if not (0.65 <= width / height <= 1.55 and 0.53 <= fill <= 0.94):
            return []
        # 中心取首末像素平均（stop 不含在切片内）；宽高的平均值近似直径。
        dots.append((
            (xs.start + xs.stop - 1) / 2,
            (ys.start + ys.stop - 1) / 2,
            (width + height) / 2,
        ))
    return dots


# values 是某轴上的中心坐标，tolerance 是合并公差；groups 用近邻值维护各列或行。
def _axis_positions(values, tolerance):
    """Group the measured dot centers into columns or rows."""
    groups = []
    for value in sorted(values):
        # 新坐标离最后一组均值太远就新建组；返回各组坐标均值。
        if not groups or value - np.mean(groups[-1]) > tolerance:
            groups.append([])
        groups[-1].append(value)
    return np.array([np.mean(group) for group in groups])


# 判断尺寸和点距像不像一个单字格；不是判定具体字母。
def _has_braille_grid(dots):
    """Check that visible marks fit a single cell for optional screening."""
    if not 1 <= len(dots) <= 6:
        return False
    # diameters 存直径，diameter 取中位；最大/最小大于 1.45 就拒绝。
    x, y, diameters = np.asarray(dots).T
    diameter = np.median(diameters)
    if diameters.max() > 1.45 * diameters.min():
        return False
    # 把坐标按约三分之一点宽合成行列；最多二列三行。
    columns = _axis_positions(x, 0.32 * diameter)
    rows = _axis_positions(y, 0.32 * diameter)
    if len(columns) > 2 or len(rows) > 3:
        return False
    # 两列间距除以典型直径后须在 1.15–4；gaps 是行间距的无量纲比值。
    if len(columns) == 2 and not 1.15 <= np.diff(columns)[0] / diameter <= 4:
        return False
    gaps = np.diff(rows) / diameter
    if np.any((gaps < 1.15) | (gaps > 6)):
        return False
    # 三行还须近似等距；最大的行距不得超过最小的 1.3 倍且不超过四个直径。
    if len(rows) == 3 and (gaps.max() > 1.3 * gaps.min() or gaps.max() > 4):
        return False
    # occupied 用最近的行列组合做集合；数量等于点数才没有两点撞到同一格。
    occupied = {
        (int(np.argmin(abs(columns - cx))), int(np.argmin(abs(rows - cy))))
        for cx, cy in zip(x, y)
    }
    return len(occupied) == len(dots)


# 可选的视觉筛查：综合几何点阵与原尺寸数据图的墨色复杂度。
def _visual_braille_check(rgb_image):
    """Screen for dot structure while allowing saturated ink and high contrast."""
    # native_size 表示 28×28 数据集原图；structured 表示严格圆点网格通过。
    native_size = rgb_image.size == (28, 28)
    structured = _has_braille_grid(_dot_components(rgb_image))
    # 统一尺寸算亮度均值 gray、色度极差 chroma 和灰度标准差 gray_std。
    arr = np.asarray(rgb_image.resize(cfg.IMAGE_SIZE, Image.Resampling.BILINEAR), dtype=np.float32)
    gray = arr.mean(axis=2)
    chroma = np.ptp(arr, axis=2)
    gray_std = float(gray.std())
    # bg 为高分位背景估计；ink 标出暗色或高饱和区域；dark_frac 是前景像素比例，w/h 仍为原图。
    bg = float(np.percentile(gray, 90))
    ink = (gray < bg - 20) | (chroma > 45)
    dark_frac = float(ink.mean())
    w, h = rgb_image.size

    # reasons 记录失败理由；对正常检测不到点阵的图，仅原尺寸照片可尝试宽容规则。
    reasons = []
    if not structured:
        # Dataset photos can have textured backgrounds, shifted or clipped dots.
        # Allow those native images if they still have sparse, low-complexity ink.
        # dense_edges 从两个轴统计一行或一列的黑白跳变是否频密；粗纹理原图允许但不能过度复杂。
        dense_edges = any(
            np.mean(np.count_nonzero(np.diff(ink, axis=axis), axis=axis) > 12) > 0.05
            for axis in (0, 1)
        )
        # native_gray 保留原像素；gray_tones 计算非纯黑且暗于背景的灰度像素比例。
        native_gray = np.asarray(rgb_image.convert("L"))
        gray_tones = np.mean((native_gray > 15) & (native_gray < bg - 10))
        # plausible_native 需要原尺寸、墨色占比合理、存在一定灰阶且没有大量密集边缘。
        plausible_native = (
            native_size and 0.01 <= dark_frac <= 0.40 and gray_tones >= 0.03 and not dense_edges
        )
        if not plausible_native:
            reasons.append("未检测到单个盲文字符的圆形点阵，请裁剪到单字")

    # 返回校验与辅助诊断；aspect_ratio 取宽高比与其倒数较大者，所以横竖的拉伸程度可直接比较。
    return {
        "ok": not reasons,
        "structured": structured,
        "reasons": reasons,
        "rgb_spread": float(chroma.mean()),
        "gray_std": gray_std,
        "dark_frac": dark_frac,
        "aspect_ratio": max(w / h, h / w),
    }


# 推理封装，负责选设备、找权重、建网络并提供单图接口；可选筛查默认关闭。
class BraillePredictor:
    """封装权重加载、特征空间 OOD 分布外检测、预处理与单张推理计时。"""

    # exp_name 是实验编号或最佳别名；models_dir/results_dir 分别指权重和结果；device 可指定运行设备。
    def __init__(self, exp_name=None, models_dir=cfg.MODELS_DIR, results_dir=cfg.RESULTS_DIR, device=None, screening=False):
        self.screening = screening
        # 未指定时同时检查 Paddle CUDA 编译支持和设备数量，满足才使用 gpu:0。
        if device is None:
            gpu = paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0
            device = "gpu:0" if gpu else "cpu"
        paddle.set_device(device)
        self.device = paddle.device.get_device()
        # models_dir 统一为 Path；transform 默认与标准模型验证/测试一致。
        self.models_dir = Path(models_dir)
        self.transform = build_transforms(training=False)

        # available 中每项为编号、元数据、权重路径；空列表时明确报错而不静默用随机权重。
        available = list_available_experiments(self.models_dir, results_dir)
        if not available:
            raise FileNotFoundError(f"{self.models_dir} 中未找到已保存的 *_best.pdparams 模型权重")

        # 未指定就选排序第一；以 _best 结尾的别名从正式协议的实验中解析到各系列代表。
        if exp_name is None:
            chosen = available[0]
        else:
            if exp_name.lower().endswith("_best"):
                family = exp_name[0].upper()
                rep = representatives({code: meta for code, meta, _ in available
                                       if meta.get("protocol") == PROTOCOL})
                exp_name = rep.get(family, exp_name)
            # matches 按准确编号找真实条目；chosen 是最终匹配三元组。
            matches = [item for item in available if item[0] == exp_name]
            if not matches:
                raise FileNotFoundError(f"未找到实验 {exp_name} 的权重文件")
            chosen = matches[0]

        # 保存权重元数据与类别索引表；conf 是此实验模型配置。
        self.exp_name, self.meta, self.weights_path = chosen
        conf = self.meta["config"]
        self.class_names = tuple(self.meta.get("class_names", cfg.CLASS_NAMES))

        # 推理时无需下载 ImageNet 预训练底座（pretrained=False），随后直接加载本地最优权重。
        # 两种标准模型均用 224×224 RGB；从训练配置恢复网络形状，再加载选定实验权重。
        self.preprocessing = "224×224 RGB + ImageNet 标准化"
        self.model = build_model(
            conf["model"],
            num_classes=self.meta.get("num_classes", cfg.NUM_CLASSES),
            pretrained=False,
            activation=conf.get("activation", "relu"),
            dropout=(None if conf["model"] == "alexnet" and self.meta.get("protocol") != PROTOCOL
                     else conf.get("dropout")),
            hidden_dim=conf.get("hidden_dim", 256),
        )
        # set_state_dict 装入权重；eval 关闭训练专用的随机行为并使用 BN 的运行统计。
        self.model.set_state_dict(paddle.load(str(self.weights_path)))
        self.model.eval()

        # 挂钩记录分类头输入向量，用于后续计算特征空间余弦相似度（OOD 检测）。
        # _feat_buffer 每次只保留对应前向的分类头输入；head 是最后分类层。
        self._feat_buffer = []
        head = _classifier_head_layer(self.model, conf["model"])
        # 后钩子的三个参数依次是层、输入、输出；取 inputs[0] 的第一个样本特征。
        self._hook_handle = head.register_forward_post_hook(
            lambda _layer, inputs, _output: self._feat_buffer.append(inputs[0].numpy()[0])
        )
        # ood_calib 仅为开启独立筛查的使用方式加载；GUI 的 prepare_input 不等于此 OOD 检查。
        self.ood_calib = self._load_or_build_ood_calib() if screening else None

    # no_grad 禁用梯度跟踪，推理不训练。
    @paddle.no_grad()
    def _forward_with_feature(self, rgb_image):
        # 清旧特征后居中裁图、执行变换；unsqueeze(0) 加单图批次维度。
        self._feat_buffer.clear()
        prepared = _center_crop_foreground(rgb_image)
        tensor = self.transform(prepared).unsqueeze(0)
        # logits 是首张图各类别的未归一化分数；feat 是同一次前向挂钩捕获的特征。
        logits = self.model(tensor).numpy()[0]
        feat = self._feat_buffer[0]
        return feat, logits

    def _load_or_build_ood_calib(self):
        """使用验证集首次标定该模型的各类特征质心与阈值，并缓存到 models/<exp>_ood_calib.json。"""
        # calib_path 是模型专属 JSON 缓存；读回时 centroids 转回浮点数组以便矩阵乘法。
        calib_path = self.models_dir / f"{self.exp_name}_ood_calib.json"
        if calib_path.is_file():
            data = json.loads(calib_path.read_text(encoding="utf-8"))
            data["centroids"] = np.asarray(data["centroids"], dtype=np.float32)
            return data

        # 无验证目录或缺任一字母目录就不建缓存。
        if not cfg.VAL_DIR.is_dir():
            return None

        # class_vecs 按类别装特征；val_samples 存（类别下标 idx，路径 p）。
        class_vecs = [[] for _ in range(len(self.class_names))]
        val_samples = []
        for idx, letter in enumerate(self.class_names):
            folder = cfg.VAL_DIR / letter
            if not folder.is_dir():
                return None
            for p in sorted(folder.glob("*.jpg")):
                val_samples.append((idx, p))
        if not val_samples:
            return None

        # 三份列表分别存单位化特征、特征 L2 范数、各图最高原始分数。
        all_feats, all_norms, all_max_logits = [], [], []
        for idx, p in val_samples:
            with Image.open(p) as img:
                feat, logits = self._forward_with_feature(img.convert("RGB"))
            # L2 范数是分量平方和开根号；除以范数得单位向量，极小正数防止除零。
            norm = float(np.linalg.norm(feat))
            class_vecs[idx].append(feat / (norm + 1e-12))
            all_feats.append((idx, feat / (norm + 1e-12)))
            all_norms.append(norm)
            all_max_logits.append(float(logits.max()))

        # 对每类单位特征求平均形成质心，再按行 L2 归一化；矩阵乘积即对各类别的余弦相似度。
        centroids = np.stack([np.mean(vecs, axis=0) for vecs in class_vecs]).astype(np.float32)
        centroids /= np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-12
        val_sims = [float((centroids @ unit_f).max()) for _, unit_f in all_feats]

        # 验证集中最弱的最佳相似度减 0.04（最低 0.50）作下限；范数和最高 logit 用验证最大值乘 1.40 作上限。
        calib = {
            "exp_name": self.exp_name,
            "min_val_cos_sim": min(val_sims),
            "cos_sim_threshold": max(0.50, min(val_sims) - 0.04),
            "max_val_feat_norm": max(all_norms),
            "feat_norm_limit": max(all_norms) * 1.40,
            "max_val_logit": max(all_max_logits),
            "logit_limit": max(all_max_logits) * 1.40,
            "centroids": centroids.tolist(),
        }
        # 磁盘写普通列表以支持 JSON；内存还原数组供后续计算。
        calib_path.write_text(json.dumps(calib, ensure_ascii=False, indent=2), encoding="utf-8")
        calib["centroids"] = centroids
        return calib

    # 单图推理入口：image_path 为图片路径，top_k 为候选数；prepared_card 可由 GUI 提供规范点阵。
    @paddle.no_grad()
    def predict(self, image_path, top_k=5, *, prepared_card=None):
        """执行单张盲文识别，并联合视觉结构+深度特征判定是否为有效盲文图像。"""
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"图像不存在：{path}")

        # t0 从读图前开始；路径读出 RGB；有规范卡片则用它作模型输入。
        t0 = time.perf_counter()
        with Image.open(path) as img:
            rgb = img.convert("RGB")

        if prepared_card is not None:
            rgb = prepared_card
        # vis 仅在本预测器启用独立筛查时计算；feat/logits 分别是特征和分类原始分数。
        vis = _visual_braille_check(rgb) if self.screening else {"reasons": []}
        feat, logits = self._forward_with_feature(rgb)
        # 稳定 Softmax：所有 logits 先减共同最大值，再逐类取指数除以总和；不改变排序并避免指数溢出。
        shifted = logits - logits.max()
        probs = np.exp(shifted) / np.exp(shifted).sum()
        # elapsed_ms 把从读图开始到 Softmax 完成的秒数乘 1000，不包括模型加载及最终展示。
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # feat_norm/max_logit 用于异常检测；cos_sim 未计算时为 None；reasons 汇集拒绝原因。
        feat_norm = float(np.linalg.norm(feat))
        max_logit = float(logits.max())
        cos_sim = None
        reasons = list(vis["reasons"])

        # ?????????????????????
        # 仅当打开筛查、拥有验证校准且圆点结构不明确时，再比余弦相似度、特征范数和最高 logit。
        if self.screening and self.ood_calib is not None and not vis["structured"]:
            unit_f = feat / (feat_norm + 1e-12)
            cos_sim = float((self.ood_calib["centroids"] @ unit_f).max())
            if cos_sim < self.ood_calib["cos_sim_threshold"]:
                reasons.append(
                    f"深度特征与盲文类别质心相似度偏低（{cos_sim:.3f} < {self.ood_calib['cos_sim_threshold']:.3f}）"
                )
            if feat_norm > self.ood_calib["feat_norm_limit"]:
                reasons.append(
                    f"特征激活范数超出盲文分布范围（{feat_norm:.1f} > {self.ood_calib['feat_norm_limit']:.1f}）"
                )
            if max_logit > self.ood_calib["logit_limit"]:
                reasons.append(
                    f"原始响应峰值异常偏高（{max_logit:.1f} > {self.ood_calib['logit_limit']:.1f}）"
                )

        # reasons 为空才令 is_braille 为真；ood_reason 汇总原因或给出通过/未筛查提示。
        is_braille = len(reasons) == 0
        ood_reason = "；".join(reasons) if reasons else ("未启用输入筛查" if not self.screening else "通过盲文点阵视觉与深度特征一致性校验")

        # argsort 排负概率等价于按概率降序；pred_idx、pred_letter 是第一候选的索引和字母。
        top_indices = np.argsort(-probs)[:top_k]
        pred_idx = int(top_indices[0])
        pred_letter = self.class_names[pred_idx]
        # top_items 给每个候选存索引、大小写类别和概率，供 GUI 或命令行展示。
        top_items = [
            {
                "idx": int(i),
                "letter": self.class_names[int(i)],
                "letter_upper": self.class_names[int(i)].upper(),
                "prob": float(probs[int(i)]),
            }
            for i in top_indices
        ]
        # 返回输入和模型标识、筛查与异常指标、第一候选、原始最高概率和耗时；不改写测试统计。
        return {
            "image_path": str(path),
            "exp_name": self.exp_name,
            "model": self.meta["model"],
            "is_braille": is_braille,
            "ood_reason": ood_reason,
            "cos_sim": cos_sim,
            "feat_norm": feat_norm,
            "max_logit": max_logit,
            "pred_idx": pred_idx,
            "pred_letter": pred_letter,
            "pred_upper": pred_letter.upper(),
            "pred_cn": cfg.CLASS_NAMES_CN.get(pred_letter, f"字母 {pred_letter.upper()}"),
            "confidence": float(probs[pred_idx]),
            "latency_ms": float(elapsed_ms),
            "top_k": top_items,
        }


# 这两个阈值管的是界面是否展示，不定义预测是否正确，也不是概率校准。
MIN_CONFIDENCE = 0.70
HIGH_CONFIDENCE = 0.90

# value 是单图最高 Softmax 分数；统一为 float32 对齐模型在阈值边界的数值。
def confidence_level(value):
    # Match float32 at threshold boundaries. Preserve raw results for evaluation.
    score = np.float32(value)
    # 非有限或低于 70% 时拒绝显示；达到 70% 不足 90% 提醒复核，达到 90% 正常显示。
    if not np.isfinite(score) or score < np.float32(MIN_CONFIDENCE):
        return "reject"
    return "review" if score < np.float32(HIGH_CONFIDENCE) else "normal"


# res 是 predict 返回的字典；先检查筛查结果，再决定是否展示置信度和 Top-K。
def format_result(res):
    """格式化打印单张预测摘要；对分布外/非盲文图像显式标出警告原因。"""
    if not res["is_braille"]:
        return f"[{Path(res['image_path']).name}]  筛查未通过，请选择单个英文盲文字符的图片。"
    level = confidence_level(res["confidence"])
    if level == "reject":
        return f"最高置信度低于 {MIN_CONFIDENCE:.0%}，无法可靠识别，请重新输入图片。"
    # notice 为复核警告；top_str 逐项把候选字母、概率渲染成字符串。
    notice = "置信度较低，请核对。 " if level == "review" else ""
    top_str = "  |  ".join(f"{item['letter_upper']}:{item['prob']:.2%}" for item in res["top_k"])
    return (
        f"[{Path(res['image_path']).name}]  [盲文]  "
        f"{notice}预测={res['pred_cn']} ({res['pred_upper']})  "
        f"置信度={res['confidence']:.2%}  "
        f"耗时={res['latency_ms']:.1f}ms  "
        f"Top5=[{top_str}]"
    )


# argv 是可注入参数列表，None 时按系统命令行解析；parser 定义模型、图片路径和批量选项。
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp-name", help="指定实验编号（如 S10）或系列最佳别名（如 S_best）")
    parser.add_argument("--image", type=Path, help="对单张任意路径的图像进行预测与盲文有效性校验")
    parser.add_argument("--batch-demo", action="store_true", help="批量预测 demo_samples/ 下全部示例图像")
    args = parser.parse_args(argv)

    # 命令行默认使用未开启独立筛查的预测器；加载成功后打印编号、验证准确率和设备。
    predictor = BraillePredictor(exp_name=args.exp_name)
    print(f"已加载模型：{predictor.exp_name} ({predictor.meta['model']})  "
          f"val_acc={predictor.meta.get('best_val_acc', 0):.2%}  设备={predictor.device}")

    # 首选指定图片，单次预测后退出；否则使用演示目录排序后的 JPG。
    if args.image is not None:
        res = predictor.predict(args.image)
        print(format_result(res))
        return

    # sample_paths 是演示图片列表；p 是当前路径。没有样本明确报错，不写任何测试准确率。
    sample_paths = sorted(cfg.DEMO_DIR.glob("*.jpg"))
    if not sample_paths:
        raise FileNotFoundError(f"{cfg.DEMO_DIR} 下没有示例图片，请先运行 prepare_dataset.py")
    print(f"正在批量测试 {len(sample_paths)} 张演示样本：")
    for p in sample_paths:
        res = predictor.predict(p)
        print(" ", format_result(res))


# 仅直接运行脚本时进入 CLI；GUI 导入模块不会自动批量推理。
if __name__ == "__main__":
    main()
