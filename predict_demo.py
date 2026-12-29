"""单张盲文图像推理接口与命令行演示脚本，供答辩及 GUI 复用。输入筛查默认关闭（screening=False）。"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import paddle
from PIL import Image
from scipy import ndimage

import config as cfg
# build_transforms 做缩放和归一化；这里复用训练代码里的评估配置。
from dataset import build_transforms
from models import build_model
from experiment_ids import PROTOCOL, records, representatives


def list_available_experiments(models_dir=cfg.MODELS_DIR, results_dir=cfg.RESULTS_DIR):
    """扫描已保存最优权重和元信息的实验，按验证集表现排序（最优在前）。"""
    # items 收集 (实验编号, 元数据, 权重路径)，formal 是正式实验记录。
    items = []
    formal = records(results_dir)
    # meta_path 是一份实验的元数据文件；exp_name 是文件名前缀，例如 S06。
    for meta_path in sorted(Path(models_dir).glob("*_meta.json")):
        exp_name = meta_path.stem.replace("_meta", "")
        # weights_path 指向同一实验的最佳权重，没下载权重就跳过。
        weights_path = Path(models_dir) / f"{exp_name}_best.pdparams"
        if not weights_path.is_file():
            continue
        # meta 存实验配置和指标。有正式实验清单时，只认清单上且协议号匹配的实验。
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if formal and (exp_name not in formal or meta.get("protocol") != PROTOCOL):
            continue
        # hist_path 是训练记录。存在时读出 test_acc 给界面展示，排序不使用它。
        hist_path = Path(results_dir) / f"history_{exp_name}.json"
        if hist_path.is_file():
            hist = json.loads(hist_path.read_text(encoding="utf-8"))
            meta["test_acc"] = hist.get("test_acc")
        items.append((exp_name, meta, weights_path))
    # 先按验证准确率从高到低排；同分时按验证损失从低到高排。
    items.sort(key=lambda x: (x[1].get("best_val_acc", -1.0), -x[1].get("best_val_loss", 1e9)), reverse=True)
    return items


# model 是已加载的网络，model_name 是结构名。返回最后一层全连接，方便拿到进入它之前的特征。
def _classifier_head_layer(model, model_name):
    """定位三种 CNN 末尾分类头层，便于统一挂钩提取倒数第二层表示特征。"""
    # name 把结构名转小写。AlexNet 的末层叫 _fc8，ResNet 的末层叫 fc。
    name = model_name.lower()
    if name == "alexnet":
        return model._fc8
    return model.fc


def _center_crop_foreground(rgb_image):
    """标准前景居中裁剪：仅对外部非 28×28 图像去除多余白边与表格边框线，保持原始像素并居中补方。"""
    # w、h 是 PIL 图像宽高。28×28 的数据集原图和太小的图直接保留。
    w, h = rgb_image.size
    if (w, h) == (28, 28) or w < 16 or h < 16:
        return rgb_image

    # arr 是 H×W×3 的 RGB 像素；gray=(R+G+B)/3，chroma=max(R,G,B)-min(R,G,B)。
    arr = np.asarray(rgb_image, dtype=np.float32)
    gray = arr.mean(axis=2)
    chroma = np.ptp(arr, axis=2)
    # bg 取灰度的第 90 百分位，作为亮背景估计。比它暗超过 15 或色差超过 35 的像素记作前景 fg。
    bg = float(np.percentile(gray, 90))
    fg = ((bg - gray) > 15.0) | (chroma > 35.0)

    # 忽略贯穿整行的水平表格线与贯穿整列的垂直表格线
    # row_lines、col_lines 标出前景占比超过 65% 的行和列；has_lines 记录是否至少有一条。
    row_lines = fg.mean(axis=1) > 0.65
    col_lines = fg.mean(axis=0) > 0.65
    has_lines = bool(row_lines.any() or col_lines.any())
    # clean 是找主体用的掩码副本。去掉表格线时向两侧各扩一格，不直接抹原图像素。
    clean = fg.copy()
    if row_lines.any():
        clean[ndimage.binary_dilation(row_lines, iterations=1), :] = False
    if col_lines.any():
        clean[:, ndimage.binary_dilation(col_lines, iterations=1)] = False

    # labels 给相接的前景像素编号，num 是块数。3×3 全 1 表示斜着相邻也算相接。
    labels, num = ndimage.label(clean, structure=np.ones((3, 3)))
    if num == 0:
        return rgb_image

    # min_area 是块的最小前景像素数；boxes 存通过筛选的块及其位置。
    min_area = max(6, int(h * w * 0.002))
    boxes = []
    # idx 是块编号；sl 是取这块外接矩形用的切片，ys 管纵向，xs 管横向。
    for idx, sl in enumerate(ndimage.find_objects(labels), 1):
        if sl is None:
            continue
        ys, xs = sl
        # bh=下边−上边，bw=右边−左边；宽或高超过原图 75% 的块不参与裁剪。
        bh, bw = ys.stop - ys.start, xs.stop - xs.start
        if bw > 0.75 * w or bh > 0.75 * h:
            continue
        # area 数的是块里属于 idx 的像素，不是整个矩形的面积。
        area = int((labels[sl] == idx).sum())
        if area < min_area:
            continue
        # touches_edge 表示框离任一图边不超过 1 像素。最后两个字段是面积和长边÷短边。
        touches_edge = ys.start <= 1 or xs.start <= 1 or ys.stop >= h - 1 or xs.stop >= w - 1
        boxes.append((xs.start, ys.start, xs.stop, ys.stop, touches_edge, area, max(bw / bh, bh / bw)))

    if not boxes:
        return rgb_image

    # interior 只含没碰边的框。至少有两个时，用它们定主体，免得边缘杂物把裁剪框撑大。
    interior = [b for b in boxes if not b[4]]
    if len(interior) >= 2:
        boxes = interior

    # 过滤掉面积过小或细长条状的孤立噪声/表头残片，避免拉偏主体外接框
    if len(boxes) >= 3:
        # med_area 是候选块面积的中位数。filtered 剔除面积小于它 35% 或长短边比大于 1.75 的框。
        med_area = float(np.median([b[5] for b in boxes]))
        filtered = [b for b in boxes if b[5] >= 0.35 * med_area and b[6] <= 1.75]
        if len(filtered) >= 2:
            boxes = filtered

    # non_square 表示长边超过短边 1.2 倍。只有检测到线、明显非正方形或至少四个框，才继续裁剪。
    non_square = max(w / h, h / w) > 1.20
    if not (has_lines or non_square or len(boxes) >= 4):
        return rgb_image

    # x0、y0、x1、y1 是所有保留框合起来的左、上、右、下界。
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes)
    y1 = max(b[3] for b in boxes)
    bw, bh = x1 - x0, y1 - y0
    if bw < 6 or bh < 6:
        return rgb_image

    # 用背景中值颜色填充成正方形并保留适当留白，保持 2×3 盲文点阵长宽比例不变形
    # bg_mask 选中非前景像素，bg_rgb 分三个通道取中位数；没有背景像素就填白色。
    bg_mask = ~fg
    if bg_mask.any():
        bg_rgb = tuple(int(round(v)) for v in np.median(arr[bg_mask], axis=0))
    else:
        bg_rgb = (255, 255, 255)

    # crop 从原图截取主体，所以没有把前面计算的掩码画进原图。
    crop = rgb_image.crop((x0, y0, x1, y1))
    # side 取裁剪图较长的一边；pad 每边加 16% 留白，至少 2 像素；canvas_size=side+2×pad。
    side = max(bw, bh)
    pad = max(2, int(round(side * 0.16)))
    canvas_size = side + 2 * pad
    canvas = Image.new("RGB", (canvas_size, canvas_size), bg_rgb)
    # ox、oy 是原比例裁剪图左上角在方形画布上的坐标；分别用 (画布边长−裁剪宽或高)//2 居中。
    ox = (canvas_size - bw) // 2
    oy = (canvas_size - bh) // 2
    canvas.paste(crop, (ox, oy))
    return canvas


# grid 是 3 行 2 列的布尔点阵；返回它是否属于英文 A–Z 的合法点位组合。
def _english_cell(grid):
    # Validate point positions only. The network still predicts the letter.
    # positions 先沿左列数 1、2、3，再沿右列数 4、5、6，把亮起点位的编号拼起来。
    positions = ''.join(str(i+1) for i, value in enumerate(grid.T.flat) if value)
    return positions in '1 12 14 145 15 124 1245 125 24 245 13 123 134 1345 135 1234 12345 1235 234 2345 136 1236 2456 1346 13456 1356'.split()


# active 标记六个点位哪些有效。返回白底 RGB 卡片；不合法则返回 None。
def _render_cell(active):
    from PIL import ImageDraw
    if not _english_cell(active):
        return None
    # out 是 120×160 画布，draw 在 out 上画图。i 是行号，j 是列号。
    out = Image.new('RGB',(120,160),'white')
    draw = ImageDraw.Draw(out)
    for i,j in np.ndindex(3,2):
        # 圆心为 x=35+50j、y=30+50i，半径 14 像素；有效点用黑色，其余用浅灰。
        x,y = 35+50*j,30+50*i
        draw.ellipse((x-14,y-14,x+14,y+14),fill='black' if active[i,j] else '#cccccc')
    return out


# sample 是可能用大点、小点区别有效位置的图。认不出这种排法就返回 None。
def _size_cell(sample):
    # Some charts mark inactive positions with smaller black dots.
    # gray 是灰度图。90% 分位仍低于 180 时，亮背景不够明显，不走这条识别规则。
    gray = sample.convert('L')
    if np.percentile(np.asarray(gray), 90) < 180:
        return None
    # 把灰度小于 128 的像素变黑，其余变白；dots 是找到的 (圆心 x, 圆心 y, 直径)。
    dots = _dot_components(gray.point(lambda v: 0 if v < 128 else 255).convert('RGB'))
    if len(dots) != 6:
        return None
    # ordered 先按 y 排，grid 每两个点分成一行，再从左到右排。
    ordered = sorted(dots, key=lambda t: t[1])
    grid = np.array([sorted(ordered[i:i+2]) for i in (0, 2, 4)])
    # x、y、d 分别是六个点位的横坐标、纵坐标和直径，每个都排成 3×2。
    x, y, d = grid.transpose(2, 0, 1)
    # sizes 把六个直径从小到大排。cut 找相邻直径比最大的缺口，low、high 分别装小点和大点。
    sizes = np.sort(d.ravel())
    cut = 1 + np.argmax(sizes[1:] / sizes[:-1])
    low, high = sizes[:cut], sizes[cut:]
    # 两组至少相差 1.55 倍；小点组最大÷最小不能超过 1.4，大点组不能超过 1.3。
    if high[0] < 1.55 * low[-1] or low[-1] > 1.4 * low[0] or high[-1] > 1.3 * high[0]:
        return None
    # gaps 合并同行左右和同列上下的相邻点间距；pitch 是这些距离的中位数。
    gaps = np.r_[np.diff(x,axis=1).ravel(), np.diff(y,axis=0).ravel()]
    pitch = np.median(gaps)
    # 相邻距离应在 0.75～1.3 倍 pitch，大点直径也不能相对点距太小或太大。
    if gaps.min() < .75*pitch or gaps.max() > 1.3*pitch or not .3*pitch <= high[-1] <= 1.07*pitch:
        return None
    # 同列 x、同行 y 的最大偏移不能超过点距的 18%。
    if np.ptp(x,axis=0).max() > .18*pitch or np.ptp(y,axis=1).max() > .18*pitch:
        return None
    # cx、cy 是圆心坐标。圆心不够黑说明可能是空心圈，这里只收实心黑点。
    if any(gray.getpixel((round(cx),round(cy))) >= 128 for cx,cy,_ in dots):
        return None
    # 直径达到大点组最小直径的点才标为有效，按这个点阵重新画卡片。
    return _render_cell(d >= high[0])


# image 是标准筛查没通过的图。用较严格的深色掩码再试一次，成功返回卡片。
def _clean_dark_cell(image):
    # Retry only rejected images. A dark dot must be dark in all RGB channels.
    # sample 是缩小到 256×256 以内的 RGB 图，保留原宽高比。
    sample = image.convert('RGB')
    sample.thumbnail((256,256), Image.Resampling.LANCZOS)
    w,h = sample.size
    if min(w,h)<36 or not .45 <= w/h <= 1.5:
        return None
    # rgb 是 RGB 像素数组；mask 只保留三个通道全小于 120 的像素，深色占比须在 0.8%～32%。
    rgb = np.asarray(sample)
    mask = rgb.max(axis=2)<120
    if not .008 < mask.mean() < .32:
        return None
    # labels、n 是掩码的连通域标签和数量；噪声块超过 30 个就放弃。
    labels,n = ndimage.label(mask)
    if n>30:
        return None
    # boxes 保留像素数至少达到 max(5, 总像素数×0.00065) 的块。
    boxes = [b for i,b in enumerate(ndimage.find_objects(labels),1)
             if (labels[b]==i).sum()>=max(5,mask.size*.00065)]
    if len(boxes)==7:
        # One isolated side annotation may sit beyond the six dot positions.
        # ordered 按横向起点排。side 依次让左侧和右侧的外部候选排到首位。
        ordered = sorted(boxes,key=lambda b:b[1].start)
        for side in (ordered,ordered[::-1]):
            # x、y 是最外侧候选块的切片。候选太大就不当作注记删。
            y,x = side[0]
            if x.stop-x.start > w*.23 or y.stop-y.start > h*.35:
                continue
            # rest 是其余六块；外侧块的横范围和它们重叠时不删。
            rest = side[1:]
            if x.stop>min(b[1].start for b in rest) and x.start<max(b[1].stop for b in rest):
                continue
            # clean 临时清除候选注记，再把剩余掩码转成黑白图交给大、小点识别；cell 是成功生成的卡片。
            clean = mask.copy()
            clean[y,x] = False
            cell = _size_cell(Image.fromarray(np.where(clean,0,255).astype('uint8')).convert('RGB'))
            if cell is not None:
                return cell
    # Require dark dots spanning both columns and all three rows on colored charts.
    # 3～5 个深色块且超过 2% 的像素色差大于 60 时，尝试彩色点阵分支。
    if 3<=len(boxes)<=5 and (np.ptp(rgb,axis=2)>60).mean()>.02:
        # clean 是黑白图，dots 是其中的圆点。圆点数须等于候选块数，还要符合单字几何。
        clean = Image.fromarray(np.where(mask,0,255).astype('uint8')).convert('RGB')
        dots = _dot_components(clean)
        if len(dots)!=len(boxes) or not _has_braille_grid(dots):
            return None
        # active[i,j] 标记第 i 行、第 j 列；i=floor(3y/h)、j=floor(2x/w)，把圆心落到 3×2 框格。
        active = np.zeros((3,2),dtype=bool)
        for x,y,d in dots:
            i,j=int(3*y/h),int(2*x/w)
            # 圆心偏离自己格子中心超过全图宽或高的 12%，或者一个格子分到两点，就放弃。
            if abs(x/w-(j+.5)/2)>.12 or abs(y/h-(i+.5)/3)>.12 or active[i,j]:
                return None
            active[i,j]=True
        # 这个分支要求三个行位、两个列位都有点，才重新画卡片。
        if active.any(0).all() and active.any(1).all():
            return _render_cell(active)
    return None


# image 是待重试的外部图。只有看见六个完整圆圈时才尝试按深浅重画。
def _outlined_grid(image):
    """Retry a rejected diagram only when all six circular slots are visible."""
    # gray 是缩到 512×512 以内的灰度图，a 是像素矩阵，h、w 是它的行列数。
    gray = image.convert("L")
    gray.thumbnail((512, 512))
    a = np.asarray(gray)
    h, w = a.shape
    if min(w, h) < 36 or not .4 <= w/h <= 1.4:
        return None
    # labels、count 用 8 邻域给灰度小于 218 的像素分块；块过多通常不是干净的点阵图。
    labels, count = ndimage.label(a < 218, np.ones((3, 3)))
    if count > 120:
        return None
    # marks 存候选圆圈的 (中心 x, 中心 y, 直径估计, 中央灰度)。
    marks = []
    for i, (ys, xs) in enumerate(ndimage.find_objects(labels), 1):
        # dy、dx 是外接框高宽。先跳过尺寸太小或太大的块。
        dy, dx = ys.stop-ys.start, xs.stop-xs.start
        if min(dx, dy) < max(6, .08*min(w,h)) or max(dx, dy) > .42*min(w,h):
            continue
        # blob 只包含当前标签 i；fill 是填满环内部后，实际占用外接框的比例。
        blob = labels[ys, xs] == i
        fill = ndimage.binary_fill_holes(blob).mean()
        # 只接受近方形外接框和近圆形填充比例。center 取框中间约三分之一用于判断实心、空心。
        if not (.75 <= dx/dy <= 1.33 and .56 <= fill <= .93):
            continue
        center = a[ys,xs][dy//3:dy-dy//3, dx//3:dx-dx//3]
        # 外接框中心为左上角加半宽、半高，直径用 (dx+dy)/2；中央灰度取中位数。
        marks.append((xs.start+dx/2, ys.start+dy/2, (dx+dy)/2, np.median(center)))
    if len(marks) != 6:
        return None
    # grid 先按 y 切成三行，再让每行按 x 从左到右排。
    grid = np.array(sorted(marks, key=lambda m:m[1])).reshape(3,2,4)
    grid = np.array([row[row[:,0].argsort()] for row in grid])
    # x、y、d、tone 分别是 3×2 的圆心横坐标、纵坐标、直径估计和中央灰度。
    x,y,d,tone = grid.transpose(2,0,1)
    # pitch 合并左右和上下相邻圆心距离。大小差太多、挨太近、间距不均或点位不齐都退回。
    pitch = np.r_[x[:,1]-x[:,0], np.diff(y,axis=0).ravel()]
    if (d.max() > 1.4*d.min() or pitch.min() < 1.05*d.max()
            or pitch.max() > 1.6*pitch.min()
            or np.ptp(x,axis=0).max() > .3*d.min()
            or np.ptp(y,axis=1).max() > .3*d.min()):
        return None
    # 六个中央灰度都得能明确归入暗色 (<110) 或亮色 (>190)；把暗色点标成有效。
    if not np.all((tone < 110) | (tone > 190)):
        return None
    return _render_cell(tone < 110)


# 按点阵自身拓扑结构（列数、行数与点距）映射到 3×2 网格，不依赖外圈留白和画幅比例。
def _dots_to_active_grid(dots):
    if not 1 <= len(dots) <= 6:
        return None
    xs, ys, ds = np.asarray(dots).T
    d_med = float(np.median(ds))
    if ds.max() > 1.55 * ds.min():
        return None
    cols = _axis_positions(xs, 0.35 * d_med)
    rows = _axis_positions(ys, 0.35 * d_med)
    if len(cols) > 2 or len(rows) > 3:
        return None
    occupied = {
        (int(np.argmin(np.abs(cols - x))), int(np.argmin(np.abs(rows - y))))
        for x, y, _ in dots
    }
    if len(occupied) != len(dots):
        return None

    # 细点粉笔的 1 倍点距可达 3–4.5 倍点径，因此隔行 2 倍点距（如 X/M/U/K）须放宽至 9.5 倍点径。
    col_gap = float(np.diff(cols)[0]) if len(cols) == 2 else None
    if col_gap is not None and not 1.05 * d_med <= col_gap <= 4.8 * d_med:
        return None
    row_gaps = np.diff(rows)
    if len(rows) == 3:
        if np.any((row_gaps < 1.05 * d_med) | (row_gaps > 4.8 * d_med)) or row_gaps.max() > 1.45 * row_gaps.min():
            return None
        if col_gap is not None and not 0.55 * col_gap <= float(np.median(row_gaps)) <= 1.65 * col_gap:
            return None
    elif len(rows) == 2:
        row_dy = float(row_gaps[0])
        if not 1.05 * d_med <= row_dy <= 9.5 * d_med:
            return None
        if col_gap is not None and not 0.55 * col_gap <= row_dy <= 2.75 * col_gap:
            return None

    active = np.zeros((3, 2), dtype=bool)
    if len(cols) == 2 and len(rows) == 3:
        for x, y, _ in dots:
            active[int(np.argmin(np.abs(rows - y))), int(np.argmin(np.abs(cols - x)))] = True
    elif len(cols) == 2 and len(rows) == 2:
        # 英文 a–z 中，两列两行若行距约等于 2 倍列距则必为首末行 (0,2)，否则必为前两行 (0,1)。
        row_dy = float(rows[1] - rows[0])
        row_map = (0, 2) if row_dy > 1.45 * col_gap else (0, 1)
        for x, y, _ in dots:
            active[row_map[int(np.argmin(np.abs(rows - y)))], int(np.argmin(np.abs(cols - x)))] = True
    elif len(cols) == 2 and len(rows) == 1:
        # 英文 a–z 中仅字母 C (1,4) 为两列单行。
        active[0, 0] = active[0, 1] = True
    elif len(cols) == 1 and len(rows) == 3:
        # 英文 a–z 中仅字母 L (1,2,3) 为单列三行。
        active[:, 0] = True
    elif len(cols) == 1 and len(rows) == 2:
        # 英文 a–z 中单列两行仅有 B (1,2) 与 K (1,3)，由纵间距与点径比区分相邻或隔行。
        row_dy = float(rows[1] - rows[0])
        if row_dy / d_med > 3.05:
            active[0, 0] = active[2, 0] = True
        else:
            active[0, 0] = active[1, 0] = True
    elif len(cols) == 1 and len(rows) == 1:
        # 英文 a–z 中仅字母 A (1) 为单点。
        active[0, 0] = True
    else:
        return None
    return active


# 从候选圆点中聚类提取最紧凑、尺寸一致的单个盲文点阵簇，自动隔离角落图标/按钮等无关元素。
def _select_braille_cluster(candidates, clutter_boxes):
    if not candidates:
        return None
    n = len(candidates)

    def has_in_cell_clutter(comp):
        # 若盲文单元自身近邻范围内存在未闭合的残缺圈/杂物，则不能忽略它，防止把非法 5 点误降级成合法 4 点。
        xs = [c[0] for c in comp]
        ys = [c[1] for c in comp]
        d_med = float(np.median([c[2] for c in comp]))
        margin = max(2.5 * d_med, 0.35 * max(max(xs) - min(xs), max(ys) - min(ys), d_med))
        x0, x1 = min(xs) - margin, max(xs) + margin
        y0, y1 = min(ys) - margin, max(ys) + margin
        return any(x0 <= cx <= x1 and y0 <= cy <= y1 for cx, cy in clutter_boxes)

    # 先用大半径（兼容细点粉笔的隔行大点距），若因远方印刷字符/图标混入导致失效，再逐步收紧半径剥离紧凑点阵簇。
    for radius_scale, size_ratio in ((10.5, 1.6), (4.5, 1.45), (2.8, 1.35)):
        visited = [False] * n
        clusters = []
        for i in range(n):
            if visited[i]:
                continue
            stack = [i]
            visited[i] = True
            comp = []
            while stack:
                u = stack.pop()
                comp.append(candidates[u])
                ux, uy, ud, _ = candidates[u]
                for v in range(n):
                    if visited[v]:
                        continue
                    vx, vy, vd, _ = candidates[v]
                    if max(ud, vd) <= size_ratio * min(ud, vd) and np.hypot(ux - vx, uy - vy) <= radius_scale * max(ud, vd):
                        visited[v] = True
                        stack.append(v)
            clusters.append(comp)

        valid_multi = []
        for comp in clusters:
            if 2 <= len(comp) <= 6 and not has_in_cell_clutter(comp):
                grid = _dots_to_active_grid([(x, y, d) for x, y, d, _ in comp])
                if grid is not None and _english_cell(grid):
                    valid_multi.append((len(comp), grid))
        if valid_multi:
            valid_multi.sort(key=lambda item: item[0], reverse=True)
            return valid_multi[0][1]

    if len(candidates) == 1 and len(clutter_boxes) <= 2 and not has_in_cell_clutter(candidates):
        x0, y0, d0, pk0 = candidates[0]
        if d0 >= 7.0 and pk0 >= 20.0:
            return _dots_to_active_grid([(x0, y0, d0)])
    return None


# 若检测到完整的 6 圆点阵（实心有效点 + 空心占位圈，允许轻微倾斜），直接按 2D 网格几何映射为 3×2 布尔矩阵。
def _fit_six_circle_lattice(circles):
    """Fit 6 solid+hollow circles into a 3x2 Braille lattice, tolerating slight tilt."""
    if len(circles) < 6:
        return None
    # 聚类：将尺寸一致且间距相近的圆聚成簇，避开上下方印刷字母或角落杂物。
    n = len(circles)
    visited = [False] * n
    clusters = []
    for i in range(n):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp = []
        while stack:
            u = stack.pop()
            comp.append(circles[u])
            ux, uy, ud, _ = circles[u]
            for v in range(n):
                if visited[v]:
                    continue
                vx, vy, vd, _ = circles[v]
                if max(ud, vd) <= 1.55 * min(ud, vd) and np.hypot(ux - vx, uy - vy) <= 4.5 * max(ud, vd):
                    visited[v] = True
                    stack.append(v)
        clusters.append(comp)

    for comp in sorted(clusters, key=len, reverse=True):
        if len(comp) != 6:
            continue
        arr = np.array(sorted(comp, key=lambda c: c[1]), dtype=float).reshape(3, 2, 4)
        arr = np.array([row[row[:, 0].argsort()] for row in arr], dtype=float)
        x, y, d, solid = arr.transpose(2, 0, 1)
        d_med = float(np.median(d))
        if d.max() > 1.45 * d.min():
            continue
        active = solid > 0.5
        if not 1 <= int(active.sum()) <= 5 or not _english_cell(active):
            continue

        # 2D 向量几何校验：同时兼容正向与轻微倾斜（±15° 内）的 3×2 盲文单元。
        row_vecs = np.stack([x[:, 1] - x[:, 0], y[:, 1] - y[:, 0]], axis=1)
        col_vecs = np.stack([(x[1:, :] - x[:-1, :]).ravel(), (y[1:, :] - y[:-1, :]).ravel()], axis=1)
        row_lens = np.linalg.norm(row_vecs, axis=1)
        col_lens = np.linalg.norm(col_vecs, axis=1)
        mean_row = row_vecs.mean(axis=0)
        mean_col = col_vecs.mean(axis=0)
        l_row = float(np.linalg.norm(mean_row))
        l_col = float(np.linalg.norm(mean_col))
        if min(l_row, l_col) < 1.05 * d_med or max(l_row, l_col) > 3.6 * d_med:
            continue
        if not 0.65 * l_row <= l_col <= 1.55 * l_row:
            continue
        if row_lens.max() > 1.35 * row_lens.min() or col_lens.max() > 1.35 * col_lens.min():
            continue
        if np.linalg.norm(row_vecs - mean_row, axis=1).max() > 0.30 * l_row:
            continue
        if np.linalg.norm(col_vecs - mean_col, axis=1).max() > 0.30 * l_col:
            continue
        if abs(mean_row[1]) > 0.35 * abs(mean_row[0]) or abs(mean_col[0]) > 0.35 * abs(mean_col[1]):
            continue
        cos_ang = abs(float(np.dot(mean_row, mean_col))) / (l_row * l_col)
        if cos_ang > 0.25:
            continue
        return active
    return None


# 若检测到 6 个大小分明的实心圆（大圆=有效点，小圆=占位点，如 3D 铜球或带框大/小点图），按直径双峰断层映射 3×2 网格。
def _fit_six_circle_size_lattice(dots):
    if len(dots) < 6:
        return None
    # 先按空间距离把相近的 6 个圆聚为一簇（跳过外围杂物），不限制尺寸比以便同时包含大小点。
    n = len(dots)
    visited = [False] * n
    clusters = []
    for i in range(n):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp = []
        while stack:
            u = stack.pop()
            comp.append(dots[u])
            ux, uy, ud, _ = dots[u]
            for v in range(n):
                if visited[v]:
                    continue
                vx, vy, vd, _ = dots[v]
                if max(ud, vd) <= 3.0 * min(ud, vd) and np.hypot(ux - vx, uy - vy) <= 4.5 * max(ud, vd):
                    visited[v] = True
                    stack.append(v)
        clusters.append(comp)

    for comp in sorted(clusters, key=len, reverse=True):
        if len(comp) != 6:
            continue
        arr = np.array(sorted(comp, key=lambda c: c[1]), dtype=float).reshape(3, 2, 4)
        arr = np.array([row[row[:, 0].argsort()] for row in arr], dtype=float)
        x, y, d = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        sizes = np.sort(d.ravel())
        if sizes[0] <= 0:
            continue
        cut = 1 + int(np.argmax(sizes[1:] / sizes[:-1]))
        low, high = sizes[:cut], sizes[cut:]
        if high[0] < 1.38 * low[-1] or low[-1] > 1.40 * low[0] or high[-1] > 1.40 * high[0]:
            continue
        active = d >= high[0]
        if not 1 <= int(active.sum()) <= 5 or not _english_cell(active):
            continue
        d_big = float(np.median(high))
        row_vecs = np.stack([x[:, 1] - x[:, 0], y[:, 1] - y[:, 0]], axis=1)
        col_vecs = np.stack([(x[1:, :] - x[:-1, :]).ravel(), (y[1:, :] - y[:-1, :]).ravel()], axis=1)
        row_lens = np.linalg.norm(row_vecs, axis=1)
        col_lens = np.linalg.norm(col_vecs, axis=1)
        mean_row = row_vecs.mean(axis=0)
        mean_col = col_vecs.mean(axis=0)
        l_row = float(np.linalg.norm(mean_row))
        l_col = float(np.linalg.norm(mean_col))
        if min(l_row, l_col) < 0.90 * d_big or max(l_row, l_col) > 3.6 * d_big:
            continue
        if not 0.65 * l_row <= l_col <= 1.55 * l_row:
            continue
        if row_lens.max() > 1.35 * row_lens.min() or col_lens.max() > 1.35 * col_lens.min():
            continue
        if abs(mean_row[1]) > 0.35 * abs(mean_row[0]) or abs(mean_col[0]) > 0.35 * abs(mean_col[1]):
            continue
        cos_ang = abs(float(np.dot(mean_row, mean_col))) / (l_row * l_col)
        if cos_ang > 0.25:
            continue
        return active
    return None


def _extract_grid_from_mask(binary_mask, delta, w, h, pad, peak, allow_hollow_placeholders=False, require_six_lattice=False):
    fg_frac = float(binary_mask[pad:-pad, pad:-pad].mean())
    if not 0.0003 <= fg_frac <= 0.35:
        return None
    labels, count = ndimage.label(binary_mask, structure=np.ones((3, 3)))
    if count == 0 or count > 40:
        return None

    dots = []
    hollow_rings = []
    clutter_boxes = []
    single_dot_ok = []
    min_area = max(9, int(w * h * 0.00012))
    max_side = 0.45 * min(w, h)
    for idx, sl in enumerate(ndimage.find_objects(labels), 1):
        if sl is None:
            continue
        ys, xs = sl
        bh, bw = ys.stop - ys.start, xs.stop - xs.start
        if ys.start <= 1 or xs.start <= 1 or ys.stop >= h - 1 or xs.stop >= w - 1:
            continue
        blob = labels[sl] == idx
        area = int(blob.sum())
        if area < min_area:
            continue
        cx, cy = (xs.start + xs.stop - 1) / 2, (ys.start + ys.stop - 1) / 2
        fill = area / (bw * bh)

        if allow_hollow_placeholders:
            # 区分实心有效点与空心占位圈，防止把空心占位圈误填实成实心黑点。
            cy0, cy1 = bh // 3, max(bh // 3 + 1, bh - bh // 3)
            cx0, cx1 = bw // 3, max(bw // 3 + 1, bw - bw // 3)
            core_fg = float(blob[cy0:cy1, cx0:cx1].mean())
            core_delta = float(np.median(delta[sl][cy0:cy1, cx0:cx1]))
            fill_hole = float(ndimage.binary_fill_holes(blob).mean())
            is_hollow_ring = (
                min(bw, bh) >= 6
                and max(bw, bh) <= max_side
                and 0.68 <= bw / bh <= 1.45
                and fill_hole >= 0.62
                and (fill_hole - fill) >= 0.18
                and core_fg <= 0.25
                and core_delta < 0.22 * peak
            )
            if is_hollow_ring:
                hollow_rings.append((cx, cy, (bw + bh) / 2, 0.0))
                continue
            is_dot = (
                min(bw, bh) >= 5
                and max(bw, bh) <= max_side
                and 0.55 <= bw / bh <= 1.80
                and 0.52 <= fill <= 0.98
                and (core_fg >= 0.40 or core_delta >= 0.22 * peak)
            )
        else:
            is_dot = (
                min(bw, bh) >= 5
                and max(bw, bh) <= max_side
                and 0.55 <= bw / bh <= 1.80
                and 0.42 <= fill <= 0.98
            )

        if not is_dot:
            # 实心点模式（亮底/均匀彩底）下，薄笔画印刷字母或其 2–3px 细弧残片不应被当作残缺实心点而阻断识别。
            is_thin_caption = allow_hollow_placeholders and (
                (fill < 0.40 and core_fg < 0.25) or min(bw, bh) <= 3
            )
            if not is_thin_caption:
                clutter_boxes.append((cx, cy))
                if len(clutter_boxes) > 8:
                    return None
            continue
        dots.append((cx, cy, (bw + bh) / 2, float(delta[sl][blob].max())))
        single_dot_ok.append(0.72 <= bw / bh <= 1.38 and fill >= 0.62)

    if allow_hollow_placeholders and hollow_rings and len(dots) + len(hollow_rings) >= 6:
        circles = [(x, y, d, 1.0) for x, y, d, _ in dots] + hollow_rings
        lattice = _fit_six_circle_lattice(circles)
        if lattice is not None:
            return lattice
    if allow_hollow_placeholders and not hollow_rings and len(dots) >= 6:
        size_lat = _fit_six_circle_size_lattice(dots)
        if size_lat is not None:
            return size_lat
    if require_six_lattice:
        return None

    if len(dots) > 12:
        return None
    if len(dots) == 1 and not single_dot_ok[0]:
        return None
    return _select_braille_cluster(dots, clutter_boxes)


def _has_long_run(line, min_len):
    if int(line.sum()) < min_len:
        return False
    padded = np.concatenate(([False], line, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return bool(len(starts) and (ends - starts).max() >= min_len)


def _strip_grid_lines(mask):
    # 仅清除真正连续贯穿 >=55% 宽/高的表格线或分割线，避免把紧裁切画面中并排的两个圆点拦腰切断。
    h, w = mask.shape
    row_lines = np.array([_has_long_run(mask[r, :], int(0.55 * w)) for r in range(h)], dtype=bool)
    col_lines = np.array([_has_long_run(mask[:, c], int(0.55 * h)) for c in range(w)], dtype=bool)
    if row_lines.any():
        mask[ndimage.binary_dilation(row_lines, iterations=1), :] = False
    if col_lines.any():
        mask[:, ndimage.binary_dilation(col_lines, iterations=1)] = False
    return mask


# 手绘 6 位点阵提取：专用于黑板粉笔/白板手写实拍图（同时画出了 1–5 个涂满实心圆与 1–5 个空心圆，允许轻微手绘不规则与透视倾斜）。
def _handdrawn_six_slot_fallback(gray, pad, w, h):
    inner = gray[pad:-pad, pad:-pad]
    bg = float(np.median(inner))
    if not (bg < 115.0 or bg > 140.0):
        return None
    is_bright = bg > 140.0
    delta = (bg - gray) if is_bright else (gray - bg)
    peak = float(np.percentile(delta[pad:-pad, pad:-pad], 99.99))
    if peak < 35.0:
        return None

    mad = float(np.median(np.abs(inner - bg)))
    sigma = max(1.4826 * mad, 3.0)
    thresh = max(18.0, min(4.5 * sigma, 0.45 * peak)) if not is_bright else max(18.0, 4.0 * sigma, 0.25 * peak)
    mask = _strip_grid_lines(delta > thresh)
    fg_frac = float(mask[pad:-pad, pad:-pad].mean())
    if not 0.008 <= fg_frac <= 0.30:
        return None

    closed = ndimage.binary_closing(mask, structure=np.ones((3, 3)), iterations=2)
    labels, count = ndimage.label(closed, structure=np.ones((3, 3)))
    if count < 6 or count > 60:
        return None

    min_side = max(10, int(0.04 * min(w, h)))
    max_side = 0.48 * min(w, h)
    marks = []
    for idx, sl in enumerate(ndimage.find_objects(labels), 1):
        if sl is None:
            continue
        ys, xs = sl
        bh, bw = ys.stop - ys.start, xs.stop - xs.start
        if ys.start <= 1 or xs.start <= 1 or ys.stop >= h - 1 or xs.stop >= w - 1:
            continue
        if min(bw, bh) < min_side or max(bw, bh) > max_side or not (0.38 <= bw / bh <= 2.20):
            continue
        blob = labels[sl] == idx
        filled = ndimage.binary_fill_holes(blob)
        raw_blob = mask[sl] & filled
        raw_fill = float(raw_blob.mean())
        hole_fill = float(filled.mean())
        cy0, cy1 = bh // 3, max(bh // 3 + 1, bh - bh // 3)
        cx0, cx1 = bw // 3, max(bw // 3 + 1, bw - bw // 3)
        core_raw = float(raw_blob[cy0:cy1, cx0:cx1].mean())
        core_d = float(np.median(delta[sl][cy0:cy1, cx0:cx1]))
        cx, cy = (xs.start + xs.stop - 1) / 2, (ys.start + ys.stop - 1) / 2
        d_eff = float(np.sqrt(bw * bh))

        is_solid = raw_fill >= 0.45 and core_raw >= 0.65 and core_d >= 0.45 * peak
        q_y, q_x = max(2, bh // 4), max(2, bw // 4)
        four_sides = bool(
            blob[:q_y, :].any()
            and blob[bh - q_y :, :].any()
            and blob[:, :q_x].any()
            and blob[:, bw - q_x :].any()
        )
        is_hollow = (
            0.10 <= raw_fill <= 0.48
            and core_raw <= 0.18
            and core_d <= 0.28 * peak
            and (hole_fill >= 0.50 or four_sides)
        )
        if is_solid:
            marks.append((cx, cy, d_eff, 1.0, core_raw, core_d))
        elif is_hollow:
            marks.append((cx, cy, d_eff, 0.0, core_raw, core_d))

    if len(marks) != 6:
        return None
    solids = [m for m in marks if m[3] > 0.5]
    hollows = [m for m in marks if m[3] < 0.5]
    if not (1 <= len(solids) <= 5 and 1 <= len(hollows) <= 5):
        return None
    # 要求实心涂满点与空心占位圈的中心对比度存在清晰双峰断层，防止把普通线条误判为手绘点阵。
    min_solid_raw = min(m[4] for m in solids)
    max_hollow_raw = max(m[4] for m in hollows)
    min_solid_d = min(m[5] for m in solids)
    max_hollow_d = max(m[5] for m in hollows)
    if (min_solid_raw - max_hollow_raw) < 0.50 or min_solid_d < 2.0 * max(10.0, max_hollow_d):
        return None

    arr = np.array(sorted(marks, key=lambda m: m[1]), dtype=float).reshape(3, 2, 6)
    arr = np.array([row[row[:, 0].argsort()] for row in arr], dtype=float)
    x, y, d_eff, solid = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2], arr[:, :, 3]
    d_med = float(np.median(d_eff))
    if d_eff.max() > 2.6 * d_eff.min():
        return None

    active = solid > 0.5
    if not _english_cell(active):
        return None

    row_vecs = np.stack([x[:, 1] - x[:, 0], y[:, 1] - y[:, 0]], axis=1)
    col_vecs = np.stack([(x[1:, :] - x[:-1, :]).ravel(), (y[1:, :] - y[:-1, :]).ravel()], axis=1)
    if np.any(row_vecs[:, 0] <= 0) or np.any(col_vecs[:, 1] <= 0):
        return None
    if np.any(np.abs(row_vecs[:, 1]) > 0.45 * row_vecs[:, 0]):
        return None
    if np.any(np.abs(col_vecs[:, 0]) > 0.45 * col_vecs[:, 1]):
        return None
    row_lens = np.linalg.norm(row_vecs, axis=1)
    col_lens = np.linalg.norm(col_vecs, axis=1)
    mean_row = row_vecs.mean(axis=0)
    mean_col = col_vecs.mean(axis=0)
    l_row = float(np.linalg.norm(mean_row))
    l_col = float(np.linalg.norm(mean_col))
    if min(l_row, l_col) < 0.85 * d_med or max(l_row, l_col) > 4.5 * d_med:
        return None
    if not 0.55 * l_row <= l_col <= 2.10 * l_row:
        return None
    if row_lens.max() > 1.65 * row_lens.min() or col_lens.max() > 1.75 * col_lens.min():
        return None
    cos_ang = abs(float(np.dot(mean_row, mean_col))) / (l_row * l_col)
    if cos_ang > 0.35:
        return None
    return _render_cell(active)


# 通用鲁棒单字点阵提取：背景中位数+MAD 抗干扰分割 + 空心占位圈区分 + 均匀彩底 RGB 距离分支。
def _robust_cell_fallback(image):
    """Extract a single English Braille cell invariant to wide margins, hollow rings, uniform color bg, and inversion."""
    rgb = image.convert("RGB")
    rgb.thumbnail((768, 768), Image.Resampling.LANCZOS)
    w, h = rgb.size
    if min(w, h) < 36 or not 0.25 <= w / h <= 4.0:
        return None

    arr = np.asarray(rgb, dtype=np.float32)
    gray = arr.mean(axis=2)
    pad = max(3, min(w, h) // 32)
    inner = gray[pad:-pad, pad:-pad]
    chroma_inner = np.ptp(arr[pad:-pad, pad:-pad], axis=2)

    # 路径 A：暗底（黑板/深绿黑板/夜间截屏）或亮底（白纸/暖光纸卡/带空心或大小占位点图）的灰度对比提取；
    # 用彩度 MAD（中位数绝对偏差）衡量底色均匀度，避免紧裁切黑板上白色粉笔占比偏高时拉高整图彩度标准差。
    chroma_med = float(np.median(chroma_inner))
    chroma_mad = float(np.median(np.abs(chroma_inner - chroma_med)))
    if float(chroma_inner.mean()) <= 95.0 and chroma_mad <= 18.0 and float(chroma_inner.std()) <= 38.0:
        bg_med = float(np.median(inner))
        mad = float(np.median(np.abs(inner - bg_med)))
        sigma = max(1.4826 * mad, 3.0)
        bg = bg_med
        p80 = float(np.percentile(inner, 80))
        p01 = float(np.percentile(inner, 1))
        # 暖黄光拍摄的米色纸卡（如电视实拍带框盲文表）中位数偏暗（115–150），但高分位亮底清晰且黑点反差大，按亮底处理。
        if 105.0 <= bg <= 150.0 and p80 >= 150.0 and (p80 - p01) >= 60.0:
            bg = p80
        if bg < 105.0 or bg > 150.0:
            is_bright = bg > 150.0
            delta = (bg - gray) if is_bright else (gray - bg)
            peak = float(np.percentile(delta[pad:-pad, pad:-pad], 99.99))
            if peak >= 18.0:
                if is_bright:
                    # 实体压纹凸点纸（白底浮雕盲文）：同一点同时存在亮顶高光与暗底阴影，优先合并双极灰度差还原整圆，避免单侧暗影漏点。
                    pk_light = float(np.percentile((gray - bg)[pad:-pad, pad:-pad], 99.9))
                    pk_dark = float(np.percentile((bg - gray)[pad:-pad, pad:-pad], 99.9))
                    if (
                        150.0 <= bg <= 235.0
                        and mad <= 3.5
                        and 14.0 <= pk_dark <= 65.0
                        and 14.0 <= pk_light <= 65.0
                        and 0.45 <= pk_light / pk_dark <= 2.20
                    ):
                        abs_d = np.abs(gray - bg)
                        pk_abs = float(np.percentile(abs_d[pad:-pad, pad:-pad], 99.9))
                        th_emb = max(7.5, 3.2 * max(1.4826 * mad, 2.0), 0.28 * pk_abs)
                        m_emb = ndimage.binary_closing(
                            abs_d > th_emb, structure=np.ones((5, 3)), iterations=2
                        )
                        m_emb = ndimage.binary_fill_holes(_strip_grid_lines(m_emb))
                        active = _extract_grid_from_mask(m_emb, abs_d, w, h, pad, pk_abs)
                        if active is not None:
                            return _render_cell(active)
                    # 亮底优先保留空心环与大小点结构，先用较敏阈值检测完整 6 圆点阵，再试标准阈值。
                    for factor in (0.16, 0.25, 0.35):
                        thresh = max(12.0, min(4.5 * sigma, 0.45 * peak), factor * peak)
                        mask = _strip_grid_lines(delta > thresh)
                        active = _extract_grid_from_mask(
                            mask, delta, w, h, pad, peak, allow_hollow_placeholders=True
                        )
                        if active is not None:
                            return _render_cell(active)
                else:
                    # 暗底先尝试识别黑底白字+白边空心占位圈的完整 6 圆点阵，未命中再走传统填洞粉笔通道。
                    for factor in (0.16, 0.28):
                        thresh_ring = max(12.0, 4.0 * sigma, factor * peak)
                        mask_ring = _strip_grid_lines(delta > thresh_ring)
                        active = _extract_grid_from_mask(
                            mask_ring, delta, w, h, pad, peak,
                            allow_hollow_placeholders=True, require_six_lattice=True,
                        )
                        if active is not None:
                            return _render_cell(active)
                    thresh = max(12.0, min(4.5 * sigma, 0.45 * peak))
                    mask = _strip_grid_lines(delta > thresh)
                    filled = ndimage.binary_fill_holes(mask)
                    active = _extract_grid_from_mask(filled, delta, w, h, pad, peak)
                    if active is None:
                        iters = 1 if min(w, h) < 120 else (3 if min(w, h) >= 320 else 2)
                        closed = ndimage.binary_fill_holes(
                            ndimage.binary_closing(mask, structure=np.ones((3, 3)), iterations=iters)
                        )
                        active = _extract_grid_from_mask(closed, delta, w, h, pad, peak)
                    if active is not None:
                        return _render_cell(active)
        # 路径 A2：手绘黑板/白板 6 位点阵（同时含实心涂满圆与空心占位圈，允许透视倾斜与手绘形状差异）。
        handdrawn = _handdrawn_six_slot_fallback(gray, pad, w, h)
        if handdrawn is not None:
            return handdrawn

    # 路径 B：均匀纯色/彩色背景（如蓝底 3D 彩球）的 RGB 欧氏距离提取，严格要求背景高度均匀以拒识杂乱插图。
    inner_rgb = arr[pad:-pad, pad:-pad]
    med_rgb = np.median(inner_rgb.reshape(-1, 3), axis=0)
    dist = np.linalg.norm(arr - med_rgb, axis=2)
    dist_inner = dist[pad:-pad, pad:-pad]
    bg_p50 = float(np.percentile(dist_inner, 50))
    bg_p65 = float(np.percentile(dist_inner, 65))
    peak_dist = float(np.percentile(dist_inner, 99.9))
    if bg_p50 < 10.0 and bg_p65 < 18.0 and peak_dist >= 45.0:
        sigma_d = max(1.4826 * float(np.median(np.abs(dist_inner - bg_p50))), 3.0)
        thresh_d = max(25.0, 4.5 * sigma_d, 0.28 * peak_dist)
        mask_d = _strip_grid_lines(dist > thresh_d)
        active = _extract_grid_from_mask(
            mask_d, dist, w, h, pad, peak_dist, allow_hollow_placeholders=True
        )
        if active is None:
            # 3D 彩球在亮斑与暗影过渡带可能与背景色短暂重合，做 1 步闭运算将球体与其自身阴影重新合并。
            closed_d = ndimage.binary_closing(mask_d, structure=np.ones((3, 3)), iterations=1)
            active = _extract_grid_from_mask(
                closed_d, dist, w, h, pad, peak_dist, allow_hollow_placeholders=True
            )
        if active is not None:
            return _render_cell(active)
    return None


# image 是输入的 PIL 图。返回 (要替换的卡片或 None, 是否通过结构筛查)。
def prepare_input(image):
    # card 是重新画出的单字图，valid 表示结构通过；原生小图通过时不一定需要 card。
    card, valid = _prepare_standard(image)
    if valid or image.size == (28,28):
        return card,valid
    # 大图正常检查失败才试深色点、轮廓点和通用鲁棒点阵提取，识别出卡片才算通过。
    card = _clean_dark_cell(image)
    if card is None:
        card = _outlined_grid(image)
    if card is None:
        card = _robust_cell_fallback(image)
    return card,card is not None


# image 是 PIL 图。按轮廓模板、大/小点、普通点阵的顺序，返回 (替换图, 通过与否)。
def _prepare_standard(image):
    # 28×28 仅检查原图，不把它重新画成规则点阵。
    if image.size == (28,28):
        return None, _visual_braille_check(image)['ok']
    # extract_card 尝试从带占位圈的图里读出一个字；有结果就不再走下面的后备路径。
    card = extract_card(image)
    if card is not None:
        return card, True
    # A complete plain cell has no placeholder dots. Preserve margins.
    # sample 缩成不超过 256×256 的预览，w、h 是缩后尺寸；宽高比合适才试按大小拆点。
    sample = image.copy()
    sample.thumbnail((256,256), Image.Resampling.LANCZOS)
    w,h = sample.size
    sized = _size_cell(sample) if .45 <= w/h <= 1.35 else None
    if sized is not None:
        return sized, True
    # dots 是普通圆点检测结果。点排不成一格或宽高比超限就拒绝。
    dots = _dot_components(sample)
    if not _has_braille_grid(dots) or not .45 <= w/h <= 1.35:
        return None, False
    # active 是 3×2 有效点表。六个位置都画出来时，用点心颜色区分实点和占位点。
    active = np.zeros((3,2),dtype=bool)
    if len(dots)==6:
        # ordered 先从上到下排；colors 按三行两列采样每个圆心的 RGB。
        ordered = sorted(dots,key=lambda t:t[1])
        colors = np.array([[sample.getpixel((round(x),round(y))) for x,y,d in sorted(ordered[i:i+2])] for i in (0,2,4)],dtype=float)
        # ink=255−min(R,G,B)。六个点的 ink 极差小于 45，区分不出实点与占位点。
        ink = 255-colors.min(axis=2)
        if np.ptp(ink)<45:
            return None,False
        # 以 (最浅 ink+最深 ink)/2 为阈值，较深的一组标成有效，再重画卡片。
        card = _render_cell(ink>(ink.min()+ink.max())/2)
        return card,card is not None
    # x、y、d 是圆心和直径。u=(x+0.5)/w、v=(y+0.5)/h，把像素中心变成 0～1 坐标。
    for x,y,d in dots:
        u,v = (x+.5)/w,(y+.5)/h
        # 圆心太靠近行列分界，或者直径占图宽不在 6%～48%，都不强行归位。
        if abs(u-.5)<.09 or abs(v-1/3)<.045 or abs(v-2/3)<.045 or not .06<=d/w<=.48:
            return None,False
        # i=floor(3v) 定行、j=floor(2u) 定列。同一格不能重复收点。
        i,j=int(v*3),int(u*2)
        if active[i,j]:
            return None,False
        active[i,j]=True
    card = _render_cell(active)
    return card,card is not None


# image 是可能带表头和占位圈的示意图；返回重新画出的合法单字卡片或 None。
def extract_card(image):
    """Locate one 2 by 3 grid with outlined placeholders, ignoring headers."""
    from PIL import ImageDraw
    # sample 是灰度缩略图，a 保存灰度。短边小于 36 像素不走这个模板。
    sample = image.convert('L')
    sample.thumbnail((480,480))
    a = np.asarray(sample)
    if min(a.shape)<36:
        return None
    # level 是三种相对阈值，尝试顺序是 0.48、0.63、0.35；mask 判断灰度是否低于 P90×level。
    for level in (.48,.63,.35):
        mask = a < np.percentile(a,90)*level
        # labels 和 n 是低灰度区域的标签、块数；dots 存候选圆圈的位置、直径和是否实心。
        labels,n = ndimage.label(mask)
        dots = []
        # idx 是当前块号，box 是矩形切片；y、x 分别切行列，h、w 是高宽。
        for idx,box in enumerate(ndimage.find_objects(labels),1):
            y,x = box
            h,w = y.stop-y.start,x.stop-x.start
            # 排除尺寸太小、或 w/h 不在 0.77～1.3 的块。
            if min(h,w)<max(5,min(a.shape)*.075) or not .77<w/h<1.3:
                continue
            # part 是此标签在框内的掩码；填掉内部空洞后量面积占比，用 0.59～0.91 初筛圆圈。
            part = labels[box]==idx
            if not .59<ndimage.binary_fill_holes(part).mean()<.91:
                continue
            # core 是矩形中间约三分之一区域的前景占比；<15% 算空心，>85% 算实心。
            core = part[h//3:(2*h+2)//3,w//3:(2*w+2)//3].mean()
            if core<.15 or core>.85:
                # 候选记录中心 x、中心 y、直径 (h+w)/2，以及实心标记。
                dots.append((x.start+w/2,y.start+h/2,(h+w)/2,core>.85))
        if not 6<=len(dots)<=8:
            continue
        # offset 滑动六点窗口，避开顶部或底部多出的标记。group 按 y 取点，rows 把它排成三行两列。
        for offset in range(len(dots)-5):
            group = sorted(dots,key=lambda d:d[1])[offset:offset+6]
            rows = [sorted(group[i:i+2]) for i in (0,2,4)]
            # grid 最后一维是每点的四项记录；d 是六个直径的平均值。
            grid = np.array(rows)
            d = grid[:,:,2].mean()
            # 直径极差最多 0.29d，同列 x、同行 y 的极差最多 0.18d。
            if np.ptp(grid[:,:,2])>.29*d or np.ptp(grid[:,:,0],axis=0).max()>.18*d or np.ptp(grid[:,:,1],axis=1).max()>.18*d:
                continue
            # gaps 合并横向和纵向的相邻间距；须在 0.96d～2.6d 之间且仅有 1～5 个实心点。
            gaps = np.r_[np.diff(grid[:,:,0],axis=1).flatten(),np.diff(grid[:,:,1],axis=0).flatten()]
            if gaps.min()<.96*d or gaps.max()>2.6*d or not 1<=grid[:,:,3].sum()<=5:
                continue
            return _render_cell(grid[:,:,3])
    return None

# rgb_image 是 RGB 图。返回检测到的圆点列表，每项是 (x, y, 直径)，不符合圆点形状时返回空列表。
def _dot_components(rgb_image):
    """Find round marks against a light background after a bounded resize."""
    # sample 是输入副本；先缩小再检测，坐标属于这张缩略图。
    sample = rgb_image.copy()
    sample.thumbnail((256, 256), Image.Resampling.LANCZOS)
    arr = np.asarray(sample, dtype=np.float32)
    # gray=(R+G+B)/3，chroma=max(R,G,B)−min(R,G,B)。
    gray = arr.mean(axis=2)
    chroma = np.ptp(arr, axis=2)
    # background 是灰度第 90 百分位；比背景暗超过 20、或色差大于 45 的像素进入 mask。
    background = float(np.percentile(gray, 90))
    mask = ((background - gray) > 20) | (chroma > 45)
    # 8 邻域包括上下左右和四个对角；labels 是每个前景像素的块号。
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3)))
    dots = []
    # index 是块编号；ys、xs 是块的行列切片，height、width 是外接框尺寸。
    for index, box in enumerate(ndimage.find_objects(labels), 1):
        ys, xs = box
        height, width = ys.stop - ys.start, xs.stop - xs.start
        # region 只选此块像素，area 是像素数。少于 max(4, 全图像素数×0.0008) 当作小噪声略过。
        region = labels[box] == index
        area = int(region.sum())
        if area < max(4, gray.size * 0.0008):
            continue
        # fill=实际面积÷矩形面积。外接框比例或填充比例不合格时，整幅图的这条检测失败。
        fill = area / (height * width)
        if not (0.65 <= width / height <= 1.55 and 0.53 <= fill <= 0.94):
            return []
        # 中心取边界中点，切片右、下界不包含在内，所以计算时先减 1；直径估计取宽高平均。
        dots.append((
            (xs.start + xs.stop - 1) / 2,
            (ys.start + ys.stop - 1) / 2,
            (width + height) / 2,
        ))
    return dots


# values 是所有点的 x 或 y，tolerance 是开新行/列的容许偏移，单位像素。
def _axis_positions(values, tolerance):
    """Group the measured dot centers into columns or rows."""
    # groups 存坐标组。把坐标排序，一个点比最后一组均值大超过 tolerance 时另开一组。
    groups = []
    for value in sorted(values):
        if not groups or value - np.mean(groups[-1]) > tolerance:
            groups.append([])
        groups[-1].append(value)
    # 返回每组的平均坐标，当作行心或列心。
    return np.array([np.mean(group) for group in groups])


# dots 是圆心和直径列表；返回它们能不能摆进一个 3 行 2 列的单字格。
def _has_braille_grid(dots):
    """Check that visible marks fit a single cell for optional screening."""
    if not 1 <= len(dots) <= 6:
        return False
    # x、y、diameters 是坐标与直径数组。diameter 用直径中位数，最大点不能超过最小点的 1.45 倍。
    x, y, diameters = np.asarray(dots).T
    diameter = np.median(diameters)
    if diameters.max() > 1.45 * diameters.min():
        return False
    # columns、rows 是分出来的列心、行心；单轴内 0.32 倍典型直径的偏移可并到同一组。
    columns = _axis_positions(x, 0.32 * diameter)
    rows = _axis_positions(y, 0.32 * diameter)
    if len(columns) > 2 or len(rows) > 3:
        return False
    # 两列间距除以典型直径后，要求落在 1.15～4。
    if len(columns) == 2 and not 1.15 <= np.diff(columns)[0] / diameter <= 4:
        return False
    # gaps 是相邻行距离除以典型直径；允许少一行造成较大间隔，但三行全有时要求间距更一致。
    gaps = np.diff(rows) / diameter
    if np.any((gaps < 1.15) | (gaps > 6)):
        return False
    if len(rows) == 3 and (gaps.max() > 1.3 * gaps.min() or gaps.max() > 4):
        return False
    # occupied 存每点最近的 (列号, 行号)。集合长度变小，说明两个点占了同格。
    occupied = {
        (int(np.argmin(abs(columns - cx))), int(np.argmin(abs(rows - cy))))
        for cx, cy in zip(x, y)
    }
    return len(occupied) == len(dots)


# rgb_image 是待查图。返回是否通过、是否检测到规则点阵、拒绝原因和几项图像统计。
def _visual_braille_check(rgb_image):
    """Screen for dot structure while allowing saturated ink and high contrast."""
    # native_size 标记数据集常见的 28×28；structured 直接由圆点和网格规则判定。
    native_size = rgb_image.size == (28, 28)
    structured = _has_braille_grid(_dot_components(rgb_image))
    # arr 按配置缩放后转数组；gray 是通道均值，chroma 是通道极差，gray_std 量灰度起伏。
    arr = np.asarray(rgb_image.resize(cfg.IMAGE_SIZE, Image.Resampling.BILINEAR), dtype=np.float32)
    gray = arr.mean(axis=2)
    chroma = np.ptp(arr, axis=2)
    gray_std = float(gray.std())
    # bg 是亮背景估计，ink 标记明显比它暗或颜色特别浓的像素，dark_frac 是这类像素的比例。
    bg = float(np.percentile(gray, 90))
    ink = (gray < bg - 20) | (chroma > 45)
    dark_frac = float(ink.mean())
    w, h = rgb_image.size

    # reasons 收集筛查失败的原因；原始小图虽不一定排得整齐，也可以通过下方的宽容规则。
    reasons = []
    if not structured:
        # Dataset photos can have textured backgrounds, shifted or clipped dots.
        # Allow those native images if they still have sparse, low-complexity ink.
        # 比较相邻像素的 ink 是否从前景变背景（或反过来）。任一方向超过 5% 的扫描线各有超过 12 次变化，就判为 dense_edges。
        dense_edges = any(
            np.mean(np.count_nonzero(np.diff(ink, axis=axis), axis=axis) > 12) > 0.05
            for axis in (0, 1)
        )
        # native_gray 是原图灰度。gray_tones 数的是灰度在 15 与 bg−10 之间的像素比例。
        native_gray = np.asarray(rgb_image.convert("L"))
        gray_tones = np.mean((native_gray > 15) & (native_gray < bg - 10))
        # plausible_native 要求是原生 28×28、前景比例 1%～40%、过渡灰度至少 3%，且边缘不密。
        plausible_native = (
            native_size and 0.01 <= dark_frac <= 0.40 and gray_tones >= 0.03 and not dense_edges
        )
        if not plausible_native:
            reasons.append("未检测到单个盲文字符的圆形点阵，请裁剪到单字")

    # ok 由 reasons 是否为空决定；aspect_ratio 是长边÷短边，rgb_spread 是全图平均通道极差。
    return {
        "ok": not reasons,
        "structured": structured,
        "reasons": reasons,
        "rgb_spread": float(chroma.mean()),
        "gray_std": gray_std,
        "dark_frac": dark_frac,
        "aspect_ratio": max(w / h, h / w),
    }


class BraillePredictor:
    """封装权重加载、特征空间 OOD 分布外检测、预处理与单张推理计时。"""

    # exp_name 选实验；models_dir、results_dir 指权重和训练记录目录。device 不传就自动选，screening 默认关闭。
    def __init__(self, exp_name=None, models_dir=cfg.MODELS_DIR, results_dir=cfg.RESULTS_DIR, device=None, screening=False):
        self.screening = screening
        # gpu 为真需要 Paddle 支持 CUDA 且看得到显卡；选第一块 GPU，否则用 CPU。
        if device is None:
            gpu = paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0
            device = "gpu:0" if gpu else "cpu"
        paddle.set_device(device)
        # self.device 记实际设备，self.models_dir 记路径，self.transform 是不做随机增强的评估预处理。
        self.device = paddle.device.get_device()
        self.models_dir = Path(models_dir)
        self.transform = build_transforms(training=False)

        # available 是有权重、按验证指标排过序的实验列表。为空就报错。
        available = list_available_experiments(self.models_dir, results_dir)
        if not available:
            raise FileNotFoundError(f"{self.models_dir} 中未找到已保存的 *_best.pdparams 模型权重")

        # 没指定实验就拿排名第一的 chosen。有 _best 后缀时先把别名解析为具体编号。
        if exp_name is None:
            chosen = available[0]
        else:
            if exp_name.lower().endswith("_best"):
                # family 是实验编号首字母；rep 是正式实验中各系列的代表编号映射。
                family = exp_name[0].upper()
                rep = representatives({code: meta for code, meta, _ in available
                                       if meta.get("protocol") == PROTOCOL})
                exp_name = rep.get(family, exp_name)
            # matches 按解析后的实验号挑条目；找不到就报错，不偷偷换模型。
            matches = [item for item in available if item[0] == exp_name]
            if not matches:
                raise FileNotFoundError(f"未找到实验 {exp_name} 的权重文件")
            chosen = matches[0]

        # 把选好的实验号、元数据、权重路径存起来。conf 是结构配置，class_names 把输出下标映射为字母。
        self.exp_name, self.meta, self.weights_path = chosen
        conf = self.meta["config"]
        self.class_names = tuple(self.meta.get("class_names", cfg.CLASS_NAMES))

        # 推理时无需下载 ImageNet 预训练底座（pretrained=False），随后直接加载本地最优权重。
        self.preprocessing = "224×224 RGB + ImageNet 标准化"
        # build_model 先按训练配置建空结构，类别数默认 26；若缺少激活配置则用 ReLU。
        self.model = build_model(
            conf["model"],
            num_classes=self.meta.get("num_classes", cfg.NUM_CLASSES),
            pretrained=False,
            activation=conf.get("activation", "relu"),
            # dropout 传对应实验训练时的比例。旧协议的 AlexNet 交给模型构造器的默认配置。
            dropout=(None if conf["model"] == "alexnet" and self.meta.get("protocol") != PROTOCOL
                     else conf.get("dropout")),
            hidden_dim=conf.get("hidden_dim", 256),
        )
        # 从本地最佳权重填参数。eval() 关闭 Dropout 随机置零，也让 BatchNorm 使用训练积累的均值和方差。
        self.model.set_state_dict(paddle.load(str(self.weights_path)))
        self.model.eval()

        # 挂钩记录分类头输入向量，用于后续计算特征空间余弦相似度（OOD 检测）。
        # _feat_buffer 暂存一次前向经过分类头时的特征。head 指最后一层全连接。
        self._feat_buffer = []
        head = _classifier_head_layer(self.model, conf["model"])
        # 回调的 _layer 和 _output 是分类头与输出值，这里不使用；inputs[0] 是传入分类头的张量，取第 0 张图的特征。
        self._hook_handle = head.register_forward_post_hook(
            lambda _layer, inputs, _output: self._feat_buffer.append(inputs[0].numpy()[0])
        )
        # screening 开启才准备分布外检测用的 ood_calib。
        self.ood_calib = self._load_or_build_ood_calib() if screening else None

    @paddle.no_grad()
    # rgb_image 是单张 RGB 图，返回 (分类头输入特征, 各字母原始得分)；这里不算梯度。
    def _forward_with_feature(self, rgb_image):
        # 先清掉上一次留下的特征。prepared 是裁好并补方的图，也可能是未改过的原图。
        self._feat_buffer.clear()
        prepared = _center_crop_foreground(rgb_image)
        # transform 做 224×224 和归一化，unsqueeze(0) 给单张图片加批次维。
        tensor = self.transform(prepared).unsqueeze(0)
        # logits 取批次第 0 张的得分，feat 取这次回调抓到的特征。
        logits = self.model(tensor).numpy()[0]
        feat = self._feat_buffer[0]
        return feat, logits

    # 返回验证集标定出来的类别中心和筛查阈值；缺必要的验证数据时返回 None。
    def _load_or_build_ood_calib(self):
        """使用验证集首次标定该模型的各类特征质心与阈值，并缓存到 models/<exp>_ood_calib.json。"""
        # calib_path 按实验编号区分缓存。有缓存直接读，centroids 转回 float32 矩阵后才能做矩阵乘法。
        calib_path = self.models_dir / f"{self.exp_name}_ood_calib.json"
        if calib_path.is_file():
            data = json.loads(calib_path.read_text(encoding="utf-8"))
            data["centroids"] = np.asarray(data["centroids"], dtype=np.float32)
            return data

        if not cfg.VAL_DIR.is_dir():
            return None

        # class_vecs 按真实类别保存归一化特征。val_samples 保存 (类别下标, 图像文件)。
        class_vecs = [[] for _ in range(len(self.class_names))]
        val_samples = []
        # idx 是类别下标，letter 是目录名，folder 是这一类的验证目录，p 是具体图片路径。
        for idx, letter in enumerate(self.class_names):
            folder = cfg.VAL_DIR / letter
            if not folder.is_dir():
                return None
            for p in sorted(folder.glob("*.jpg")):
                val_samples.append((idx, p))
        if not val_samples:
            return None

        # all_feats 保存每张图的标签和单位特征；all_norms 和 all_max_logits 保存特征长度与最高原始得分。
        all_feats, all_norms, all_max_logits = [], [], []
        for idx, p in val_samples:
            with Image.open(p) as img:
                # feat 是分类头之前的向量，logits 是输出层的原始分数。norm=√Σₖ featₖ²。
                feat, logits = self._forward_with_feature(img.convert("RGB"))
            norm = float(np.linalg.norm(feat))
            # 单位特征 = feat/(norm+10⁻¹²)，小常数防止 norm 为零。
            class_vecs[idx].append(feat / (norm + 1e-12))
            all_feats.append((idx, feat / (norm + 1e-12)))
            all_norms.append(norm)
            all_max_logits.append(float(logits.max()))

        # 每类中心先对该类单位特征逐维求平均，再除以这个平均向量的 L2 范数，所以中心方向可直接用于余弦比较。
        centroids = np.stack([np.mean(vecs, axis=0) for vecs in class_vecs]).astype(np.float32)
        centroids /= np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-12
        # unit_f 是一张验证图的单位特征。centroids @ unit_f 逐类做点积，取最大的相似度；不是只看真实类别。
        val_sims = [float((centroids @ unit_f).max()) for _, unit_f in all_feats]

        # calib 记验证集上观察到的相似度、特征长度、得分范围，并把对应界线存下来。
        calib = {
            "exp_name": self.exp_name,
            "min_val_cos_sim": min(val_sims),
            # 余弦下限是 max(0.50, 验证集最低的最近中心相似度−0.04)。
            "cos_sim_threshold": max(0.50, min(val_sims) - 0.04),
            "max_val_feat_norm": max(all_norms),
            # 特征长度上限取验证集最大值的 1.4 倍；下面得分上限同理。
            "feat_norm_limit": max(all_norms) * 1.40,
            "max_val_logit": max(all_max_logits),
            "logit_limit": max(all_max_logits) * 1.40,
            "centroids": centroids.tolist(),
        }
        # 为了能写 JSON，文件里的 centroids 是列表；返回给当前进程的是矩阵。
        calib_path.write_text(json.dumps(calib, ensure_ascii=False, indent=2), encoding="utf-8")
        calib["centroids"] = centroids
        return calib

    @paddle.no_grad()
    # image_path 是图片路径，top_k 决定返回几个候选；prepared_card 非空时以它替代原图。返回预测字母、分数、耗时和筛查信息。
    def predict(self, image_path, top_k=5, *, prepared_card=None):
        """执行单张盲文识别，并联合视觉结构+深度特征判定是否为有效盲文图像。"""
        # path 先检查是否是实际文件。t0 是读图前的计时起点，rgb 是转为 RGB 的输入。
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"图像不存在：{path}")

        t0 = time.perf_counter()
        with Image.open(path) as img:
            rgb = img.convert("RGB")

        if prepared_card is not None:
            rgb = prepared_card
        # vis 保存视觉筛查结果；普通命令行预测默认不启用筛查。
        vis = _visual_braille_check(rgb) if self.screening else {"reasons": []}
        # feat 是分类头输入，logits 是 26 个原始分数。shifted=z−max(z)，在取指数前减最大值，防止溢出。
        feat, logits = self._forward_with_feature(rgb)
        shifted = logits - logits.max()
        # probs[i]=exp(shifted[i])/Σⱼexp(shifted[j])。减同一个常数不改变分数比例。
        probs = np.exp(shifted) / np.exp(shifted).sum()
        # elapsed_ms=(当前秒数−起点 t0)×1000，包含读图、预处理、前向和 Softmax。
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # feat_norm 是特征 L2 长度；max_logit 是 Softmax 前的最大原始得分。
        feat_norm = float(np.linalg.norm(feat))
        max_logit = float(logits.max())
        # cos_sim 默认没有计算；reasons 先接住视觉检查的拒绝原因。
        cos_sim = None
        reasons = list(vis["reasons"])

        # ?????????????????????
        # 只有启用了筛查、已有标定数据、而且没有检测到规则点阵，才追加深度特征检查。
        if self.screening and self.ood_calib is not None and not vis["structured"]:
            # unit_f 把特征长度缩到 1；cos_sim 是它与 26 个中心方向的点积最大值。
            unit_f = feat / (feat_norm + 1e-12)
            cos_sim = float((self.ood_calib["centroids"] @ unit_f).max())
            # 相似度太低、特征长度太大或某一类原始得分异常高，都会追加具体原因。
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

        # reasons 为空则 is_braille=True；ood_reason 把原因拼成一句供调用端展示。
        is_braille = len(reasons) == 0
        ood_reason = "；".join(reasons) if reasons else ("未启用输入筛查" if not self.screening else "通过盲文点阵视觉与深度特征一致性校验")

        # 对 -probs 从小到大排序，等于按 probs 从大到小排。top_indices 保存前 top_k 个类别下标。
        top_indices = np.argsort(-probs)[:top_k]
        # pred_idx 是第一名下标，pred_letter 是它对应的字母；top_items 保存各名次的字母与分数。
        pred_idx = int(top_indices[0])
        pred_letter = self.class_names[pred_idx]
        top_items = [
            {
                "idx": int(i),
                "letter": self.class_names[int(i)],
                "letter_upper": self.class_names[int(i)].upper(),
                "prob": float(probs[int(i)]),
            }
            for i in top_indices
        ]
        # 原始预测字母、候选分数和诊断字段都会返回。即使筛查未通过，也由调用端决定哪些内容可以显示。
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
            # confidence 是第一名的 Softmax 分数，不是这张图预测正确的概率。
            "confidence": float(probs[pred_idx]),
            "latency_ms": float(elapsed_ms),
            "top_k": top_items,
        }


# 两个阈值决定界面怎么展示预测：低于 70% 拒绝，70% 到不足 90% 提醒核对，90% 起正常展示。
MIN_CONFIDENCE = 0.70
HIGH_CONFIDENCE = 0.90

# value 是最高 Softmax 分数。返回 reject、review 或 normal，不修改模型结果。
def confidence_level(value):
    # Match float32 at threshold boundaries. Preserve raw results for evaluation.
    # score 和阈值统一转 float32 比较，避免边界上因数值精度不同出现意外分类。
    score = np.float32(value)
    if not np.isfinite(score) or score < np.float32(MIN_CONFIDENCE):
        return "reject"
    return "review" if score < np.float32(HIGH_CONFIDENCE) else "normal"


def format_result(res):
    """格式化打印单张预测摘要；对分布外/非盲文图像显式标出警告原因。"""
    # res 是 predict() 的结果。先处理结构筛查失败，再检查最高分够不够高。
    if not res["is_braille"]:
        return f"[{Path(res['image_path']).name}]  筛查未通过，请选择单个英文盲文字符的图片。"
    # level 是展示级别；notice 仅在需要核对时加一句提醒。
    level = confidence_level(res["confidence"])
    if level == "reject":
        return f"最高置信度低于 {MIN_CONFIDENCE:.0%}，无法可靠识别，请重新输入图片。"
    notice = "置信度较低，请核对。 " if level == "review" else ""
    # top_str 按候选排序拼接大写字母和百分比；item 是一个候选字典。
    top_str = "  |  ".join(f"{item['letter_upper']}:{item['prob']:.2%}" for item in res["top_k"])
    return (
        f"[{Path(res['image_path']).name}]  [盲文]  "
        f"{notice}预测={res['pred_cn']} ({res['pred_upper']})  "
        f"置信度={res['confidence']:.2%}  "
        f"耗时={res['latency_ms']:.1f}ms  "
        f"Top5=[{top_str}]"
    )


# argv 是可选参数列表；不传就读终端命令行。函数负责打印预测结果，不返回预测字典。
def main(argv=None):
    # parser 接收实验号、单图路径和演示参数；args 是解析后的选项。
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp-name", help="指定实验编号（如 S10）或系列最佳别名（如 S_best）")
    parser.add_argument("--image", type=Path, help="对单张任意路径的图像进行预测与盲文有效性校验")
    parser.add_argument("--batch-demo", action="store_true", help="批量预测 demo_samples/ 下全部示例图像")
    args = parser.parse_args(argv)

    # predictor 按 args.exp_name 找模型，没指定时用验证集排序第一的实验。
    predictor = BraillePredictor(exp_name=args.exp_name)
    print(f"已加载模型：{predictor.exp_name} ({predictor.meta['model']})  "
          f"val_acc={predictor.meta.get('best_val_acc', 0):.2%}  设备={predictor.device}")

    # 已指定图片时，只调用一次 predict()。res 是单图结果，format_result 转成可读文本。
    if args.image is not None:
        res = predictor.predict(args.image)
        print(format_result(res))
        return

    # sample_paths 是按文件名排序的演示 JPG。没有 --image 时走批量分支，这段没有额外判断 --batch-demo。
    sample_paths = sorted(cfg.DEMO_DIR.glob("*.jpg"))
    if not sample_paths:
        raise FileNotFoundError(f"{cfg.DEMO_DIR} 下没有示例图片，请先运行 prepare_dataset.py")
    print(f"正在批量测试 {len(sample_paths)} 张演示样本：")
    # p 是当前图片的路径，复用已加载的 predictor 逐张预测。
    for p in sample_paths:
        res = predictor.predict(p)
        print(" ", format_result(res))


# 只有直接运行此脚本才启动命令行入口，供 GUI 导入时不运行 main()。
if __name__ == "__main__":
    main()
