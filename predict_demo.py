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
from dataset import build_transforms
from models import build_model
from experiment_ids import PROTOCOL, records, representatives


def list_available_experiments(models_dir=cfg.MODELS_DIR, results_dir=cfg.RESULTS_DIR):
    """扫描已保存最优权重和元信息的实验，按验证集表现排序（最优在前）。"""
    items = []
    formal = records(results_dir)
    for meta_path in sorted(Path(models_dir).glob("*_meta.json")):
        exp_name = meta_path.stem.replace("_meta", "")
        weights_path = Path(models_dir) / f"{exp_name}_best.pdparams"
        if not weights_path.is_file():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if formal and (exp_name not in formal or meta.get("protocol") != PROTOCOL):
            continue
        hist_path = Path(results_dir) / f"history_{exp_name}.json"
        if hist_path.is_file():
            hist = json.loads(hist_path.read_text(encoding="utf-8"))
            meta["test_acc"] = hist.get("test_acc")
        items.append((exp_name, meta, weights_path))
    items.sort(key=lambda x: (x[1].get("best_val_acc", -1.0), -x[1].get("best_val_loss", 1e9)), reverse=True)
    return items


def _classifier_head_layer(model, model_name):
    """定位三种 CNN 末尾分类头层，便于统一挂钩提取倒数第二层表示特征。"""
    name = model_name.lower()
    if name == "alexnet":
        return model._fc8
    return model.fc


def _center_crop_foreground(rgb_image):
    """标准前景居中裁剪：仅对外部非 28×28 图像去除多余白边与表格边框线，保持原始像素并居中补方。"""
    w, h = rgb_image.size
    if (w, h) == (28, 28) or w < 16 or h < 16:
        return rgb_image

    arr = np.asarray(rgb_image, dtype=np.float32)
    gray = arr.mean(axis=2)
    chroma = np.ptp(arr, axis=2)
    bg = float(np.percentile(gray, 90))
    fg = ((bg - gray) > 15.0) | (chroma > 35.0)

    # 忽略贯穿整行的水平表格线与贯穿整列的垂直表格线
    row_lines = fg.mean(axis=1) > 0.65
    col_lines = fg.mean(axis=0) > 0.65
    has_lines = bool(row_lines.any() or col_lines.any())
    clean = fg.copy()
    if row_lines.any():
        clean[ndimage.binary_dilation(row_lines, iterations=1), :] = False
    if col_lines.any():
        clean[:, ndimage.binary_dilation(col_lines, iterations=1)] = False

    labels, num = ndimage.label(clean, structure=np.ones((3, 3)))
    if num == 0:
        return rgb_image

    min_area = max(6, int(h * w * 0.002))
    boxes = []
    for idx, sl in enumerate(ndimage.find_objects(labels), 1):
        if sl is None:
            continue
        ys, xs = sl
        bh, bw = ys.stop - ys.start, xs.stop - xs.start
        if bw > 0.75 * w or bh > 0.75 * h:
            continue
        area = int((labels[sl] == idx).sum())
        if area < min_area:
            continue
        touches_edge = ys.start <= 1 or xs.start <= 1 or ys.stop >= h - 1 or xs.stop >= w - 1
        boxes.append((xs.start, ys.start, xs.stop, ys.stop, touches_edge, area, max(bw / bh, bh / bw)))

    if not boxes:
        return rgb_image

    interior = [b for b in boxes if not b[4]]
    if len(interior) >= 2:
        boxes = interior

    # 过滤掉面积过小或细长条状的孤立噪声/表头残片，避免拉偏主体外接框
    if len(boxes) >= 3:
        med_area = float(np.median([b[5] for b in boxes]))
        filtered = [b for b in boxes if b[5] >= 0.35 * med_area and b[6] <= 1.75]
        if len(filtered) >= 2:
            boxes = filtered

    non_square = max(w / h, h / w) > 1.20
    if not (has_lines or non_square or len(boxes) >= 4):
        return rgb_image

    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes)
    y1 = max(b[3] for b in boxes)
    bw, bh = x1 - x0, y1 - y0
    if bw < 6 or bh < 6:
        return rgb_image

    # 用背景中值颜色填充成正方形并保留适当留白，保持 2×3 盲文点阵长宽比例不变形
    bg_mask = ~fg
    if bg_mask.any():
        bg_rgb = tuple(int(round(v)) for v in np.median(arr[bg_mask], axis=0))
    else:
        bg_rgb = (255, 255, 255)

    crop = rgb_image.crop((x0, y0, x1, y1))
    side = max(bw, bh)
    pad = max(2, int(round(side * 0.16)))
    canvas_size = side + 2 * pad
    canvas = Image.new("RGB", (canvas_size, canvas_size), bg_rgb)
    ox = (canvas_size - bw) // 2
    oy = (canvas_size - bh) // 2
    canvas.paste(crop, (ox, oy))
    return canvas


def _english_cell(grid):
    # Validate point positions only. The network still predicts the letter.
    positions = ''.join(str(i+1) for i, value in enumerate(grid.T.flat) if value)
    return positions in '1 12 14 145 15 124 1245 125 24 245 13 123 134 1345 135 1234 12345 1235 234 2345 136 1236 2456 1346 13456 1356'.split()


def _render_cell(active):
    from PIL import ImageDraw
    if not _english_cell(active):
        return None
    out = Image.new('RGB',(120,160),'white')
    draw = ImageDraw.Draw(out)
    for i,j in np.ndindex(3,2):
        x,y = 35+50*j,30+50*i
        draw.ellipse((x-14,y-14,x+14,y+14),fill='black' if active[i,j] else '#cccccc')
    return out


def _size_cell(sample):
    # Some charts mark inactive positions with smaller black dots.
    gray = sample.convert('L')
    if np.percentile(np.asarray(gray), 90) < 180:
        return None
    dots = _dot_components(gray.point(lambda v: 0 if v < 128 else 255).convert('RGB'))
    if len(dots) != 6:
        return None
    ordered = sorted(dots, key=lambda t: t[1])
    grid = np.array([sorted(ordered[i:i+2]) for i in (0, 2, 4)])
    x, y, d = grid.transpose(2, 0, 1)
    sizes = np.sort(d.ravel())
    cut = 1 + np.argmax(sizes[1:] / sizes[:-1])
    low, high = sizes[:cut], sizes[cut:]
    if high[0] < 1.55 * low[-1] or low[-1] > 1.4 * low[0] or high[-1] > 1.3 * high[0]:
        return None
    gaps = np.r_[np.diff(x,axis=1).ravel(), np.diff(y,axis=0).ravel()]
    pitch = np.median(gaps)
    if gaps.min() < .75*pitch or gaps.max() > 1.3*pitch or not .3*pitch <= high[-1] <= 1.07*pitch:
        return None
    if np.ptp(x,axis=0).max() > .18*pitch or np.ptp(y,axis=1).max() > .18*pitch:
        return None
    if any(gray.getpixel((round(cx),round(cy))) >= 128 for cx,cy,_ in dots):
        return None
    return _render_cell(d >= high[0])


def _clean_dark_cell(image):
    # Retry only rejected images. A dark dot must be dark in all RGB channels.
    sample = image.convert('RGB')
    sample.thumbnail((256,256), Image.Resampling.LANCZOS)
    w,h = sample.size
    if min(w,h)<36 or not .45 <= w/h <= 1.5:
        return None
    rgb = np.asarray(sample)
    mask = rgb.max(axis=2)<120
    if not .008 < mask.mean() < .32:
        return None
    labels,n = ndimage.label(mask)
    if n>30:
        return None
    boxes = [b for i,b in enumerate(ndimage.find_objects(labels),1)
             if (labels[b]==i).sum()>=max(5,mask.size*.00065)]
    if len(boxes)==7:
        # One isolated side annotation may sit beyond the six dot positions.
        ordered = sorted(boxes,key=lambda b:b[1].start)
        for side in (ordered,ordered[::-1]):
            y,x = side[0]
            if x.stop-x.start > w*.23 or y.stop-y.start > h*.35:
                continue
            rest = side[1:]
            if x.stop>min(b[1].start for b in rest) and x.start<max(b[1].stop for b in rest):
                continue
            clean = mask.copy()
            clean[y,x] = False
            cell = _size_cell(Image.fromarray(np.where(clean,0,255).astype('uint8')).convert('RGB'))
            if cell is not None:
                return cell
    # Require dark dots spanning both columns and all three rows on colored charts.
    if 3<=len(boxes)<=5 and (np.ptp(rgb,axis=2)>60).mean()>.02:
        clean = Image.fromarray(np.where(mask,0,255).astype('uint8')).convert('RGB')
        dots = _dot_components(clean)
        if len(dots)!=len(boxes) or not _has_braille_grid(dots):
            return None
        active = np.zeros((3,2),dtype=bool)
        for x,y,d in dots:
            i,j=int(3*y/h),int(2*x/w)
            if abs(x/w-(j+.5)/2)>.12 or abs(y/h-(i+.5)/3)>.12 or active[i,j]:
                return None
            active[i,j]=True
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


def prepare_input(image):
    card, valid = _prepare_standard(image)
    if valid or image.size == (28,28):
        return card,valid
    card = _clean_dark_cell(image)
    if card is None:
        card = _outlined_grid(image)
    return card,card is not None


def _prepare_standard(image):
    if image.size == (28,28):
        return None, _visual_braille_check(image)['ok']
    card = extract_card(image)
    if card is not None:
        return card, True
    # A complete plain cell has no placeholder dots. Preserve margins.
    sample = image.copy()
    sample.thumbnail((256,256), Image.Resampling.LANCZOS)
    w,h = sample.size
    sized = _size_cell(sample) if .45 <= w/h <= 1.35 else None
    if sized is not None:
        return sized, True
    dots = _dot_components(sample)
    if not _has_braille_grid(dots) or not .45 <= w/h <= 1.35:
        return None, False
    active = np.zeros((3,2),dtype=bool)
    if len(dots)==6:
        ordered = sorted(dots,key=lambda t:t[1])
        colors = np.array([[sample.getpixel((round(x),round(y))) for x,y,d in sorted(ordered[i:i+2])] for i in (0,2,4)],dtype=float)
        ink = 255-colors.min(axis=2)
        if np.ptp(ink)<45:
            return None,False
        card = _render_cell(ink>(ink.min()+ink.max())/2)
        return card,card is not None
    for x,y,d in dots:
        u,v = (x+.5)/w,(y+.5)/h
        if abs(u-.5)<.09 or abs(v-1/3)<.045 or abs(v-2/3)<.045 or not .06<=d/w<=.48:
            return None,False
        i,j=int(v*3),int(u*2)
        if active[i,j]:
            return None,False
        active[i,j]=True
    card = _render_cell(active)
    return card,card is not None


def extract_card(image):
    """Locate one 2 by 3 grid with outlined placeholders, ignoring headers."""
    from PIL import ImageDraw
    sample = image.convert('L')
    sample.thumbnail((480,480))
    a = np.asarray(sample)
    if min(a.shape)<36:
        return None
    for level in (.48,.63,.35):
        mask = a < np.percentile(a,90)*level
        labels,n = ndimage.label(mask)
        dots = []
        for idx,box in enumerate(ndimage.find_objects(labels),1):
            y,x = box
            h,w = y.stop-y.start,x.stop-x.start
            if min(h,w)<max(5,min(a.shape)*.075) or not .77<w/h<1.3:
                continue
            part = labels[box]==idx
            if not .59<ndimage.binary_fill_holes(part).mean()<.91:
                continue
            core = part[h//3:(2*h+2)//3,w//3:(2*w+2)//3].mean()
            if core<.15 or core>.85:
                dots.append((x.start+w/2,y.start+h/2,(h+w)/2,core>.85))
        if not 6<=len(dots)<=8:
            continue
        for offset in range(len(dots)-5):
            group = sorted(dots,key=lambda d:d[1])[offset:offset+6]
            rows = [sorted(group[i:i+2]) for i in (0,2,4)]
            grid = np.array(rows)
            d = grid[:,:,2].mean()
            if np.ptp(grid[:,:,2])>.29*d or np.ptp(grid[:,:,0],axis=0).max()>.18*d or np.ptp(grid[:,:,1],axis=1).max()>.18*d:
                continue
            gaps = np.r_[np.diff(grid[:,:,0],axis=1).flatten(),np.diff(grid[:,:,1],axis=0).flatten()]
            if gaps.min()<.96*d or gaps.max()>2.6*d or not 1<=grid[:,:,3].sum()<=5:
                continue
            return _render_cell(grid[:,:,3])
    return None

def _dot_components(rgb_image):
    """Find round marks against a light background after a bounded resize."""
    sample = rgb_image.copy()
    sample.thumbnail((256, 256), Image.Resampling.LANCZOS)
    arr = np.asarray(sample, dtype=np.float32)
    gray = arr.mean(axis=2)
    chroma = np.ptp(arr, axis=2)
    background = float(np.percentile(gray, 90))
    mask = ((background - gray) > 20) | (chroma > 45)
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3)))
    dots = []
    for index, box in enumerate(ndimage.find_objects(labels), 1):
        ys, xs = box
        height, width = ys.stop - ys.start, xs.stop - xs.start
        region = labels[box] == index
        area = int(region.sum())
        if area < max(4, gray.size * 0.0008):
            continue
        fill = area / (height * width)
        if not (0.65 <= width / height <= 1.55 and 0.53 <= fill <= 0.94):
            return []
        dots.append((
            (xs.start + xs.stop - 1) / 2,
            (ys.start + ys.stop - 1) / 2,
            (width + height) / 2,
        ))
    return dots


def _axis_positions(values, tolerance):
    """Group the measured dot centers into columns or rows."""
    groups = []
    for value in sorted(values):
        if not groups or value - np.mean(groups[-1]) > tolerance:
            groups.append([])
        groups[-1].append(value)
    return np.array([np.mean(group) for group in groups])


def _has_braille_grid(dots):
    """Check that visible marks fit a single cell for optional screening."""
    if not 1 <= len(dots) <= 6:
        return False
    x, y, diameters = np.asarray(dots).T
    diameter = np.median(diameters)
    if diameters.max() > 1.45 * diameters.min():
        return False
    columns = _axis_positions(x, 0.32 * diameter)
    rows = _axis_positions(y, 0.32 * diameter)
    if len(columns) > 2 or len(rows) > 3:
        return False
    if len(columns) == 2 and not 1.15 <= np.diff(columns)[0] / diameter <= 4:
        return False
    gaps = np.diff(rows) / diameter
    if np.any((gaps < 1.15) | (gaps > 6)):
        return False
    if len(rows) == 3 and (gaps.max() > 1.3 * gaps.min() or gaps.max() > 4):
        return False
    occupied = {
        (int(np.argmin(abs(columns - cx))), int(np.argmin(abs(rows - cy))))
        for cx, cy in zip(x, y)
    }
    return len(occupied) == len(dots)


def _visual_braille_check(rgb_image):
    """Screen for dot structure while allowing saturated ink and high contrast."""
    native_size = rgb_image.size == (28, 28)
    structured = _has_braille_grid(_dot_components(rgb_image))
    arr = np.asarray(rgb_image.resize(cfg.IMAGE_SIZE, Image.Resampling.BILINEAR), dtype=np.float32)
    gray = arr.mean(axis=2)
    chroma = np.ptp(arr, axis=2)
    gray_std = float(gray.std())
    bg = float(np.percentile(gray, 90))
    ink = (gray < bg - 20) | (chroma > 45)
    dark_frac = float(ink.mean())
    w, h = rgb_image.size

    reasons = []
    if not structured:
        # Dataset photos can have textured backgrounds, shifted or clipped dots.
        # Allow those native images if they still have sparse, low-complexity ink.
        dense_edges = any(
            np.mean(np.count_nonzero(np.diff(ink, axis=axis), axis=axis) > 12) > 0.05
            for axis in (0, 1)
        )
        native_gray = np.asarray(rgb_image.convert("L"))
        gray_tones = np.mean((native_gray > 15) & (native_gray < bg - 10))
        plausible_native = (
            native_size and 0.01 <= dark_frac <= 0.40 and gray_tones >= 0.03 and not dense_edges
        )
        if not plausible_native:
            reasons.append("未检测到单个盲文字符的圆形点阵，请裁剪到单字")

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

    def __init__(self, exp_name=None, models_dir=cfg.MODELS_DIR, results_dir=cfg.RESULTS_DIR, device=None, screening=False):
        self.screening = screening
        if device is None:
            gpu = paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0
            device = "gpu:0" if gpu else "cpu"
        paddle.set_device(device)
        self.device = paddle.device.get_device()
        self.models_dir = Path(models_dir)
        self.transform = build_transforms(training=False)

        available = list_available_experiments(self.models_dir, results_dir)
        if not available:
            raise FileNotFoundError(f"{self.models_dir} 中未找到已保存的 *_best.pdparams 模型权重")

        if exp_name is None:
            chosen = available[0]
        else:
            if exp_name.lower().endswith("_best"):
                family = exp_name[0].upper()
                rep = representatives({code: meta for code, meta, _ in available
                                       if meta.get("protocol") == PROTOCOL})
                exp_name = rep.get(family, exp_name)
            matches = [item for item in available if item[0] == exp_name]
            if not matches:
                raise FileNotFoundError(f"未找到实验 {exp_name} 的权重文件")
            chosen = matches[0]

        self.exp_name, self.meta, self.weights_path = chosen
        conf = self.meta["config"]
        self.class_names = tuple(self.meta.get("class_names", cfg.CLASS_NAMES))

        # 推理时无需下载 ImageNet 预训练底座（pretrained=False），随后直接加载本地最优权重。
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
        self.model.set_state_dict(paddle.load(str(self.weights_path)))
        self.model.eval()

        # 挂钩记录分类头输入向量，用于后续计算特征空间余弦相似度（OOD 检测）。
        self._feat_buffer = []
        head = _classifier_head_layer(self.model, conf["model"])
        self._hook_handle = head.register_forward_post_hook(
            lambda _layer, inputs, _output: self._feat_buffer.append(inputs[0].numpy()[0])
        )
        self.ood_calib = self._load_or_build_ood_calib() if screening else None

    @paddle.no_grad()
    def _forward_with_feature(self, rgb_image):
        self._feat_buffer.clear()
        prepared = _center_crop_foreground(rgb_image)
        tensor = self.transform(prepared).unsqueeze(0)
        logits = self.model(tensor).numpy()[0]
        feat = self._feat_buffer[0]
        return feat, logits

    def _load_or_build_ood_calib(self):
        """使用验证集首次标定该模型的各类特征质心与阈值，并缓存到 models/<exp>_ood_calib.json。"""
        calib_path = self.models_dir / f"{self.exp_name}_ood_calib.json"
        if calib_path.is_file():
            data = json.loads(calib_path.read_text(encoding="utf-8"))
            data["centroids"] = np.asarray(data["centroids"], dtype=np.float32)
            return data

        if not cfg.VAL_DIR.is_dir():
            return None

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

        all_feats, all_norms, all_max_logits = [], [], []
        for idx, p in val_samples:
            with Image.open(p) as img:
                feat, logits = self._forward_with_feature(img.convert("RGB"))
            norm = float(np.linalg.norm(feat))
            class_vecs[idx].append(feat / (norm + 1e-12))
            all_feats.append((idx, feat / (norm + 1e-12)))
            all_norms.append(norm)
            all_max_logits.append(float(logits.max()))

        centroids = np.stack([np.mean(vecs, axis=0) for vecs in class_vecs]).astype(np.float32)
        centroids /= np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-12
        val_sims = [float((centroids @ unit_f).max()) for _, unit_f in all_feats]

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
        calib_path.write_text(json.dumps(calib, ensure_ascii=False, indent=2), encoding="utf-8")
        calib["centroids"] = centroids
        return calib

    @paddle.no_grad()
    def predict(self, image_path, top_k=5, *, prepared_card=None):
        """执行单张盲文识别，并联合视觉结构+深度特征判定是否为有效盲文图像。"""
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"图像不存在：{path}")

        t0 = time.perf_counter()
        with Image.open(path) as img:
            rgb = img.convert("RGB")

        if prepared_card is not None:
            rgb = prepared_card
        vis = _visual_braille_check(rgb) if self.screening else {"reasons": []}
        feat, logits = self._forward_with_feature(rgb)
        shifted = logits - logits.max()
        probs = np.exp(shifted) / np.exp(shifted).sum()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        feat_norm = float(np.linalg.norm(feat))
        max_logit = float(logits.max())
        cos_sim = None
        reasons = list(vis["reasons"])

        # ?????????????????????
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

        is_braille = len(reasons) == 0
        ood_reason = "；".join(reasons) if reasons else ("未启用输入筛查" if not self.screening else "通过盲文点阵视觉与深度特征一致性校验")

        top_indices = np.argsort(-probs)[:top_k]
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


MIN_CONFIDENCE = 0.70
HIGH_CONFIDENCE = 0.90

def confidence_level(value):
    # Match float32 at threshold boundaries. Preserve raw results for evaluation.
    score = np.float32(value)
    if not np.isfinite(score) or score < np.float32(MIN_CONFIDENCE):
        return "reject"
    return "review" if score < np.float32(HIGH_CONFIDENCE) else "normal"


def format_result(res):
    """格式化打印单张预测摘要；对分布外/非盲文图像显式标出警告原因。"""
    if not res["is_braille"]:
        return f"[{Path(res['image_path']).name}]  筛查未通过，请选择单个英文盲文字符的图片。"
    level = confidence_level(res["confidence"])
    if level == "reject":
        return f"最高置信度低于 {MIN_CONFIDENCE:.0%}，无法可靠识别，请重新输入图片。"
    notice = "置信度较低，请核对。 " if level == "review" else ""
    top_str = "  |  ".join(f"{item['letter_upper']}:{item['prob']:.2%}" for item in res["top_k"])
    return (
        f"[{Path(res['image_path']).name}]  [盲文]  "
        f"{notice}预测={res['pred_cn']} ({res['pred_upper']})  "
        f"置信度={res['confidence']:.2%}  "
        f"耗时={res['latency_ms']:.1f}ms  "
        f"Top5=[{top_str}]"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp-name", help="指定实验编号（如 S10）或系列最佳别名（如 S_best）")
    parser.add_argument("--image", type=Path, help="对单张任意路径的图像进行预测与盲文有效性校验")
    parser.add_argument("--batch-demo", action="store_true", help="批量预测 demo_samples/ 下全部示例图像")
    args = parser.parse_args(argv)

    predictor = BraillePredictor(exp_name=args.exp_name)
    print(f"已加载模型：{predictor.exp_name} ({predictor.meta['model']})  "
          f"val_acc={predictor.meta.get('best_val_acc', 0):.2%}  设备={predictor.device}")

    if args.image is not None:
        res = predictor.predict(args.image)
        print(format_result(res))
        return

    sample_paths = sorted(cfg.DEMO_DIR.glob("*.jpg"))
    if not sample_paths:
        raise FileNotFoundError(f"{cfg.DEMO_DIR} 下没有示例图片，请先运行 prepare_dataset.py")
    print(f"正在批量测试 {len(sample_paths)} 张演示样本：")
    for p in sample_paths:
        res = predictor.predict(p)
        print(" ", format_result(res))


if __name__ == "__main__":
    main()
