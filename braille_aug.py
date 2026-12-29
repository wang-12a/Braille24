"""盲文训练集在线增强。所有图像操作只在内存中进行。"""

# 【训练在线增强】random 用于随机选处理路线；np 计算亮度、颜色和噪声；PIL 操作画布。这份增强不写回原始图片。
import random

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

# 英文盲文标准点位，按左列 1–3、右列 4–6 编号。
# DOTS 的下标是字母标签 0–25；字符串中的每个数字表示对应点位有效。
DOTS = (
    "1", "12", "14", "145", "15", "124", "1245", "125", "24", "245",
    "13", "123", "134", "1345", "135", "1234", "12345", "1235", "234", "2345",
    "136", "1236", "2456", "1346", "13456", "1356",
)
# INKS 是可采样的 RGB 墨色，WHITE 用作背景与边缘填充。
INKS = ((0, 0, 0), (35, 35, 35), (62, 62, 62), (0, 128, 255), (0, 102, 255))
WHITE = (255, 255, 255)


# label 是整数类别，ink 是有效点颜色；本函数画标准点阵的随机印刷变体，而不是修补原图。
def _printed_cell(label, ink):
    # 训练标签只用于生成同一字母的印刷字体视图，避免给偏移或旋转的
    # 原照片套固定坐标、误把浅色有效点当空位。所有字母共用几何分布。
    # canvas 是 112×112 RGB 画布，draw 是画圆的工具。dx/dy 为列距/行距，cx/cy 为点阵中心，并加入平移扰动。
    canvas = Image.new("RGB", (112, 112), WHITE)
    draw = ImageDraw.Draw(canvas)
    dx = random.uniform(25, 51)
    dy = random.uniform(29, 39)
    cx = 56 + random.uniform(-10, 10)
    cy = 56 + random.uniform(-9, 9)
    # 圆半径按较小点距乘随机比例，避免独立增大到重叠。placeholders 决定是否画空位，gray 是空位圆灰度。
    radius = min(dx, dy) * random.uniform(0.22, 0.36)
    placeholders = random.random() < 0.66
    gray = random.randint(182, 230)
    # column=0/1 为左右列，row=0/1/2 为上下三行。1+3×column+row 得出标准点号，active 判断该点是否在标签定义里。
    for column in range(2):
        for row in range(3):
            active = str(1 + 3 * column + row) in DOTS[label]
            if active or placeholders:
                # 左右各减/加半列距，上下按 −1、0、1 行距定位；用中心±半径形成外接矩形。三通道相同的 gray 显示为灰色。
                x = cx + (column - 0.5) * dx
                y = cy + (row - 1) * dy
                draw.ellipse((x-radius, y-radius, x+radius, y+radius),
                             fill=ink if active else (gray,) * 3)
    return canvas


# image 是当前训练图；printed_probability 只决定余下分支是否模拟印刷。photo_color_probability 在现有代码中只参与后面的 padding 条件，并非逐次抽样染色。
def augment(image, label, printed_probability=0.68, photo_color_probability=1.0):
    """保留点位拓扑，只在 train 的 __getitem__ 中调用。"""
    # 28% 接近原分布，只轻微调整亮度和亚像素位置。
    # 以 0.28 概率直接走接近原图分支；亮度因子围绕 1 小幅波动，旋转角 0，只做 ±0.35 像素偏移。
    if random.random() < 0.28:
        return ImageEnhance.Brightness(image).enhance(random.uniform(0.97, 1.03)).rotate(
            0, resample=Image.Resampling.BILINEAR,
            translate=(random.uniform(-0.35, 0.35), random.uniform(-0.35, 0.35)),
            fillcolor=WHITE,
        )

    # 随机取墨色。印刷分支按 label 重画合法点阵；否则给原照片染色，并保持亮暗轮廓。
    ink = random.choice(INKS)
    if random.random() < printed_probability:
        image = _printed_cell(label, ink)
    else:
        # 原照片上保留点的轮廓和纹理。用亮度映射染色，白背景保持中性。
        # gray 是浮点灰度数组；bg 用第 90 百分位估计较亮的背景且不低于 1。第 5 百分位代表暗部，归一化分母最少取 28。
        gray = np.asarray(image.convert("L"), dtype=np.float32)
        bg = max(1, np.percentile(gray, 90))
        # alpha=(背景灰度−像素灰度)/对比尺度并裁到 [0,1]；亮背景接近 0，暗点接近 1。
        alpha = np.clip((bg - gray) / max(28, bg - np.percentile(gray, 5)), 0, 1)
        # [..., None] 给二维权重加通道轴。输出=白色−alpha×(白色−墨色)，即按权重在线性混合；四舍五入后存为 8 位 RGB。
        rgb = 255 - alpha[..., None] * (255 - np.asarray(ink))
        image = Image.fromarray(rgb.round().astype(np.uint8))

    # 保留 2 列 × 3 行的次序。禁止水平和垂直翻转。
    # w/h 是增强前当前图宽高；白边比例 max_pad 按图宽与配置选择。四边各独立采样，_ 表示不使用循环下标。
    w, h = image.size
    # ?????????????????????????????
    max_pad = 0.14 if w > 28 or photo_color_probability == 1.0 else 0.05
    left, top, right, bottom = [round(w * random.uniform(0, max_pad)) for _ in range(4)]
    # 新画布加上四边宽度，原图粘到 (left,top)。再随机小角旋转，平移量按原宽高乘 ±3%，空白填白。
    padded = Image.new("RGB", (w+left+right, h+top+bottom), WHITE)
    padded.paste(image, (left, top))
    image = padded.rotate(random.uniform(-8, 8), resample=Image.Resampling.BILINEAR,
                          translate=(random.uniform(-0.03, 0.03)*w,
                                     random.uniform(-0.03, 0.03)*h), fillcolor=WHITE)
    # 把图缩回原尺寸后微调对比和亮度。LANCZOS 是这步重采样方法。
    image = image.resize((w, h), Image.Resampling.LANCZOS)
    image = ImageEnhance.Contrast(image).enhance(random.uniform(0.92, 1.08))
    image = ImageEnhance.Brightness(image).enhance(random.uniform(0.94, 1.04))
    # 先有 30% 概率高斯模糊，半径按 w 缩放，走中立即返回；噪声只在没走模糊时再独立抽样。
    if random.random() < 0.3:
        return image.filter(ImageFilter.GaussianBlur(random.uniform(0.004, 0.013)*w))
    if random.random() < 0.3:
        # pixels 是浮点 RGB，noise 为每像素一个均值 0、标准差 2 的扰动且复用给三通道。相加后截到 [0,255] 再转 uint8。
        pixels = np.asarray(image, dtype=np.float32)
        noise = np.random.normal(0, 2, (*pixels.shape[:2], 1))
        return Image.fromarray(np.clip(pixels + noise, 0, 255).astype(np.uint8))
    return image
