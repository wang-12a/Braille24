"""盲文训练集在线增强。所有图像操作只在内存中进行。"""

import random

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

# 英文盲文标准点位，按左列 1–3、右列 4–6 编号。
# DOTS 按 a 到 z 存标准点位，例如 DOTS[1] = '12'，对应 b 的 1、2 号点。
DOTS = (
    "1", "12", "14", "145", "15", "124", "1245", "125", "24", "245",
    "13", "123", "134", "1345", "135", "1234", "12345", "1235", "234", "2345",
    "136", "1236", "2456", "1346", "13456", "1356",
)
# INKS 是随机选用的墨色，WHITE 是背景色；颜色用 RGB 三元组表示。
INKS = ((0, 0, 0), (35, 35, 35), (62, 62, 62), (0, 128, 255), (0, 102, 255))
WHITE = (255, 255, 255)


# 用整数标签 label 查标准点位，以 ink 为有效点颜色，画一张 112×112 的 RGB 印刷体盲文图并返回。
def _printed_cell(label, ink):
    # 训练标签只用于生成同一字母的印刷字体视图，避免给偏移或旋转的
    # 原照片套固定坐标、误把浅色有效点当空位。所有字母共用几何分布。
    # canvas 是白底图；draw 用来在图上画圆。
    canvas = Image.new("RGB", (112, 112), WHITE)
    draw = ImageDraw.Draw(canvas)
    # dx、dy 分别是两列间距和相邻两行间距；cx、cy 是点阵中心，每次随机偏移一点。
    dx = random.uniform(25, 51)
    dy = random.uniform(29, 39)
    cx = 56 + random.uniform(-10, 10)
    cy = 56 + random.uniform(-9, 9)
    # radius 是点半径，等于较短的间距乘以 0.22～0.36。placeholders 决定要不要画浅灰空位，gray 是空位灰度。
    radius = min(dx, dy) * random.uniform(0.22, 0.36)
    placeholders = random.random() < 0.66
    gray = random.randint(182, 230)
    # column 是列号 0～1，row 是行号 0～2。点编号 = 1 + 3×列号 + 行号；active 表示这点是否属于该字母。
    for column in range(2):
        for row in range(3):
            active = str(1 + 3 * column + row) in DOTS[label]
            if active or placeholders:
                # x、y 是点的中心坐标：左右放在 cx ± dx/2，三行放在 cy−dy、cy、cy+dy。
                x = cx + (column - 0.5) * dx
                y = cy + (row - 1) * dy
                # PIL 用左上角和右下角定圆的外框。有效点填 ink，空位填 (gray, gray, gray)。
                draw.ellipse((x-radius, y-radius, x+radius, y+radius),
                             fill=ink if active else (gray,) * 3)
    return canvas


# 输入 RGB 图 image 和标签 label，输出一张同标签的增强图。printed_probability 只在进入强增强分支后才决定是否重画。
def augment(image, label, printed_probability=0.68, photo_color_probability=1.0):
    """保留点位拓扑，只在 train 的 __getitem__ 中调用。"""
    # 28% 接近原分布，只轻微调整亮度和亚像素位置。
    if random.random() < 0.28:
        # 亮度系数从 0.97～1.03 取；rotate 的角度是 0，因此这里只用它做不超过 0.35 像素的平移，露出的区域填白。
        return ImageEnhance.Brightness(image).enhance(random.uniform(0.97, 1.03)).rotate(
            0, resample=Image.Resampling.BILINEAR,
            translate=(random.uniform(-0.35, 0.35), random.uniform(-0.35, 0.35)),
            fillcolor=WHITE,
        )

    # ink 是这次选的墨色；印刷体分支从点位表重画，另一支沿用原照片的点。
    ink = random.choice(INKS)
    if random.random() < printed_probability:
        image = _printed_cell(label, ink)
    else:
        # 原照片上保留点的轮廓和纹理。用亮度映射染色，白背景保持中性。
        # gray 是每个像素的灰度；bg 用灰度的第 90 百分位估计浅色背景，下限设为 1。
        gray = np.asarray(image.convert("L"), dtype=np.float32)
        bg = max(1, np.percentile(gray, 90))
        # alpha 是染色强度。背景与像素的亮度差除以 P90−P5（分母至少 28），再夹到 0～1。
        alpha = np.clip((bg - gray) / max(28, bg - np.percentile(gray, 5)), 0, 1)
        # 每个通道都算 RGB = 255 − alpha × (255 − ink)。alpha=0 保持白色；alpha=1 则是墨色。
        rgb = 255 - alpha[..., None] * (255 - np.asarray(ink))
        image = Image.fromarray(rgb.round().astype(np.uint8))

    # 保留 2 列 × 3 行的次序。禁止水平和垂直翻转。
    # w、h 是当前图的宽、高。下面的 photo_color_probability 只参与选补边上限，在这里不拿它抽签决定是否染色。
    w, h = image.size
    # ?????????????????????????????
    max_pad = 0.14 if w > 28 or photo_color_probability == 1.0 else 0.05
    # 四边各随机补 0～max_pad×w 个像素并四舍五入。padded 是补边后的白底图，原图贴在 (left, top)。
    left, top, right, bottom = [round(w * random.uniform(0, max_pad)) for _ in range(4)]
    padded = Image.new("RGB", (w+left+right, h+top+bottom), WHITE)
    padded.paste(image, (left, top))
    # 在补边后的画布上旋转 ±8°，再平移：横向最多 0.03×w，纵向最多 0.03×h。
    image = padded.rotate(random.uniform(-8, 8), resample=Image.Resampling.BILINEAR,
                          translate=(random.uniform(-0.03, 0.03)*w,
                                     random.uniform(-0.03, 0.03)*h), fillcolor=WHITE)
    # 缩回处理前的宽高。然后随机调整对比度（0.92～1.08 倍）和亮度（0.94～1.04 倍）。
    image = image.resize((w, h), Image.Resampling.LANCZOS)
    image = ImageEnhance.Contrast(image).enhance(random.uniform(0.92, 1.08))
    image = ImageEnhance.Brightness(image).enhance(random.uniform(0.94, 1.04))
    # 先以 30% 概率做轻微模糊，半径按宽度 w 缩放。这条分支直接返回。
    if random.random() < 0.3:
        return image.filter(ImageFilter.GaussianBlur(random.uniform(0.004, 0.013)*w))
    # 没模糊时，再独立抽一次 30% 概率加噪声。pixels 是浮点 RGB 像素，noise 是均值 0、标准差 2 的噪声，每个像素的三个通道共用一个噪声值。
    if random.random() < 0.3:
        pixels = np.asarray(image, dtype=np.float32)
        noise = np.random.normal(0, 2, (*pixels.shape[:2], 1))
        # 新像素 = 旧像素 + noise，先限制在 0～255，再存回 8 位 RGB。
        return Image.fromarray(np.clip(pixels + noise, 0, 255).astype(np.uint8))
    return image
