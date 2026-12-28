# 英文盲文识别 · 双模型对照

基于 PaddlePaddle 的 A–Z 单字符分类。测试集共 234 张，AlexNet E02 识别正确 232 张，ResNet50 S06 识别正确 234 张。结果仅适用于本次划分。数据来源为 [Braille Character Dataset](https://www.kaggle.com/datasets/shanks0465/braille-character-dataset)。

## 在 Windows 上运行

1. 下载并解压 [项目源码](https://github.com/wang-12a/Braille24/archive/refs/tags/v1.0.0.zip)。
2. 从 [权重下载页](https://github.com/wang-12a/Braille24/releases/tag/v1.0.0) 下载 E01-E06.zip、E07-E12.zip 和 S01-S12.zip。全部解压到 gui_demo.py 所在目录，合并 models 文件夹，保留原有 JSON。确认 models 下共有 24 个 pdparams 文件。Pretrained.zip 仅供训练，解压到同一目录得到 cache 文件夹。各包校验值见 SHA256SUMS。
3. 安装含 Tk 的 64 位 Python 3.11。在项目根目录打开 PowerShell，首次运行执行以下命令。之后可双击启动盲文答辩.cmd。

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install paddlepaddle==3.3.0 numpy Pillow scipy matplotlib
.\run_gui_demo.bat
~~~

按 F3 选择 E02 或 S06，点击「混淆矩阵与错例」查看测试结果。外部图片仅支持单个英文盲文字符。


## 实验设计
沿用 Braille50 的 E01–E12 数据与权重，S01–S12 从 ImageNet 预训练权重重新微调。相同编号与旧 S 系列的结果不可混用。两个系列共用 1092/234/234 划分、224×224、50 轮、种子 42、交叉熵与余弦退火。仅训练阶段使用在线增强。
01 对照采用 AdamW，学习率 0.0001，批大小 32，权重衰减 0.0001，ReLU。AlexNet 自带 Dropout 设 0.15，ResNet50 无额外 Dropout。
02/03 学习率减半或翻倍，04 改 Adam，05 同时改 Momentum 与学习率 0.001，06/07 批大小 16/64，10 改 LeakyReLU，11 标签平滑 0.05。
08/09 对 AlexNet 使用 Dropout 0.1/0.35，对 ResNet50 使用权重衰减 0.00001/0.001。12 使用 Adam 配合 08 设置。两种正则机制强度不能等同。05、12 为组合实验。
先比较 E01/S01 的验证表现，再对照各组与本系列 01 的变化。各系列按最高验证准确率、最低验证损失、编号顺序选一组测试。测试集已在旧实验使用，单种子结果不能证明普遍优劣。外部演示会进行点阵合法性检查和图像标准化，独立于数据集评估。

## 演示
F5 项目概览，F2 结构，F3 曲线，F4 实验对比，F6 基准和最优对比，F1 本地预测，F11 全屏。F6 的 CPU 值为单线程预热 5 张后预测 234 张的中位耗时，不含界面筛查与权重加载。
