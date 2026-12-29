import sys
from pathlib import Path
from experiment_ids import records, representatives
from predict_demo import BraillePredictor

# 命令行用法：python compare.py 图片路径。主程序把同一张图交给两个系列各自的代表模型。
if __name__ == "__main__":
    # sys.argv[1] 是用户给的第一个参数；image 是对应的文件路径。
    image = Path(sys.argv[1])
    print("输入图片", image.name)
    # results 目录在本脚本旁边。records 读实验记录，representatives 依验证集成绩选代表，code 是代表编号。
    for code in representatives(records(Path(__file__).parent / "results")).values():
        # predictor 按编号载入所需模型和权重，固定在 CPU 上推理。
        predictor = BraillePredictor(exp_name=code, device="cpu")
        # result 存这张图的预测结果；pred_upper 是大写字母，confidence 是该候选的 Softmax 分数。
        result = predictor.predict(image)
        # 按「编号、模型名、预测字母、分数」打印。小数 p 显示成 100p%，保留两位小数。
        print(code, predictor.meta["model"], result["pred_upper"], format(result["confidence"], ".2%"))
