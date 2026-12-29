# 答辩定位：命令行用同一张图比较各系列的验证赢家，不是统计完整测试集准确率。
import sys
from pathlib import Path
from experiment_ids import records, representatives
from predict_demo import BraillePredictor

# 直接运行时，argv[1] 是调用者实际传入的第一项参数，即图片路径；image.name 只显示文件名。
if __name__ == "__main__":
    image = Path(sys.argv[1])
    print("输入图片", image.name)
    # 先从脚本旁的 results 读取记录再挑各系列代表。code 是代表的实验编号。
    for code in representatives(records(Path(__file__).parent / "results")).values():
        # predictor 用 CPU 加载其权重；result 是当前图片的字母和置信信息。
        predictor = BraillePredictor(exp_name=code, device="cpu")
        result = predictor.predict(image)
        # pred_upper 是结果的大写字母；confidence 是 0～1 的得分，.2% 格式转换为保留两位小数的百分数。
        print(code, predictor.meta["model"], result["pred_upper"], format(result["confidence"], ".2%"))
