import sys
from pathlib import Path
from experiment_ids import records, representatives
from predict_demo import BraillePredictor

if __name__ == "__main__":
    image = Path(sys.argv[1])
    print("输入图片", image.name)
    for code in representatives(records(Path(__file__).parent / "results")).values():
        predictor = BraillePredictor(exp_name=code, device="cpu")
        result = predictor.predict(image)
        print(code, predictor.meta["model"], result["pred_upper"], format(result["confidence"], ".2%"))
