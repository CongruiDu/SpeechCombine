import json
import argparse
from utils import Evaluator

def main():
    parser = argparse.ArgumentParser(description="Evaluate model performance on the Emphasis Assessment task.")
    parser.add_argument("--pred_file", type=str, required=True, help="Path to the JSONL file containing model predictions.")
    args = parser.parse_args()

    data = []
    with open(args.pred_file, "r") as f:
        for line in f:
            data.append(json.loads(line))
    evaluator = Evaluator()
    for item in data:
        if "pred" not in item:
            evaluator.add_case("", item["answer"])
        else:
            evaluator.add_case(item["pred"], item["answer"])
    metrics = evaluator.compute_metrics()
    print("Evaluation Results:", metrics)

if __name__ == "__main__":
    main()