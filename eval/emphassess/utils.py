import re
import jsonlines


class Evaluator:
    def __init__(self):
        self.tp = 0  # True Positives
        self.fp = 0  # False Positives
        self.fn = 0  # False Negatives

    def add_case(self, pred_list, ground_truth_list):
        preds = set(pred_list)
        gts = set(ground_truth_list)

        tp_count = len(preds.intersection(gts))
        self.tp += tp_count
        self.fp += len(preds - gts)
        self.fn += len(gts - preds)

    def compute_metrics(self):
        precision = self.tp / (self.tp + self.fp) if (self.tp + self.fp) > 0 else 0
        recall = self.tp / (self.tp + self.fn) if (self.tp + self.fn) > 0 else 0
        f1 = (
            2 * (precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0
        )

        return {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }


def extract_emphasized_words(model_output):

    pattern = r"Emphasized words?(?:\(s\))?:\s*(.*)"

    match = re.search(pattern, model_output, re.IGNORECASE)

    if match:
        content = match.group(1).strip()

        raw_words = re.split(r"[,，\s]+", content)

        words = [w.strip(".,!?;:\"'") for w in raw_words]

        return [w for w in words if w]

    return []


def construct_question(data_path):
    with jsonlines.open(data_path) as reader:
        data = list(reader)
    questions = []
    for item in data:
        answers = []
        for ans in item["gold_emphasis"]:
            answers.append(item["src_sentence"][ans])
        if item["id"].startswith("ex04"):
            questions.append(
                {
                    "input_audio": item["id"] + ".wav",
                    "question": "Which word(s) in the audio clip are emphasized?",
                    "answer": answers,
                }
            )

    return questions
