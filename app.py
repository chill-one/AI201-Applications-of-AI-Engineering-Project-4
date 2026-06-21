import argparse
from pathlib import Path

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


DEFAULT_LABELS = [
    "Evidence-backed analysis",
    "Reasoned football take",
    "Unsubstantiated hot take",
    "Banter or meta reaction",
]


def normalize_id2label(id2label):
    labels = {}
    for key, value in id2label.items():
        labels[int(key)] = value
    return labels


def resolve_model_dir(model_dir):
    model_path = Path(model_dir).expanduser()
    local_path_prefixes = (".", "/", "~")

    if model_path.exists():
        if not model_path.is_dir():
            raise NotADirectoryError(
                f"Model path exists but is not a directory: {model_path}"
            )
        return str(model_path.resolve())

    if model_dir.startswith(local_path_prefixes):
        raise FileNotFoundError(
            f"Saved model directory not found: {model_path}\n"
            "Export the fine-tuned model from your notebook first, or pass the "
            "correct folder with --model-dir.\n\n"
            "Expected notebook save commands:\n"
            "  model.save_pretrained('fine_tuned_soccer_model')\n"
            "  tokenizer.save_pretrained('fine_tuned_soccer_model')"
        )

    return model_dir


def build_classifier(model_dir):
    model_dir = resolve_model_dir(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()

    id2label = getattr(model.config, "id2label", None) or {}
    if id2label:
        labels = normalize_id2label(id2label)
    else:
        labels = {index: label for index, label in enumerate(DEFAULT_LABELS)}

    def classify(text):
        text = text.strip()
        if not text:
            return {}, "Enter a post or comment to classify."

        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=256,
        )
        with torch.no_grad():
            logits = model(**inputs).logits[0]
            probabilities = torch.softmax(logits, dim=0).tolist()

        scores = {
            labels.get(index, f"label_{index}"): float(probability)
            for index, probability in enumerate(probabilities)
        }
        predicted_label = max(scores, key=scores.get)
        confidence = scores[predicted_label]
        summary = f"Predicted: {predicted_label}\nConfidence: {confidence:.3f}"
        return scores, summary

    return classify


def main():
    parser = argparse.ArgumentParser(
        description="Run a simple interface for the soccer comment classifier."
    )
    parser.add_argument(
        "--model-dir",
        default="./fine_tuned_soccer_model",
        help="Path to the saved Hugging Face fine-tuned model directory.",
    )
    parser.add_argument(
        "--server-port",
        type=int,
        default=None,
        help="Optional Gradio port. Use this if the default 7860-7959 range is busy.",
    )
    args = parser.parse_args()

    try:
        classify = build_classifier(args.model_dir)
    except (FileNotFoundError, NotADirectoryError) as error:
        parser.exit(2, f"{error}\n")

    demo = gr.Interface(
        fn=classify,
        inputs=gr.Textbox(
            label="r/soccer post or comment",
            lines=6,
            placeholder="Paste a public r/soccer post or comment here.",
        ),
        outputs=[
            gr.Label(label="Label confidence", num_top_classes=4),
            gr.Textbox(label="Top prediction"),
        ],
        title="r/soccer Comment Classifier",
        description=(
            "Classifies a comment as Evidence-backed analysis, Reasoned football "
            "take, Unsubstantiated hot take, or Banter/meta reaction."
        ),
        flagging_mode="never",
    )
    launch_kwargs = {}
    if args.server_port is not None:
        launch_kwargs["server_port"] = args.server_port

    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
