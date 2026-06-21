import argparse
import csv


DEFAULT_BINS = [(0.0, 0.45), (0.45, 0.60), (0.60, 0.75), (0.75, 1.01)]


def bin_label(low, high):
    if high >= 1.01:
        return f"{low:.2f}-1.00"
    return f"{low:.2f}-{high:.2f}"


def main():
    parser = argparse.ArgumentParser(
        description="Summarize confidence calibration from prediction exports."
    )
    parser.add_argument(
        "predictions_csv",
        help="CSV with true_label, predicted_label, and confidence columns.",
    )
    args = parser.parse_args()

    with open(args.predictions_csv, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        raise SystemExit("No rows found.")

    required = {"true_label", "predicted_label", "confidence"}
    missing = required - set(rows[0])
    if missing:
        raise SystemExit(f"Missing required columns: {sorted(missing)}")

    print("| Confidence bin | Count | Accuracy |")
    print("|---|---:|---:|")
    for low, high in DEFAULT_BINS:
        in_bin = []
        for row in rows:
            confidence = float(row["confidence"])
            if low <= confidence < high:
                in_bin.append(row)

        if not in_bin:
            print(f"| {bin_label(low, high)} | 0 | n/a |")
            continue

        correct = sum(
            row["true_label"] == row["predicted_label"]
            for row in in_bin
        )
        accuracy = correct / len(in_bin)
        print(f"| {bin_label(low, high)} | {len(in_bin)} | {accuracy:.3f} |")


if __name__ == "__main__":
    main()
