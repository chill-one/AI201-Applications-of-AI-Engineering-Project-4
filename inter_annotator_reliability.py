import argparse
import collections
import csv


def cohen_kappa(primary_labels, second_labels):
    if len(primary_labels) != len(second_labels):
        raise ValueError("Label lists must have the same length.")
    if not primary_labels:
        return 0.0

    total = len(primary_labels)
    observed = sum(
        primary == second
        for primary, second in zip(primary_labels, second_labels)
    ) / total

    primary_counts = collections.Counter(primary_labels)
    second_counts = collections.Counter(second_labels)
    labels = set(primary_counts) | set(second_counts)
    expected = sum(
        (primary_counts[label] / total) * (second_counts[label] / total)
        for label in labels
    )

    if expected == 1:
        return 1.0
    return (observed - expected) / (1 - expected)


def main():
    parser = argparse.ArgumentParser(
        description="Compute agreement for independently labeled examples."
    )
    parser.add_argument(
        "annotations_csv",
        help="CSV with label and second_label columns.",
    )
    args = parser.parse_args()

    with open(args.annotations_csv, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        raise SystemExit("No rows found.")

    required = {"label", "second_label"}
    missing = required - set(rows[0])
    if missing:
        raise SystemExit(f"Missing required columns: {sorted(missing)}")

    rows = [row for row in rows if row["label"] and row["second_label"]]
    primary_labels = [row["label"] for row in rows]
    second_labels = [row["second_label"] for row in rows]
    total = len(rows)
    agreements = sum(
        primary == second
        for primary, second in zip(primary_labels, second_labels)
    )
    percent_agreement = agreements / total if total else 0.0
    kappa = cohen_kappa(primary_labels, second_labels)

    print(f"Examples compared: {total}")
    print(f"Percent agreement: {percent_agreement:.3f}")
    print(f"Cohen's kappa: {kappa:.3f}")

    disagreements = collections.Counter(
        (primary, second)
        for primary, second in zip(primary_labels, second_labels)
        if primary != second
    )
    if disagreements:
        print("\nDisagreements:")
        for (primary, second), count in disagreements.most_common():
            print(f"- {primary} -> {second}: {count}")


if __name__ == "__main__":
    main()
