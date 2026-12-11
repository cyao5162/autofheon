"""Compare a measured batch with matching image IDs from a single-image reference CSV."""
import argparse
import csv
import json
import math
from pathlib import Path


def read(path):
    result = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            index = int(row["image"])
            scores = [float(row[f"logit{i}"]) for i in range(10)]
            if index in result or not all(map(math.isfinite, scores)):
                raise ValueError(f"duplicate image ID or non-finite score in {path}")
            result[index] = scores
    if not result:
        raise ValueError(f"empty logits file {path}")
    return result


def compare(reference, actual):
    records = []
    for i, scores in actual.items():
        expected = reference[i]
        records.append(dict(image=i, predicted=max(range(10), key=scores.__getitem__),
                            reference=max(range(10), key=expected.__getitem__),
                            max_abs=max(abs(x-y) for x, y in zip(expected,scores))))
    return dict(images=len(records), all_predictions_match=all(r["predicted"]==r["reference"] for r in records),
                max_logit_abs=max(r["max_abs"] for r in records), per_image=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("actual", type=Path)
    args = parser.parse_args()
    result = compare(read(args.reference), read(args.actual))
    print(json.dumps(result,indent=2))
    raise SystemExit(0 if result["all_predictions_match"] else 1)

