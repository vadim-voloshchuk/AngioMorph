"""Compare ray10_train held metrics, optionally the sibling training curves.

Standard-library only. Inputs are aggregate CSVs. Differences are CPU minus
the original CUDA reference. The output has one row per model or baseline.
"""
from argparse import ArgumentParser
import csv
from math import fsum, isclose, isfinite
from pathlib import Path

TRAINED = ("pair", "repeat", "masks", "one")
MODELS = TRAINED + ("both", "constant")
CONDITIONS = ("exact", "shift", "partial", "blur")
MEASURES = ("auc", "brier", "bce", "ece", "prevalence", "prediction", "top20_precision")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def average(values):
    return fsum(values) / len(values)


def held(rows):
    by_key = {}
    for row in rows:
        key = row["model"], row["condition"]
        require(key not in by_key, "Duplicate model and condition")
        require(int(row["trees"]) == (16 if key[1] == "all" else 4), "Unexpected tree count")
        m = {k: float(row[k]) for k in MEASURES}
        require(all(isfinite(v) and v >= 0 and (k == "bce" or v <= 1)
                    for k, v in m.items()), "Invalid held score")
        by_key[key] = m
    expected = {(m, c) for m in MODELS for c in CONDITIONS + ("all",)}
    require(set(by_key) == expected, "Expected six models, four conditions and their totals")
    for model in MODELS:
        for name in MEASURES:
            x = average([by_key[model, c][name] for c in CONDITIONS])
            require(isclose(x, by_key[model, "all"][name], abs_tol=1e-8),
                    "Overall metric differs from the equal-weight mean of the groups")
        for condition in CONDITIONS:
            require(by_key[model, condition]["prevalence"] == by_key["pair", condition]["prevalence"],
                    "Target prevalence changed between model variants")
    for c in CONDITIONS + ("all",):
        require(isclose(by_key["constant", c]["auc"], .5, abs_tol=1e-12), "Constant baseline failed")
    return by_key


def curves(rows):
    result = {}
    for row in rows:
        key = row["model"], int(row["epoch"])
        require(key not in result, "Duplicate epoch")
        loss = float(row["train_bce"])
        require(isfinite(loss) and loss >= 0, "Invalid training loss")
        result[key] = int(row["seed"]), loss
    require(set(result) == {(m, e) for m in TRAINED for e in range(1, 13)},
            "Expected four training runs of twelve epochs each")
    return result


def compare(original, cpu, before=None, after=None):
    require((before is None) == (after is None), "Supply both curves or neither")
    for key in original:
        require(original[key]["prevalence"] == cpu[key]["prevalence"],
                "Target prevalence differs. Check the phantom generator and sample selection.")
    rows = []
    for m in MODELS:
        a, b = original[m, "all"], cpu[m, "all"]
        diff = {c: cpu[m, c]["auc"] - original[m, c]["auc"] for c in CONDITIONS}
        worst = max(CONDITIONS, key=lambda c: abs(diff[c]))
        row = dict(model=m, trees=16, cuda_auc=a["auc"], cpu_auc=b["auc"],
                   delta_auc=b["auc"] - a["auc"], max_abs_group_auc_delta=abs(diff[worst]),
                   group_at_max_abs_delta=worst if diff[worst] else "")
        row.update({"delta_auc_" + k: v for k, v in diff.items()})
        for name in ("brier", "bce", "ece", "top20_precision"):
            row["cuda_" + name] = a[name]
            row["cpu_" + name] = b[name]
        row.update(epochs="", seed="", cuda_final_train_bce="", cpu_final_train_bce="",
                   mean_abs_train_bce_delta="", max_abs_train_bce_delta="")
        if m in TRAINED and before is not None:
            keys = [(m, e) for e in range(1, 13)]
            seeds = {c[k][0] for k in keys for c in (before, after)}
            require(len(seeds) == 1, "Seeds differ between epochs or runs")
            delta = [abs(after[k][1] - before[k][1]) for k in keys]
            row.update(epochs=len(keys), seed=seeds.pop(), cuda_final_train_bce=before[keys[-1]][1],
                       cpu_final_train_bce=after[keys[-1]][1], mean_abs_train_bce_delta=average(delta),
                       max_abs_train_bce_delta=max(delta))
        rows.append(row)
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("cuda", type=Path, help="Original held.csv")
    parser.add_argument("cpu", type=Path, help="Independent CPU held.csv")
    parser.add_argument("--curves", nargs=2, type=Path, metavar=("CUDA", "CPU"),
                        help="Optional original and repeated curves.csv, in that order")
    parser.add_argument("--output", type=Path, required=True, help="Destination aggregate CSV")
    args = parser.parse_args()
    paths = [args.cuda, args.cpu] + (args.curves or [])
    require(all(p.resolve() != args.output.resolve() for p in paths), "Output cannot replace an input")
    extra = [curves(records(p)) for p in args.curves or []]
    rows = compare(held(records(args.cuda)), held(records(args.cpu)), *extra)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r["model"], "AUC", format(r["cuda_auc"], ".7f"), "->", format(r["cpu_auc"], ".7f"),
              "max absolute condition delta", format(r["max_abs_group_auc_delta"], ".7f"))


if __name__ == "__main__":
    main()

