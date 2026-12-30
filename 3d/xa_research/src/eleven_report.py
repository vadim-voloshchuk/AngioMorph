"""Build the aggregate dashboard from an explicit allowlist, without reading any XA data."""
import argparse
import csv
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "eleven_tables"
COUNTS = {
    "branches_ceiling": 2, "branches_comparison": 128, "branches_inputs": 1,
    "branches_summary": 56, "layers_summary": 90, "layers_synthetic": 10,
    "layers_timing": 10, "transport_parameters": 18, "transport_summary": 99,
    "field_train": 2, "field_blind_summary": 24, "field_blind_contrasts": 18,
    "field_blind_replicas": 72, "field_clock_summary": 66,
    "field_clock_contrasts": 84, "field_clock_replicas": 198,
}
KEYS = ("dice", "axis_f1", "thin", "axis_precision", "coverage")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def pick(data, **filters):
    chosen = [r for r in data if all(r[k] == v for k, v in filters.items())]
    assert len(chosen) == 1, filters
    return chosen[0]


def close(a, b):
    return math.isclose(float(a), float(b), abs_tol=1e-10, rel_tol=1e-9)


def audit():
    data = {}
    for key, size in COUNTS.items():
        data[key] = table = rows(TABLES / (key + ".csv"))
        assert len(table) == size, key
        for row in table:
            assert None not in row
            for value in row.values():
                assert value is not None
                assert re.fullmatch(r"[a-zA-Z0-9._+-]*", value), key
                assert value.lower() not in ("nan", "inf", "-inf"), key
    for mode in ("blind", "clock"):
        prefix = "field_" + mode + "_"
        summary = data[prefix + "summary"]
        repeats = data[prefix + "replicas"]
        for row in summary:
            assert row["studies"] == "5" and row["mode"] == mode
            match = {k: row[k] for k in ("method", "render", "subset")}
            a, b, avg = [pick(repeats, layout=i, **match) for i in ("37", "61", "mean")]
            for k in KEYS:
                assert 0 <= float(row[k]) <= 1
                assert close(row[k], avg[k])
                assert close(row[k], (float(a[k]) + float(b[k])) / 2)
        for contrast in data[prefix + "contrasts"]:
            wins = 0
            for raster, tag in (("native", "native"), ("fixed_area", "fixed")):
                a, b = [pick(summary, subset=contrast["subset"], render=raster,
                             method=contrast[k]) for k in ("method", "reference")]
                for k in KEYS[:4]:
                    diff = float(a[k]) - float(b[k])
                    assert close(diff, contrast[tag + "_" + k])
                    wins += int(diff > 1e-10)
            assert int(contrast["required"]) == 8 and int(contrast["improved"]) == wins
    assert {q["frames"] for q in data["layers_summary"]} == {"457", "173", "284"}
    assert all(r["studies"] == "5" and r["views"] == "15" for r in data["layers_summary"])
    for row in data["branches_summary"]:
        assert row["studies"] == "5" and row["pairs"] == "15"
        assert float(row["repeated"]) <= float(row["unique"]) <= float(row["hits"])
    for q in data["transport_summary"]:
        if q["case"] != "all":
            continue
        x = [r for r in data["transport_summary"] if r["case"] != "all" and r["method"] == q["method"]]
        assert len(x) == 8 and sum(int(r["scenarios"]) for r in x) == int(q["scenarios"]) == 32
        assert close(q["dice"], sum(float(r["dice"]) for r in x) / 8.)
    return data


def compare_phantom(data):
    for stem in ("layers_synthetic", "transport_parameters", "transport_summary"):
        sub, name = stem.split("_", 1)
        recomputed = rows(ROOT / "out" / "eleven" / sub / (name + ".csv"))
        assert len(recomputed) == len(data[stem])
        for a, b in zip(recomputed, data[stem]):
            assert a.keys() == b.keys()
            for k, val in a.items():
                if val != b[k]:
                    assert math.isclose(float(val), float(b[k]), rel_tol=1e-4, abs_tol=2e-5), (stem, k)
    print("Phantom tables match.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--compare-phantom", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions must be enabled.")
    data = audit()
    print("Validated", len(data), "aggregate tables and", sum(map(len, data.values())), "rows")
    if args.compare_phantom:
        compare_phantom(data)
        return
    keep = ("field_clock_summary", "field_blind_summary", "layers_summary",
            "transport_summary", "branches_summary")
    payload = json.dumps({k: data[k] for k in keep}, ensure_ascii=False, separators=(",", ":"))
    template = (ROOT / "src" / "eleven_view.html").read_text(encoding="utf8")
    assert template.count("/*TABLES*/") == 1
    page = template.replace("/*TABLES*/", payload)
    path = ROOT / "eleven.html"
    if args.check:
        assert path.read_text(encoding="utf8") == page, "Regenerate eleven.html"
    else:
        path.write_bytes(page.encode("utf8"))


if __name__ == "__main__":
    main()
