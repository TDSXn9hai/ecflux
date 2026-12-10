"""Deterministic development-stage gate over every completed comparison."""
import argparse
import json
from pathlib import Path
import statistics


def paired_gate(baseline, candidate):
    if not candidate or len(baseline) != len(candidate):
        raise ValueError("paired screening seed results required")
    differences = [(c["C"] - b["C"], c["H"] - b["H"]) for b, c in zip(baseline, candidate)]
    return (all(c >= 0 and h >= -.003 for c, h in differences)
            and statistics.mean(c for c, _ in differences) >= .01)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root
    stage1 = json.loads((root / "stage1_summary.json").read_text())
    development = {name: [stage1[seed][name] for seed in ("173", "174")]
                   for name in ("V4", "V4H4", "V9", "V9H9")}
    development["P"] = [json.loads((root / "stage2_P/results.json").read_text())[seed]
                        for seed in ("173", "174")]
    mapping = json.loads((root / "stage2_MF/results.json").read_text())
    development["M"] = [mapping[seed]["M"] for seed in ("173", "174")]
    development["F"] = [mapping[seed]["F"] for seed in ("173", "174")]
    table = {}
    for name, rows in development.items():
        table[name] = {"H": statistics.mean(r["H"] for r in rows),
                       "C": statistics.mean(r["C"] for r in rows),
                       "per_seed": [{"seed": seed, "H": r["H"], "C": r["C"]}
                                    for seed, r in zip((173, 174), rows)]}
    comparisons = {
        "V4H4_vs_V4": paired_gate(development["V4"], development["V4H4"]),
        "V9_vs_V4": paired_gate(development["V4"], development["V9"]),
        "V9H9_vs_V9": paired_gate(development["V9"], development["V9H9"]),
        "P_vs_V9H9": paired_gate(development["V9H9"], development["P"]),
        "P_vs_V9": paired_gate(development["V9"], development["P"]),
        "M_vs_V9": paired_gate(development["V9"], development["M"]),
        "F_vs_M": paired_gate(development["M"], development["F"]),
    }
    output = {"note": "Development gate only; not independent confirmation and not significance. "
                      "C is an operational detector/VQA proxy and does not verify 'no other objects'.",
              "groups": table, "gate": comparisons,
              "confirmation_candidates": [n for n, passed in comparisons.items() if passed],
              "mapping": json.loads((root / "layer_selection_M_v2/summary.json").read_text())["teacher_layers"],
              "lambda_hid": {name: json.loads((root / f"calibration_{name}/summary.json").read_text())["lambda_hid"]
                             for name in ("4", "9", "P", "M")}}
    with (root / "development_summary.json").open("x") as stream:
        json.dump(output, stream, indent=2)
    print(json.dumps({"gate": comparisons, "candidates": output["confirmation_candidates"]}, indent=2))


if __name__ == "__main__":
    main()
