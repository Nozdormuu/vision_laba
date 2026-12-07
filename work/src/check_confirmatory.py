"""Verify the confirmatory M9 v2 artifacts against the config and predictions.

Independent of the compact pipeline check: it targets ``work/results_confirmatory``
and re-derives the macro paired effect and its bootstrap interval from the
per-image ``predictions.csv`` written by ``pipeline.py m9``.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "starter"))
sys.path.insert(0, str(ROOT / "work" / "src"))

import numpy as np

from check_artifacts import check_m9, _close


def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description="Проверка подтверждающих артефактов M9 v2")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    root = Path(args.root)
    results = root / "work" / "results_confirmatory"
    errors = []

    report_path = results / "M9" / "final_report.json"
    pred_path = results / "M9" / "predictions.csv"
    config_path = root / "work" / "configs" / "M9.json"
    for path in (report_path, pred_path, config_path):
        if not path.is_file():
            errors.append(f"нет файла {path.relative_to(root)}")
    if errors:
        print("\n".join(f"ERROR: {e}" for e in errors))
        return 1

    report = json.loads(report_path.read_text(encoding="utf-8"))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    rows = _read_csv(pred_path)

    if list(report["seeds"]) != list(config["seeds"]):
        errors.append("seeds в отчёте и config различаются")
    if report["epochs"] != config["budget"]["epochs"]:
        errors.append("epochs в отчёте и config различаются")
    if report.get("manifest_sha256") != config.get("manifest_sha256"):
        errors.append("manifest_sha256 в отчёте и config различаются")

    errors.extend(check_m9(report, rows))

    interval = report.get("paired_interval_distorted") or {}
    secondary = report.get("paired_interval_margin") or {}
    out = {
        "ok": not errors,
        "errors": errors,
        "primary_effect_pp": interval.get("effect", 0) * 100,
        "primary_ci_pp": [v * 100 for v in interval.get("ci95", [])],
        "secondary_margin_effect": secondary.get("effect"),
        "secondary_margin_ci": secondary.get("ci95"),
        "n_sources_main": report.get("n_sources_main"),
        "n_sources_full": report.get("n_sources_full"),
        "sign_consistent_distorted": report.get("sign_consistent_distorted"),
    }
    (results / "confirmatory_check.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    if errors:
        print("\n".join(f"ERROR: {e}" for e in errors))
        return 1
    print(f"OK: подтверждающие артефакты согласованы; B-A={out['primary_effect_pp']:.2f} п.п. "
          f"CI {out['primary_ci_pp'][0]:.2f}..{out['primary_ci_pp'][1]:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
