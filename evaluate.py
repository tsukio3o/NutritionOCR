"""Score a manifest against the raw-image baseline and preprocessing pipeline."""

import argparse
import csv
import json
import sys
import time
from collections import Counter
from decimal import Decimal
from pathlib import Path
from PIL import Image
from rapidfuzz.distance import Levenshtein
from unicodedata import normalize

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from fields import ALIASES
from core import extract


def key(row):
    name, value, unit = row
    try:
        value = str(Decimal(value.replace(",", ".")).normalize())
    except ArithmeticError:
        pass
    return name, value, unit.lower()


def text_error(reference, output):
    expected = normalize("NFC", " ".join(reference.split()))
    actual = normalize("NFC", " ".join(output.split()))
    if not expected:
        return "", ""
    cer = Levenshtein.distance(expected, actual) / len(expected)
    wer = Levenshtein.distance(expected.split(), actual.split()) / len(expected.split())
    return round(cer, 6), round(wer, 6)


def evaluate(manifest, out, confidence=0.61):
    cases = json.loads(manifest.read_text(encoding="utf8"))
    if not cases:
        raise ValueError("Manifest trống")
    out.mkdir(parents=True, exist_ok=True)
    details = []
    for index, case in enumerate(cases):
        truth = Counter(key(row) for row in case["truth"])
        for mode in ["raw", "dip"]:
            with Image.open(manifest.parent / case["file"]) as im:
                start = time.perf_counter()
                try:
                    result, view = extract(
                        im, case["lang"], mode == "raw", confidence=confidence
                    )
                except ValueError as exc:
                    result, view = {"rows": [], "warnings": [str(exc)]}, im.copy()
                elapsed = time.perf_counter() - start
            name = f"{index:04d}_{Path(case['file']).stem}"
            if mode == "dip":
                view.save(out / (name + "-dip.png"))
            (out / (name + "-" + mode + ".json")).write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8"
            )
            predicted = Counter(
                key([r["field"], r["amount"], r["unit"]]) for r in result["rows"]
            )
            good = (truth & predicted).total()
            expected = {r[0] for r in truth}
            found = {r[0] for r in predicted}
            cer, wer = text_error(case.get("transcript", ""), result.get("ocr", ""))
            details.append(
                dict(
                    file=case["file"],
                    mode=mode,
                    threshold=confidence,
                    detected="table" in result,
                    cer=cer,
                    wer=wer,
                    tp=good,
                    fp=predicted.total() - good,
                    fn=truth.total() - good,
                    present_hit=len(expected & found),
                    present_miss=len(expected - found),
                    absent_false=len(found - expected),
                    absent_correct=len(set(ALIASES) - expected - found),
                    seconds=round(elapsed, 3),
                )
            )
    with (out / "benchmark.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=details[0].keys())
        w.writeheader()
        w.writerows(details)
    summary = {}
    for mode in ["raw", "dip"]:
        group = [r for r in details if r["mode"] == mode]
        t, p, n = [sum(r[k] for r in group) for k in ["tp", "fp", "fn"]]
        summary[mode] = dict(
            tp=t,
            fp=p,
            fn=n,
            precision=t / max(1, t + p),
            recall=t / max(1, t + n),
            micro_f1=2 * t / max(1, 2 * t + p + n),
            images=len(group),
            detected_images=sum(r["detected"] for r in group),
        )
        print(
            mode,
            "TP/FP/FN",
            t,
            p,
            n,
            "micro F1",
            round(2 * t / max(1, 2 * t + p + n), 4),
        )

    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--conf", type=float, default=0.61)
    args = p.parse_args()
    if not 0.01 <= args.conf <= 1:
        p.error("Ngưỡng phải từ 0,01 đến 1.")
    evaluate(args.manifest, args.out, args.conf)
