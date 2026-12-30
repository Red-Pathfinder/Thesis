"""Aggregate multi-seed CRAG reproduction results and compare against Paper Table 1."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from configs.crag_common import PAPER_CRAG_TARGETS

METHOD_ORDER = [
    ("crag_base_no_fl", "Base w/o FL"),
    ("crag_base_fl", "Base w/ FL"),
    ("crag_cffa", "CFFA"),
    ("crag_hcfa", "HCFA"),
    ("crag_dfa", "DFA (Ours)"),
]


def summarize(outputs_dir: Path) -> None:
    grouped = defaultdict(list)
    for p in sorted(outputs_dir.glob("**/test_metrics.json")):
        with open(p) as f:
            data = json.load(f)
        grouped[data.get("method", p.parent.name)].append(data)

    rows = []
    print("\n| Method | Seeds | Repro mDice (±std) | Paper mDice | Δ mDice | Repro mIoU (±std) | Paper mIoU | Non-gland Dice | Gland Dice |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for key, label in METHOD_ORDER:
        runs = grouped.get(key, [])
        paper = PAPER_CRAG_TARGETS[key]
        if not runs:
            print(f"| {label} | 0 | — | {paper['mDice']:.4f} | — | — | {paper['mIoU']:.4f} | — | — |")
            continue

        mdices = [r["mDice"] for r in runs]
        mious = [r["mIoU"] for r in runs]
        ng = [r["per_class"]["Non-gland"]["dice"] for r in runs]
        gl = [r["per_class"]["Gland"]["dice"] for r in runs]

        m_d, s_d = float(np.mean(mdices)), float(np.std(mdices))
        m_i, s_i = float(np.mean(mious)), float(np.std(mious))
        m_ng, m_gl = float(np.mean(ng)), float(np.mean(gl))
        delta = m_d - paper["mDice"]

        print(
            f"| **{label}** | {len(runs)} | {m_d:.4f} ± {s_d:.4f} | {paper['mDice']:.4f} | "
            f"{delta:+.4f} | {m_i:.4f} ± {s_i:.4f} | {paper['mIoU']:.4f} | {m_ng:.4f} | {m_gl:.4f} |"
        )
        rows.append({
            "method": key,
            "label": label,
            "n_seeds": len(runs),
            "repro_mDice_mean": round(m_d, 6),
            "repro_mDice_std": round(s_d, 6),
            "paper_mDice": paper["mDice"],
            "delta_mDice": round(delta, 6),
            "repro_mIoU_mean": round(m_i, 6),
            "repro_mIoU_std": round(s_i, 6),
            "paper_mIoU": paper["mIoU"],
            "repro_nongland_dice": round(m_ng, 6),
            "paper_nongland_dice": paper["Non-gland"],
            "repro_gland_dice": round(m_gl, 6),
            "paper_gland_dice": paper["Gland"],
        })

    if rows:
        out_csv = outputs_dir / "crag_reproduction_summary.csv"
        with open(out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved summary -> {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare reproduced CRAG runs against Paper Table 1.")
    parser.add_argument("--outputs-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    args = parser.parse_args()
    summarize(args.outputs_dir)


if __name__ == "__main__":
    main()
