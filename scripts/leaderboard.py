"""Aggregate per-codec runs into a leaderboard CSV."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def collect(runs_dir: str) -> pd.DataFrame:
    rows = []
    for sub in sorted(Path(runs_dir).iterdir()):
        agg = sub / "aggregate.json"
        if not agg.exists():
            continue
        d = json.loads(agg.read_text())
        d["run"] = sub.name
        rows.append(d)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", default="results/leaderboard.csv")
    args = ap.parse_args()

    df = collect(args.runs)
    if df.empty:
        print("no runs found")
        return

    cols = ["run", "codec", "n_clips", "mean_raw_bps",
            "mean_codebook_util", "mean_si_sdr_db", "mean_mel_l1"]
    df = df.reindex(columns=[c for c in cols if c in df.columns])
    df = df.sort_values(
        [c for c in ["mean_si_sdr_db", "mean_codebook_util"] if c in df.columns],
        ascending=False,
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(df.to_markdown(index=False, floatfmt=".3f"))


if __name__ == "__main__":
    main()
