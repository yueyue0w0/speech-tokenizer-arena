"""Plot reconstruction quality vs bitrate (pareto frontier)."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="results/pareto.png")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    if "mean_si_sdr_db" not in df.columns:
        raise SystemExit("csv missing mean_si_sdr_db column")

    fig, ax = plt.subplots(figsize=(7, 5))
    for _, r in df.iterrows():
        ax.scatter(r["mean_raw_bps"] / 1000, r["mean_si_sdr_db"], s=80)
        ax.annotate(r["codec"],
                    (r["mean_raw_bps"] / 1000, r["mean_si_sdr_db"]),
                    xytext=(5, 5), textcoords="offset points")
    ax.set_xlabel("Bitrate (kbps)")
    ax.set_ylabel("SI-SDR (dB)")
    ax.set_xscale("log")
    ax.grid(alpha=0.3)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
