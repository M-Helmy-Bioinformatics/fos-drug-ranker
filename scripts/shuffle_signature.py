"""Create a shuffled signature file as a negative control."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Shuffle scores in a signature CSV.")
    parser.add_argument("--input", default="data/fos_signature.csv")
    parser.add_argument("--output", default="data/raw/fos_signature_shuffled.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    rng = np.random.default_rng(args.seed)
    shuffled = df.copy()
    shuffled["score"] = rng.permutation(shuffled["score"].to_numpy())

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shuffled.to_csv(out_path, index=False)
    print(f"Wrote shuffled negative-control signature to {out_path}")


if __name__ == "__main__":
    main()