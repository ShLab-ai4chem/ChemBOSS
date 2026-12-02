#!/usr/bin/env python3
import argparse
import os
import sys
from pathlib import Path

import pandas as pd


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Apply num_logic_processor to all rows in search_space.csv and save a new CSV."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=Path("./search_space.csv"),
        help="Path to input search_space.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: same as input csv)",
    )
    parser.add_argument("--p", type=float, default=1.0)
    parser.add_argument("--q", type=float, default=1.0)
    parser.add_argument("--a", type=float, default=-60.0)
    parser.add_argument("--b", type=float, default=0.1)
    parser.add_argument(
        "--yield-col",
        type=str,
        default="Yield",
        help="Column name used as O_num",
    )
    parser.add_argument(
        "--logic-col",
        type=str,
        default="Cost",
        help="Column name used as O_logic",
    )
    parser.add_argument(
        "--target-col",
        type=str,
        default="processed_target",
        help="Name of new processed target column",
    )
    return parser


def safe_float(x):
    if pd.isna(x):
        return -1.0
    s = str(x).strip()
    if s == "":
        return -1.0
    try:
        return float(s)
    except Exception:
        return -1.0


def fmt_for_filename(v: float) -> str:
    # keep filename shell-friendly and readable
    s = f"{v:g}"
    s = s.replace("-", "m").replace(".", "p")
    return s


def main():
    args = build_parser().parse_args()

    input_csv = args.input_csv.resolve()
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    # Dynamically import preprocess.py from ChemBOSS-V1/BO/data
    # Assume this script is placed under ChemBOSS-V1/Data/00-basic/EDBO
    this_dir = Path(__file__).resolve().parent
    bo_data_dir = (this_dir / ".." / "BO" / "data").resolve()
    if str(bo_data_dir) not in sys.path:
        sys.path.insert(0, str(bo_data_dir))

    try:
        import preprocess  # noqa: F401
    except Exception as e:
        raise ImportError(f"Failed to import preprocess.py from {bo_data_dir}: {e}")

    num_logic_processor = preprocess.num_logic_processor

    df = pd.read_csv(input_csv)

    if args.yield_col not in df.columns:
        raise KeyError(f"Yield column '{args.yield_col}' not found. Available: {list(df.columns)}")
    if args.logic_col not in df.columns:
        raise KeyError(f"Logic column '{args.logic_col}' not found. Available: {list(df.columns)}")

    processed_values = []
    target_len_values = []

    for _, row in df.iterrows():
        o_num = safe_float(row[args.yield_col])
        o_logic = safe_float(row[args.logic_col])
        obj, obj_len = num_logic_processor(
            o_num,
            o_logic,
            p=args.p,
            q=args.q,
            a=args.a,
            b=args.b,
        )
        processed_values.append(float(obj))
        target_len_values.append(int(obj_len))

    df[args.target_col] = processed_values
    df[f"{args.target_col}_len"] = target_len_values

    output_dir = args.output_dir.resolve() if args.output_dir else input_csv.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    out_name = (
        f"{input_csv.stem}"
        f"_numlogic_p{fmt_for_filename(args.p)}"
        f"_q{fmt_for_filename(args.q)}"
        f"_a{fmt_for_filename(args.a)}"
        f"_b{fmt_for_filename(args.b)}.csv"
    )
    output_csv = output_dir / out_name

    df.to_csv(output_csv, index=False)
    print(f"Saved processed CSV: {output_csv}")
    print(f"Rows: {len(df)}")
    print(f"New columns: {args.target_col}, {args.target_col}_len")


if __name__ == "__main__":
    main()