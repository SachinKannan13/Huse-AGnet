from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from canonicalizer.core import canonicalize_keywords
from canonicalizer.normalization import normalize_keyword


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Canonicalize similar keywords from a CSV column.",
    )
    parser.add_argument("--input", required=True, help="Input CSV file path.")
    parser.add_argument("--output", required=True, help="Output CSV file path.")
    parser.add_argument(
        "--mapping-output",
        required=True,
        help="CSV output path for keyword-to-canonical mapping.",
    )
    parser.add_argument(
        "--column",
        default="Keyword",
        help="Column name containing keywords (default: Keyword).",
    )
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=0.9,
        help="Cosine similarity threshold for clustering.",
    )
    parser.add_argument(
        "--model",
        default="all-MiniLM-L6-v2",
        help="SentenceTransformer model name.",
    )
    parser.add_argument(
        "--canonical-map",
        help="Optional CSV with columns Keyword,CanonicalKeyword for overrides.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    mapping_path = Path(args.mapping_output)

    df = pd.read_csv(input_path)
    if args.column not in df.columns:
        raise ValueError(f"Column '{args.column}' not found in {input_path}.")

    normalized = df[args.column].astype(str).map(normalize_keyword)
    result = canonicalize_keywords(
        normalized.tolist(),
        similarity_threshold=args.similarity_threshold,
        model_name=args.model,
    )

    if args.canonical_map:
        mapping_df = pd.read_csv(args.canonical_map)
        required_columns = {"Keyword", "CanonicalKeyword"}
        if not required_columns.issubset(set(mapping_df.columns)):
            raise ValueError(
                "Canonical map must include columns: Keyword, CanonicalKeyword."
            )
        overrides = {
            normalize_keyword(row.Keyword): normalize_keyword(row.CanonicalKeyword)
            for row in mapping_df.itertuples(index=False)
        }
        result.canonical_by_keyword.update(overrides)

    df["CanonicalKeyword"] = normalized.map(result.canonical_by_keyword)
    df.to_csv(output_path, index=False)

    mapping_output = (
        pd.DataFrame(
            [
                {"Keyword": keyword, "CanonicalKeyword": canonical}
                for keyword, canonical in sorted(result.canonical_by_keyword.items())
            ]
        )
        .sort_values(["CanonicalKeyword", "Keyword"])
        .reset_index(drop=True)
    )
    mapping_output.to_csv(mapping_path, index=False)


if __name__ == "__main__":
    main()
