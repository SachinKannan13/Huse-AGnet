# Canonicalizer

Canonicalizer groups similar keywords from a CSV column and assigns a canonical word to each group.

## Quick start

```bash
pip install -e .
canonicalize-keywords \
  --input data.csv \
  --column Keyword \
  --output canonicalized.csv \
  --mapping-output keyword_mapping.csv \
  --canonical-map overrides.csv
```

## How it works

1. Normalize each keyword (trim, lowercase, normalize unicode, remove excess punctuation).
2. Compute sentence embeddings for each keyword.
3. Cluster keywords by cosine similarity.
4. Pick a canonical label per cluster (most frequent, tie-breaker shortest).

## Accuracy guidance

Semantic clustering is sensitive to the similarity threshold. For near-99% accuracy on real data:

- Start with a conservative threshold (e.g., `0.86`–`0.92`).
- Review the `keyword_mapping.csv` output and adjust the threshold.
- Provide a custom canonical mapping file to force key merges or splits.

## CLI options

```
canonicalize-keywords --help
```

## Notes

- Requires `sentence-transformers` for embeddings (default model: `all-MiniLM-L6-v2`).
- For best accuracy, consider replacing the model with a domain-specific embedding model.
