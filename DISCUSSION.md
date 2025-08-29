# Discussion (Brief)

## Key Challenges & Solutions
- Investopedia 403s: replaced with local-only HTML extraction (`investopedia-asp/`) using case-insensitive fuzzy filename matching. No retries; fully deterministic.
- spaCy model deps: removed. Summaries are optional; failures fall back to first-sentences.
- Causal graph without DB: when Neo4j is unavailable, we generate relationships from real extracted articles via TF‑IDF similarity and save to `causal_graph.html` (no mocks).
- Imbalanced clustering: stopped scaling TF‑IDF, use cosine silhouette for k-selection, stronger boilerplate removal, optional SVD for projection.

## Design Choices
- Features: TF‑IDF (L2) for clustering; per-cluster mean TF‑IDF for top-term importance.
- Projection: TruncatedSVD(2) with PCA fallback for robust, fast 2D plots.
- Reliability: explicit errors instead of silent mocks; logs to `financial_analysis.log`.

## Trade-offs
- Local Investopedia HTML avoids rate limits but requires maintaining files.
- TF‑IDF (cosine) + K‑Means offers speed and interpretability; not perfect for highly non‑spherical groups.

## Outcomes
- Real-data causal graph, richer than fixed demos, mixing wiki and investopedia content.
- Better-balanced clusters with clearer top terms and stable 2D projections.
