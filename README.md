# Financial Knowledge Analysis

## What it does
- Extracts articles (Wikipedia + local Investopedia HTML in `investopedia-asp/`, because of anti-bot measures) to `extracted_articles.json`. 
- Builds a causal graph from real extracted content (Neo4j if available; otherwise TF‑IDF similarity) → `causal_graph.html`.
- Clusters articles with TF‑IDF + K‑Means, cosine silhouette for k, SVD 2D projection → `clustering_visualization.html`, results in `clustered_articles.json`.
- Summarizes the results in `summary_report.md`.

## How to run
```bash
uv run python main.py
```
Outputs: `extracted_articles.json`, `causal_graph.html`, `clustering_visualization.html`, `clustered_articles.json`, `summary_report.md`.

## Notes
- Investopedia pages are read strictly from `investopedia-asp/` (case-insensitive fuzzy match).
- Feature importance = top TF‑IDF terms per cluster; 2D = TruncatedSVD(2) with PCA fallback.

## Structure
- `extractor.py`: robust parsing, local Investopedia, logging.
- `causal_visualizer.py`: TF‑IDF similarity graph, Neo4j graph (if available)
- `clustering_module.py`: TF‑IDF features, cosine silhouette, SVD projection, interpretable top terms.
