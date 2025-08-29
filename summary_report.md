# Financial Knowledge Analysis System - Summary Report

## Generated Files

✅ extracted_articles.json - Extracted article data
✅ causal_graph.html - Causal relationship visualization
✅ clustering_visualization.html - Clustering visualization
✅ clustered_articles.json - Clustering results
✅ financial_analysis.log - Run logs

## Components (Brief)

### 1. Extractor
- Wikipedia online; Investopedia strictly from local `investopedia-asp/` (case-insensitive fuzzy match)
- Outputs title, content, summary per article

### 2. Causal Visualizer
- Neo4j (if available) or TF‑IDF similarity graph from real extracted data → causal_graph.html

### 3. Clustering
- TF‑IDF (L2) + K‑Means; k via cosine silhouette
- Top terms per cluster from mean TF‑IDF; 2D via TruncatedSVD(2)

## How to Run

`uv run python main.py`

Outputs are saved in the project root. All activity is logged to `financial_analysis.log`.