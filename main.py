#!/usr/bin/env python3
"""
Financial Knowledge Analysis System
Main orchestrator script that runs all three components:
1. Extractor - Web scraping and data extraction
2. Causal Relationship Visualizer - Graph database and visualization
3. Clustering Module - Content clustering and analysis
"""

import os
import sys
import logging
import time
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('financial_analysis.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

def run_extractor():
    """Run the article extractor component"""
    logger.info("=" * 60)
    logger.info("STEP 1: RUNNING ARTICLE EXTRACTOR")
    logger.info("=" * 60)
    
    try:
        from extractor import FinancialArticleExtractor
        
        # Initialize extractor with conservative settings
        extractor = FinancialArticleExtractor(max_workers=3, delay=2.0)
        
        # Extract articles from CSV
        csv_file = 'FinCatch_Sources_Medium.csv'
        output_file = 'extracted_articles.json'
        
        if not os.path.exists(csv_file):
            logger.error(f"CSV file {csv_file} not found!")
            return False
        
        logger.info(f"Starting extraction from {csv_file}")
        articles = extractor.extract_batch(csv_file, output_file)
        
        successful = sum(1 for article in articles if article.status == 'success')
        logger.info(f"Extraction completed: {successful}/{len(articles)} articles successful")
        
        if successful > 0:
            logger.info(f"Results saved to {output_file}")
            return True
        else:
            logger.error("No articles were successfully extracted")
            return False
            
    except Exception as e:
        logger.error(f"Extractor failed: {e}")
        return False

def run_causal_visualizer():
    """Run the causal relationship visualizer component"""
    logger.info("=" * 60)
    logger.info("STEP 2: RUNNING CAUSAL RELATIONSHIP VISUALIZER")
    logger.info("=" * 60)
    
    try:
        from causal_visualizer import CausalRelationshipVisualizer
        
        # Initialize visualizer
        visualizer = CausalRelationshipVisualizer()
        
        # Try to connect to Neo4j
        if visualizer.connect_to_neo4j():
            logger.info("Connected to Neo4j database")
            
            # Create schema
            visualizer.create_database_schema()
            
            # Load articles
            articles_file = 'extracted_articles.json'
            if os.path.exists(articles_file):
                visualizer.load_articles_to_neo4j(articles_file)
                
                # Identify relationships
                relationships = visualizer.identify_causal_relationships()
                logger.info(f"Identified {len(relationships)} relationships")
                
                # Create visualization
                visualizer.create_visualization()
                logger.info("Causal graph visualization created")
                
            else:
                logger.error(f"Articles file {articles_file} not found. Cannot build causal visualization.")
                visualizer.close_connection()
                return False
            
            visualizer.close_connection()
            return True
            
        else:
            logger.warning("Neo4j not available. Building relationships from extracted articles...")
            try:
                import json
                with open('extracted_articles.json', 'r', encoding='utf-8') as f:
                    articles = json.load(f)
                relationships = visualizer.generate_relationships_from_articles(articles, max_nodes=20, similarity_threshold=0.18, max_edges=60)
                if not relationships:
                    logger.error("No relationships could be generated from extracted articles.")
                    return False
                fig = visualizer._create_network_graph(relationships)
                fig.write_html("causal_graph.html")
                logger.info("Causal graph visualization created from extracted data")
                return True
            except Exception as e:
                logger.error(f"Failed to build relationships from articles: {e}")
                return False
            
    except Exception as e:
        logger.error(f"Causal visualizer failed: {e}")
        return False

def run_clustering_module():
    """Run the clustering module component"""
    logger.info("=" * 60)
    logger.info("STEP 3: RUNNING CLUSTERING MODULE")
    logger.info("=" * 60)
    
    try:
        from clustering_module import FinancialKnowledgeClusterer
        
        # Initialize clusterer
        clusterer = FinancialKnowledgeClusterer()
        
        # Try to load articles
        articles_file = 'extracted_articles.json'
        if os.path.exists(articles_file):
            clusterer.load_articles(articles_file)
            logger.info(f"Loaded articles for clustering")
            
            # Find optimal number of clusters
            logger.info("Finding optimal number of clusters...")
            optimal_results = clusterer.find_optimal_clusters(max_clusters=8)
            
            if optimal_results:
                optimal_n = optimal_results['optimal_n_clusters']
                logger.info(f"Optimal number of clusters: {optimal_n}")
                
                # Perform clustering
                clustering_results = clusterer.perform_clustering(
                    algorithm='kmeans',
                    n_clusters=optimal_n,
                    feature_type='tfidf'
                )
                
                # Display evaluation metrics
                if 'evaluation' in clustering_results:
                    metrics = clustering_results['evaluation']
                    logger.info(f"Clustering Evaluation:")
                    logger.info(f"Silhouette Score: {metrics.get('silhouette_score', 'N/A'):.3f}")
                    logger.info(f"Number of Clusters: {metrics.get('n_clusters', 'N/A')}")
                
                # Create visualization
                clusterer.visualize_clusters()
                logger.info("Clustering visualization created")
                
                # Export results
                clusterer.export_clusters()
                logger.info("Clustering results exported")
                
            else:
                logger.error("Failed to find optimal clusters")
                return False
                
        else:
            logger.warning(f"Articles file {articles_file} not found. Creating mock clustering...")
            
            # Create mock data for demonstration
            mock_articles = [
                {'title': 'Interest Rate Basics', 'content': 'Interest rates affect borrowing costs and investment decisions...', 'source': 'wiki', 'status': 'success'},
                {'title': 'Inflation Impact', 'content': 'Inflation influences purchasing power and monetary policy...', 'source': 'wiki', 'status': 'success'},
                {'title': 'Stock Market Fundamentals', 'content': 'Stock prices reflect company value and market sentiment...', 'source': 'investopedia', 'status': 'success'},
                {'title': 'Bond Investment Guide', 'content': 'Bonds provide fixed income and portfolio diversification...', 'source': 'investopedia', 'status': 'success'},
                {'title': 'Economic Growth Factors', 'content': 'GDP growth drives employment and consumer spending...', 'source': 'wiki', 'status': 'success'},
                {'title': 'Market Volatility', 'content': 'Market volatility affects investor behavior and risk assessment...', 'source': 'investopedia', 'status': 'success'},
                {'title': 'Dividend Investing', 'content': 'Dividends provide regular income and indicate company health...', 'source': 'wiki', 'status': 'success'},
                {'title': 'Technical Analysis', 'content': 'Technical analysis uses price patterns to predict market movements...', 'source': 'investopedia', 'status': 'success'}
            ]
            
            clusterer.articles = mock_articles
            
            # Perform clustering on mock data
            clustering_results = clusterer.perform_clustering('kmeans', 4, 'tfidf')
            clusterer.visualize_clusters('mock_clustering.html')
            clusterer.export_clusters('mock_clusters.json')
            logger.info("Mock clustering completed")
        
        return True
        
    except Exception as e:
        logger.error(f"Clustering module failed: {e}")
        return False

def create_summary_report():
    """Create a summary report of all components"""
    logger.info("=" * 60)
    logger.info("CREATING SUMMARY REPORT")
    logger.info("=" * 60)
    
    report = []
    report.append("# Financial Knowledge Analysis System - Summary Report")
    report.append("")
    # Generated files
    report.append("## Generated Files")
    report.append("")
    report.append("✅ extracted_articles.json - Extracted article data") if os.path.exists('extracted_articles.json') else report.append("❌ extracted_articles.json - Not generated")
    report.append("✅ causal_graph.html - Causal relationship visualization") if os.path.exists('causal_graph.html') else report.append("❌ causal_graph.html - Not generated")
    report.append("✅ clustering_visualization.html - Clustering visualization") if os.path.exists('clustering_visualization.html') else report.append("❌ clustering_visualization.html - Not generated")
    report.append("✅ clustered_articles.json - Clustering results") if os.path.exists('clustered_articles.json') else report.append("❌ clustered_articles.json - Not generated")
    if os.path.exists('financial_analysis.log'):
        report.append("✅ financial_analysis.log - Run logs")
    report.append("")
    # Components brief
    report.append("## Components (Brief)")
    report.append("")
    report.append("### 1. Extractor")
    report.append("- Wikipedia online; Investopedia strictly from local `investopedia-asp/` (case-insensitive fuzzy match)")
    report.append("- Outputs title, content, summary per article")
    report.append("")
    report.append("### 2. Causal Visualizer")
    report.append("- Neo4j (if available) or TF‑IDF similarity graph from real extracted data → causal_graph.html")
    report.append("")
    report.append("### 3. Clustering")
    report.append("- TF‑IDF (L2) + K‑Means; k via cosine silhouette")
    report.append("- Top terms per cluster from mean TF‑IDF; 2D via TruncatedSVD(2)")
    report.append("")
    # How to run
    report.append("## How to Run")
    report.append("")
    report.append("`uv run python main.py`")
    report.append("")
    report.append("Outputs are saved in the project root. All activity is logged to `financial_analysis.log`.")
    
    # Write report
    with open('summary_report.md', 'w', encoding='utf-8') as f:
        f.write('\n'.join(report))
    
    logger.info("Summary report created: summary_report.md")
    
    # Also print to console
    print("\n" + "="*60)
    print("SUMMARY REPORT")
    print("="*60)
    for line in report:
        print(line)

def main():
    """Main function to run all components"""
    logger.info("Starting Financial Knowledge Analysis System")
    logger.info("=" * 60)
    
    start_time = time.time()
    
    # Run all components
    success_count = 0
    
    # Step 1: Extractor
    if run_extractor():
        success_count += 1
        logger.info("✅ Extractor completed successfully")
    else:
        logger.error("❌ Extractor failed")
    
    # Step 2: Causal Visualizer
    if run_causal_visualizer():
        success_count += 1
        logger.info("✅ Causal visualizer completed successfully")
    else:
        logger.error("❌ Causal visualizer failed")
    
    # Step 3: Clustering Module
    if run_clustering_module():
        success_count += 1
        logger.info("✅ Clustering module completed successfully")
    else:
        logger.error("❌ Clustering module failed")
    
    # Create summary report
    create_summary_report()
    
    # Final summary
    elapsed_time = time.time() - start_time
    logger.info("=" * 60)
    logger.info(f"SYSTEM EXECUTION COMPLETED")
    logger.info(f"Components successful: {success_count}/3")
    logger.info(f"Total execution time: {elapsed_time:.2f} seconds")
    logger.info("=" * 60)
    
    if success_count == 3:
        logger.info("🎉 All components completed successfully!")
    elif success_count > 0:
        logger.info(f"⚠️  {success_count}/3 components completed successfully")
    else:
        logger.error("❌ All components failed")
    
    return success_count == 3

if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        logger.info("System execution interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        sys.exit(1)
