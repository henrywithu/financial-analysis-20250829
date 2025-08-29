import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA, LatentDirichletAllocation, TruncatedSVD
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import networkx as nx
from typing import Dict, List, Tuple, Optional
import logging
from collections import defaultdict
import re
from textblob import TextBlob
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class FinancialKnowledgeClusterer:
    """
    A module to cluster financial knowledge into reasonable classes based on content and relationships.
    Implements multiple clustering algorithms and evaluation metrics.
    """
    
    def __init__(self, articles_file: str = None, relationships_file: str = None):
        """
        Initialize the clustering module.
        
        Args:
            articles_file: Path to extracted articles JSON file
            relationships_file: Path to causal relationships file
        """
        self.articles = []
        self.relationships = []
        self.clusters = {}
        self.clustering_results = {}
        
        if articles_file:
            self.load_articles(articles_file)
        if relationships_file:
            self.load_relationships(relationships_file)
    
    def load_articles(self, articles_file: str):
        """Load articles from JSON file"""
        try:
            with open(articles_file, 'r', encoding='utf-8') as f:
                self.articles = json.load(f)
            logger.info(f"Loaded {len(self.articles)} articles")
        except Exception as e:
            logger.error(f"Failed to load articles: {e}")
    
    def load_relationships(self, relationships_file: str):
        """Load relationships from file"""
        try:
            with open(relationships_file, 'r', encoding='utf-8') as f:
                self.relationships = json.load(f)
            logger.info(f"Loaded {len(self.relationships)} relationships")
        except Exception as e:
            logger.error(f"Failed to load relationships: {e}")
    
    def preprocess_text(self, text: str) -> str:
        """Preprocess text for clustering"""
        if not text:
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove common boilerplate/navigation words
        boilerplate_patterns = [
            r"\bsubscribe\b", r"\bnewsletter\b", r"\blogin\b", r"\bsign in\b",
            r"\brelated articles\b", r"\bread more\b", r"\bdisclaimer\b", r"\bterms of use\b",
            r"\babout us\b", r"\bcontact\b", r"\bprivacy\b", r"\bcookie\b", r"\badvertising\b",
            r"\bby [a-z\s]+\b", r"\breviewed by\b", r"\bupdated\b", r"\blast updated\b",
            r"\binvestopedia\b", r"\bwikipedia\b", r"\n+",
        ]
        for pat in boilerplate_patterns:
            text = re.sub(pat, " ", text)

        # Remove special characters and extra whitespace
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def extract_features(self, feature_type: str = 'tfidf') -> Tuple[np.ndarray, List[str]]:
        """
        Extract features from articles for clustering.
        
        Args:
            feature_type: Type of feature extraction ('tfidf', 'lda', 'combined')
            
        Returns:
            Tuple of feature matrix and feature names
        """
        if not self.articles:
            logger.error("No articles loaded")
            return np.array([]), []
        
        # Prepare text data
        texts = []
        titles = []
        
        for article in self.articles:
            if article['status'] == 'success':
                # Combine title and content
                combined_text = f"{article['title']} {article['content']}"
                processed_text = self.preprocess_text(combined_text)
                
                if processed_text:
                    texts.append(processed_text)
                    titles.append(article['title'])
        
        if not texts:
            logger.error("No valid texts found")
            return np.array([]), []
        
        if feature_type == 'tfidf':
            return self._extract_tfidf_features(texts, titles)
        elif feature_type == 'lda':
            return self._extract_lda_features(texts, titles)
        elif feature_type == 'combined':
            return self._extract_combined_features(texts, titles)
        else:
            logger.warning(f"Unknown feature type: {feature_type}. Using TF-IDF.")
            return self._extract_tfidf_features(texts, titles)
    
    def _extract_tfidf_features(self, texts: List[str], titles: List[str]) -> Tuple[np.ndarray, List[str]]:
        """Extract TF-IDF features"""
        vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            min_df=2,
            max_df=0.95,
            ngram_range=(1, 2)
        )
        
        features = vectorizer.fit_transform(texts)
        feature_names = vectorizer.get_feature_names_out()
        
        logger.info(f"Extracted TF-IDF features: {features.shape}")
        return features.toarray(), feature_names
    
    def _extract_lda_features(self, texts: List[str], titles: List[str]) -> Tuple[np.ndarray, List[str]]:
        """Extract LDA topic features"""
        # First get TF-IDF features
        vectorizer = TfidfVectorizer(
            max_features=500,
            stop_words='english',
            min_df=2,
            max_df=0.95
        )
        
        tfidf_features = vectorizer.fit_transform(texts)
        
        # Apply LDA
        n_topics = min(20, len(texts) - 1)
        lda = LatentDirichletAllocation(
            n_components=n_topics,
            random_state=42,
            max_iter=100
        )
        
        lda_features = lda.fit_transform(tfidf_features)
        feature_names = [f"topic_{i}" for i in range(n_topics)]
        
        logger.info(f"Extracted LDA features: {lda_features.shape}")
        return lda_features, feature_names
    
    def _extract_combined_features(self, texts: List[str], titles: List[str]) -> Tuple[np.ndarray, List[str]]:
        """Extract combined TF-IDF and LDA features"""
        tfidf_features, tfidf_names = self._extract_tfidf_features(texts, titles)
        lda_features, lda_names = self._extract_lda_features(texts, titles)
        
        # Combine features
        combined_features = np.hstack([tfidf_features, lda_features])
        combined_names = list(tfidf_names) + list(lda_names)
        
        logger.info(f"Extracted combined features: {combined_features.shape}")
        return combined_features, combined_names
    
    def perform_clustering(self, algorithm: str = 'kmeans', n_clusters: int = 5, 
                          feature_type: str = 'tfidf') -> Dict:
        """
        Perform clustering using the specified algorithm.
        
        Args:
            algorithm: Clustering algorithm ('kmeans', 'dbscan', 'hierarchical')
            n_clusters: Number of clusters (for K-means and hierarchical)
            feature_type: Type of feature extraction
            
        Returns:
            Dictionary containing clustering results
        """
        # Extract features
        features, feature_names = self.extract_features(feature_type)
        
        if features.size == 0:
            logger.error("No features extracted")
            return {}
        
        # Keep original TF-IDF features for interpretability (feature importance)
        tfidf_features, tfidf_feature_names = self._extract_tfidf_features(
            [self.preprocess_text(f"{a['title']} {a['content']}") for a in self.articles if a['status'] == 'success'],
            [a['title'] for a in self.articles if a['status'] == 'success']
        )

        # Pick feature representation for clustering/visualization
        if feature_type == 'svd':
            # Dimensionality reduction suitable for sparse TF-IDF
            n_components = max(2, min(300, features.shape[1] - 1))
            svd = TruncatedSVD(n_components=n_components, random_state=42)
            features_input = svd.fit_transform(features)
        else:
            # Use TF-IDF directly (already L2-normalized by default)
            features_input = features
        
        # Perform clustering
        if algorithm == 'kmeans':
            clusterer = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        elif algorithm == 'dbscan':
            clusterer = DBSCAN(eps=0.5, min_samples=2)
        elif algorithm == 'hierarchical':
            clusterer = AgglomerativeClustering(n_clusters=n_clusters)
        else:
            logger.warning(f"Unknown algorithm: {algorithm}. Using K-means.")
            clusterer = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        
        # Fit and predict
        labels = clusterer.fit_predict(features_input)
        
        # Store results
        self.clustering_results = {
            'algorithm': algorithm,
            'n_clusters': len(set(labels)) if algorithm == 'dbscan' else n_clusters,
            'labels': labels,
            'features': features_input,
            'feature_names': feature_names,
            'clusterer': clusterer,
            'scaler': None,
            # Store TF-IDF for per-cluster term importance
            'tfidf_features': tfidf_features,
            'tfidf_feature_names': tfidf_feature_names
        }
        
        # Evaluate clustering
        evaluation_metrics = self._evaluate_clustering(features_input, labels)
        self.clustering_results['evaluation'] = evaluation_metrics
        
        # Create clusters
        self._create_clusters(labels)
        
        logger.info(f"Clustering completed using {algorithm}")
        return self.clustering_results
    
    def _evaluate_clustering(self, features: np.ndarray, labels: np.ndarray) -> Dict:
        """Evaluate clustering quality using multiple metrics"""
        if len(set(labels)) < 2:
            return {'error': 'Not enough clusters for evaluation'}
        
        metrics = {}
        
        try:
            # Silhouette score (higher is better, range: -1 to 1)
            if len(set(labels)) > 1:
                # Use cosine to better reflect TF-IDF geometry
                metrics['silhouette_score'] = silhouette_score(features, labels, metric='cosine')
            
            # Calinski-Harabasz index (higher is better)
            if len(set(labels)) > 1:
                metrics['calinski_harabasz_score'] = calinski_harabasz_score(features, labels)
            
            # Davies-Bouldin index (lower is better)
            if len(set(labels)) > 1:
                metrics['davies_bouldin_score'] = davies_bouldin_score(features, labels)
            
            # Number of clusters
            metrics['n_clusters'] = len(set(labels))
            
            # Cluster sizes
            unique_labels, counts = np.unique(labels, return_counts=True)
            metrics['cluster_sizes'] = dict(zip(unique_labels, counts))
            
        except Exception as e:
            logger.warning(f"Evaluation failed: {e}")
            metrics['error'] = str(e)
        
        return metrics
    
    def _create_clusters(self, labels: np.ndarray):
        """Create cluster groups from labels"""
        self.clusters = defaultdict(list)
        
        for i, label in enumerate(labels):
            if i < len(self.articles) and self.articles[i]['status'] == 'success':
                self.clusters[label].append({
                    'title': self.articles[i]['title'],
                    'source': self.articles[i]['source'],
                    'summary': self.articles[i]['summary'],
                    'url': self.articles[i]['url']
                })
    
    def find_optimal_clusters(self, max_clusters: int = 10, feature_type: str = 'tfidf') -> Dict:
        """
        Find optimal number of clusters using elbow method and silhouette analysis.
        
        Args:
            max_clusters: Maximum number of clusters to test
            feature_type: Type of feature extraction
            
        Returns:
            Dictionary containing optimal clustering results
        """
        features, _ = self.extract_features(feature_type)
        
        if features.size == 0:
            return {}
        
        # Prepare features
        if feature_type == 'svd':
            n_components = max(2, min(300, features.shape[1] - 1))
            svd = TruncatedSVD(n_components=n_components, random_state=42)
            features_input = svd.fit_transform(features)
        else:
            features_input = features
        
        # Test different numbers of clusters
        n_clusters_range = range(2, min(max_clusters + 1, len(features)))
        inertias = []
        silhouette_scores = []
        
        for n_clusters in n_clusters_range:
            # K-means clustering
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            labels = kmeans.fit_predict(features_input)
            
            # Calculate metrics
            inertias.append(kmeans.inertia_)
            
            if len(set(labels)) > 1:
                silhouette_scores.append(silhouette_score(features_input, labels, metric='cosine'))
            else:
                silhouette_scores.append(0)
        
        # Find optimal number of clusters
        optimal_n = n_clusters_range[np.argmax(silhouette_scores)]
        
        # Perform optimal clustering
        optimal_results = self.perform_clustering('kmeans', optimal_n, feature_type)
        
        return {
            'optimal_n_clusters': optimal_n,
            'n_clusters_range': list(n_clusters_range),
            'inertias': inertias,
            'silhouette_scores': silhouette_scores,
            'optimal_results': optimal_results
        }
    
    def visualize_clusters(self, output_file: str = "clustering_visualization.html"):
        """
        Create comprehensive visualizations of the clustering results.
        
        Args:
            output_file: Output HTML file for the visualization
        """
        if not self.clustering_results:
            logger.error("No clustering results available")
            return
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Cluster Distribution', 'Feature Importance (Top Terms per Cluster)', 
                          '2D Projection', 'Cluster Analysis'),
            specs=[[{"type": "bar"}, {"type": "table"}],
                   [{"type": "scatter"}, {"type": "table"}]]
        )
        
        # 1. Cluster Distribution
        labels = self.clustering_results['labels']
        unique_labels, counts = np.unique(labels, return_counts=True)
        
        fig.add_trace(
            go.Bar(x=[f"Cluster {label}" for label in unique_labels], 
                   y=counts, name="Cluster Sizes"),
            row=1, col=1
        )
        
        # 2. Feature Importance: derive top terms per cluster from TF-IDF means
        tfidf_matrix = self.clustering_results.get('tfidf_features')
        tfidf_names = list(self.clustering_results.get('tfidf_feature_names', []))
        if tfidf_matrix is not None and len(tfidf_names) == tfidf_matrix.shape[1]:
            labels_arr = np.array(labels)
            cluster_terms = []
            for label in np.unique(labels_arr):
                mask = labels_arr == label
                if np.sum(mask) == 0:
                    continue
                mean_tfidf = tfidf_matrix[mask].mean(axis=0)
                # mean_tfidf may be numpy array already
                top_idx = np.argsort(mean_tfidf)[-5:][::-1]
                terms = [tfidf_names[i] for i in top_idx]
                cluster_terms.append([f"Cluster {int(label)}", ", ".join(terms)])
            if cluster_terms:
                fig.add_trace(
                    go.Table(
                        header=dict(values=['Cluster', 'Top Terms'], fill_color='lightblue', align='left'),
                        cells=dict(values=list(zip(*cluster_terms)), fill_color='lavender', align='left')
                    ),
                    row=1, col=2
                )
        
        # 3. 2D Projection using TruncatedSVD (works well for TF-IDF and dense)
        features = self.clustering_results['features']
        try:
            svd2 = TruncatedSVD(n_components=2, random_state=42)
            features_2d = svd2.fit_transform(features)
        except Exception:
            # Fallback to PCA if SVD fails
            pca = PCA(n_components=2, random_state=42)
            features_2d = pca.fit_transform(features)
        
        # Color by cluster
        colors = px.colors.qualitative.Set3[:len(unique_labels)]
        
        for i, label in enumerate(unique_labels):
            mask = labels == label
            fig.add_trace(
                go.Scatter(
                    x=features_2d[mask, 0],
                    y=features_2d[mask, 1],
                    mode='markers',
                    name=f'Cluster {label}',
                    marker=dict(color=colors[i % len(colors)], size=8),
                    text=[f"Cluster {label}<br>{self.articles[j]['title'][:50]}..." 
                          for j in range(len(labels)) if labels[j] == label],
                    hoverinfo='text'
                ),
                row=2, col=1
            )
        
        # 4. Cluster Analysis Table
        if self.clusters:
            cluster_data = []
            for label, articles in self.clusters.items():
                cluster_data.append([
                    f"Cluster {label}",
                    len(articles),
                    articles[0]['source'] if articles else 'N/A',
                    ', '.join([article['title'][:30] + '...' for article in articles[:3]])
                ])
            
            fig.add_trace(
                go.Table(
                    header=dict(values=['Cluster', 'Size', 'Primary Source', 'Sample Titles'],
                               fill_color='lightblue', align='left'),
                    cells=dict(values=list(zip(*cluster_data)),
                              fill_color='lavender', align='left')),
                row=2, col=2
            )
        
        # Update layout
        fig.update_layout(
            title="Financial Knowledge Clustering Analysis",
            height=800,
            showlegend=True
        )
        
        # Save visualization
        fig.write_html(output_file)
        logger.info(f"Clustering visualization saved to {output_file}")
        
        return fig
    
    def get_cluster_summary(self) -> Dict:
        """Get a summary of the clustering results"""
        if not self.clusters:
            return {}
        
        summary = {
            'total_clusters': len(self.clusters),
            'total_articles': sum(len(cluster) for cluster in self.clusters.values()),
            'cluster_details': {}
        }
        
        for label, articles in self.clusters.items():
            # Analyze cluster characteristics
            sources = [article['source'] for article in articles]
            source_counts = pd.Series(sources).value_counts()
            
            # Extract common themes from titles
            titles = [article['title'] for article in articles]
            common_words = self._extract_common_words(titles)
            
            summary['cluster_details'][f'cluster_{label}'] = {
                'size': len(articles),
                'primary_source': source_counts.index[0] if len(source_counts) > 0 else 'N/A',
                'source_distribution': source_counts.to_dict(),
                'common_themes': common_words[:5],
                'sample_titles': titles[:3]
            }
        
        return summary
    
    def _extract_common_words(self, titles: List[str]) -> List[str]:
        """Extract common words from titles"""
        all_words = []
        for title in titles:
            words = self.preprocess_text(title).split()
            all_words.extend([word for word in words if len(word) > 3])
        
        word_counts = pd.Series(all_words).value_counts()
        return word_counts.head(10).index.tolist()
    
    def export_clusters(self, output_file: str = "clustered_articles.json"):
        """Export clustered articles to JSON file"""
        if not self.clusters:
            logger.error("No clusters to export")
            return
        
        # Ensure all keys/values are JSON serializable (e.g., convert numpy types and non-str keys)
        def to_serializable(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, dict):
                return {str(k): to_serializable(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [to_serializable(v) for v in obj]
            return obj

        export_data = to_serializable({
            'clustering_info': {
                'algorithm': self.clustering_results.get('algorithm', 'unknown'),
                'n_clusters': self.clustering_results.get('n_clusters', 0),
                'evaluation_metrics': self.clustering_results.get('evaluation', {})
            },
            'clusters': dict(self.clusters)
        })
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Clusters exported to {output_file}")

def main():
    """Main function to demonstrate the clustering module"""
    # Initialize clusterer
    clusterer = FinancialKnowledgeClusterer()
    
    # Try to load articles (if they exist)
    try:
        clusterer.load_articles('extracted_articles.json')
        
        if clusterer.articles:
            print(f"Loaded {len(clusterer.articles)} articles for clustering")
            
            # Find optimal number of clusters
            print("\n=== Finding Optimal Clusters ===")
            optimal_results = clusterer.find_optimal_clusters(max_clusters=8)
            
            if optimal_results:
                print(f"Optimal number of clusters: {optimal_results['optimal_n_clusters']}")
                
                # Perform clustering with optimal number
                print("\n=== Performing Clustering ===")
                clustering_results = clusterer.perform_clustering(
                    algorithm='kmeans',
                    n_clusters=optimal_results['optimal_n_clusters'],
                    feature_type='tfidf'
                )
                
                # Display evaluation metrics
                if 'evaluation' in clustering_results:
                    metrics = clustering_results['evaluation']
                    print(f"\nClustering Evaluation:")
                    print(f"Silhouette Score: {metrics.get('silhouette_score', 'N/A'):.3f}")
                    print(f"Number of Clusters: {metrics.get('n_clusters', 'N/A')}")
                    print(f"Cluster Sizes: {metrics.get('cluster_sizes', 'N/A')}")
                
                # Get cluster summary
                print("\n=== Cluster Summary ===")
                summary = clusterer.get_cluster_summary()
                print(f"Total Clusters: {summary['total_clusters']}")
                print(f"Total Articles: {summary['total_articles']}")
                
                # Create visualization
                print("\n=== Creating Visualization ===")
                clusterer.visualize_clusters()
                
                # Export results
                clusterer.export_clusters()
                
            else:
                print("Failed to find optimal clusters")
        
        else:
            print("No articles loaded. Please run the extractor first to generate 'extracted_articles.json'.")
    except FileNotFoundError:
        print("Articles file not found. Run the extractor first.")

if __name__ == "__main__":
    main()
