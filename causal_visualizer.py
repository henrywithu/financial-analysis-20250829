import json
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from neo4j import GraphDatabase
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
# Removed spaCy dependency to ensure the system runs without external models

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class CausalRelationshipVisualizer:
    """
    A system to visualize causal relationships between financial knowledge using a graph database.
    Implements algorithms to identify potential causal relationships and provides visual interfaces.
    """
    
    def __init__(self, neo4j_uri: str = "bolt://localhost:7687", 
                 username: str = "neo4j", password: str = "password"):
        """
        Initialize the causal relationship visualizer.
        
        Args:
            neo4j_uri: Neo4j database URI
            username: Neo4j username
            password: Neo4j password
        """
        self.neo4j_uri = neo4j_uri
        self.username = username
        self.password = password
        self.driver = None
        
        # Skip spaCy model initialization to avoid dependency on external downloads
        self.nlp = None
        logger.info("Proceeding without spaCy model; using lightweight text processing only")
        
        # Financial keywords that might indicate causal relationships
        self.causal_keywords = {
            'affects', 'influences', 'causes', 'leads_to', 'results_in', 'impacts',
            'determines', 'drives', 'triggers', 'stimulates', 'generates', 'produces',
            'creates', 'induces', 'provokes', 'elicits', 'evokes', 'brings_about',
            'gives_rise_to', 'sets_off', 'sparks', 'ignites', 'fuels', 'propels'
        }
        
        # Financial relationship indicators
        self.financial_indicators = {
            'interest_rate': ['inflation', 'economic_growth', 'borrowing_cost', 'investment'],
            'inflation': ['purchasing_power', 'cost_of_living', 'monetary_policy'],
            'economic_growth': ['employment', 'gdp', 'consumer_spending', 'business_investment'],
            'market_volatility': ['investor_sentiment', 'economic_uncertainty', 'policy_changes']
        }
    
    def connect_to_neo4j(self) -> bool:
        """Establish connection to Neo4j database"""
        try:
            self.driver = GraphDatabase.driver(self.neo4j_uri, auth=(self.username, self.password))
            # Test connection
            with self.driver.session() as session:
                result = session.run("RETURN 1")
                result.single()
            logger.info("Successfully connected to Neo4j")
            return True
        except Exception as e:
            logger.error(f"Failed to connect to Neo4j: {e}")
            return False
    
    def create_database_schema(self):
        """Create the database schema for financial knowledge articles"""
        if not self.driver:
            logger.error("Not connected to Neo4j")
            return
        
        with self.driver.session() as session:
            # Create constraints and indexes
            session.run("CREATE CONSTRAINT article_id IF NOT EXISTS FOR (a:Article) REQUIRE a.url IS UNIQUE")
            session.run("CREATE INDEX article_title IF NOT EXISTS FOR (a:Article) ON (a.title)")
            session.run("CREATE INDEX article_source IF NOT EXISTS FOR (a:Article) ON (a.source)")
            logger.info("Database schema created")
    
    def load_articles_to_neo4j(self, articles_file: str):
        """
        Load extracted articles into Neo4j database.
        
        Args:
            articles_file: Path to JSON file containing extracted articles
        """
        if not self.driver:
            logger.error("Not connected to Neo4j")
            return
        
        with open(articles_file, 'r', encoding='utf-8') as f:
            articles = json.load(f)
        
        with self.driver.session() as session:
            # Clear existing data
            session.run("MATCH (n) DETACH DELETE n")
            
            # Create article nodes
            for article in articles:
                if article['status'] == 'success':
                    session.run("""
                        CREATE (a:Article {
                            url: $url,
                            title: $title,
                            content: $content,
                            summary: $summary,
                            source: $source,
                            extraction_time: $extraction_time
                        })
                    """, **article)
            
            logger.info(f"Loaded {len(articles)} articles to Neo4j")
    
    def identify_causal_relationships(self) -> List[Dict]:
        """
        Identify potential causal relationships between financial knowledge articles.
        
        Returns:
            List of identified relationships
        """
        if not self.driver:
            logger.error("Not connected to Neo4j")
            return []
        
        relationships = []
        
        with self.driver.session() as session:
            # Get all articles
            result = session.run("MATCH (a:Article) RETURN a")
            articles = [record['a'] for record in result]
            
            # Analyze relationships between articles
            for i, article1 in enumerate(articles):
                for j, article2 in enumerate(articles[i+1:], i+1):
                    relationship = self._analyze_relationship(article1, article2)
                    if relationship:
                        relationships.append(relationship)
                        
                        # Create relationship in Neo4j
                        session.run("""
                            MATCH (a1:Article {url: $url1})
                            MATCH (a2:Article {url: $url2})
                            CREATE (a1)-[r:RELATES_TO {
                                type: $type,
                                strength: $strength,
                                keywords: $keywords,
                                description: $description
                            }]->(a2)
                        """, **relationship)
        
        logger.info(f"Identified {len(relationships)} relationships")
        return relationships
    
    def _analyze_relationship(self, article1: Dict, article2: Dict) -> Optional[Dict]:
        """
        Analyze the relationship between two articles.
        
        Args:
            article1: First article
            article2: Second article
            
        Returns:
            Relationship information if found, None otherwise
        """
        # Combine content for analysis
        content1 = f"{article1['title']} {article1['content']}"
        content2 = f"{article2['title']} {article2['content']}"
        
        # Check for direct causal keywords
        causal_connections = self._find_causal_keywords(content1, content2)
        
        # Check for financial indicator relationships
        indicator_connections = self._find_financial_indicators(content1, content2)
        
        # Calculate semantic similarity
        similarity = self._calculate_similarity(content1, content2)
        
        # Determine relationship type and strength
        if causal_connections or indicator_connections:
            relationship_type = "CAUSAL" if causal_connections else "RELATED"
            strength = self._calculate_relationship_strength(
                causal_connections, indicator_connections, similarity
            )
            
            return {
                'url1': article1['url'],
                'url2': article2['url'],
                'type': relationship_type,
                'strength': strength,
                'keywords': list(causal_connections | indicator_connections),
                'description': f"Relationship between {article1['title']} and {article2['title']}"
            }
        
        return None
    
    def _find_causal_keywords(self, content1: str, content2: str) -> set:
        """Find causal keywords that connect two pieces of content"""
        content1_lower = content1.lower()
        content2_lower = content2.lower()
        
        connections = set()
        for keyword in self.causal_keywords:
            if keyword in content1_lower or keyword in content2_lower:
                connections.add(keyword)
        
        return connections
    
    def _find_financial_indicators(self, content1: str, content2: str) -> set:
        """Find financial indicator relationships"""
        connections = set()
        
        for indicator, related_terms in self.financial_indicators.items():
            if (indicator in content1.lower() and 
                any(term in content2.lower() for term in related_terms)):
                connections.add(f"{indicator}_affects_{related_terms[0]}")
            elif (indicator in content2.lower() and 
                  any(term in content1.lower() for term in related_terms)):
                connections.add(f"{indicator}_affects_{related_terms[0]}")
        
        return connections
    
    def _calculate_similarity(self, content1: str, content2: str) -> float:
        """Calculate semantic similarity between two pieces of content"""
        try:
            # Use TF-IDF and cosine similarity
            vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
            tfidf_matrix = vectorizer.fit_transform([content1, content2])
            similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
            return similarity
        except Exception as e:
            logger.warning(f"Similarity calculation failed: {e}")
            return 0.0
    
    def _calculate_relationship_strength(self, causal_connections: set, 
                                      indicator_connections: set, similarity: float) -> float:
        """Calculate the strength of a relationship"""
        strength = 0.0
        
        # Causal connections contribute more to strength
        strength += len(causal_connections) * 0.4
        
        # Indicator connections contribute moderately
        strength += len(indicator_connections) * 0.3
        
        # Semantic similarity contributes to strength
        strength += similarity * 0.3
        
        return min(strength, 1.0)
    
    def create_visualization(self, output_file: str = "causal_graph.html"):
        """
        Create an interactive visualization of the causal relationships.
        
        Args:
            output_file: Output HTML file for the visualization
        """
        if not self.driver:
            logger.error("Not connected to Neo4j")
            return
        
        # Query relationships from Neo4j
        with self.driver.session() as session:
            result = session.run("""
                MATCH (a1:Article)-[r:RELATES_TO]->(a2:Article)
                RETURN a1.title as source, a2.title as target, r.type as type, 
                       r.strength as strength, r.keywords as keywords
            """)
            
            relationships = [record for record in result]
        
        if not relationships:
            logger.warning("No relationships found for visualization")
            return
        
        # Create Plotly network graph
        fig = self._create_network_graph(relationships)
        
        # Save to HTML file
        fig.write_html(output_file)
        logger.info(f"Visualization saved to {output_file}")
        
        return fig

    def generate_relationships_from_articles(self, articles: List[Dict], max_nodes: int = 20,
                                             similarity_threshold: float = 0.18, max_edges: int = 50) -> List[Dict]:
        """
        Generate a richer set of relationships directly from extracted articles using TF-IDF similarity
        and simple keyword cues. This is used when Neo4j is unavailable.
        """
        # Limit to successful items and cap nodes
        docs = []
        titles = []
        for a in articles:
            if a.get('status') == 'success' and a.get('title') and a.get('content'):
                titles.append(a['title'])
                docs.append(f"{a['title']} {a['content']}")
                if len(titles) >= max_nodes:
                    break

        if len(docs) < 2:
            return []

        # TF-IDF similarity
        vectorizer = TfidfVectorizer(stop_words='english', max_features=3000)
        X = vectorizer.fit_transform(docs)
        S = cosine_similarity(X)

        relationships = []
        seen_pairs = set()
        # Collect high-similarity pairs
        for i in range(len(titles)):
            for j in range(i + 1, len(titles)):
                sim = float(S[i, j])
                if sim >= similarity_threshold:
                    pair = (titles[i], titles[j])
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        relationships.append({
                            'source': titles[i],
                            'target': titles[j],
                            'type': 'RELATED' if sim < 0.35 else 'CAUSAL',
                            'strength': min(1.0, 0.3 + sim),
                            'keywords': []
                        })
        # Trim edges
        relationships = sorted(relationships, key=lambda r: r['strength'], reverse=True)[:max_edges]
        return relationships
    
    def _create_network_graph(self, relationships: List[Dict]) -> go.Figure:
        """Create a network graph using Plotly"""
        # Extract nodes and edges
        nodes = set()
        edges = []
        
        for rel in relationships:
            nodes.add(rel['source'])
            nodes.add(rel['target'])
            edges.append({
                'source': rel['source'],
                'target': rel['target'],
                'type': rel['type'],
                'strength': rel['strength'],
                'keywords': rel['keywords']
            })
        
        nodes = list(nodes)
        node_indices = {node: i for i, node in enumerate(nodes)}
        
        # Create edge traces
        edge_x = []
        edge_y = []
        edge_text = []
        
        for edge in edges:
            x0, y0 = self._get_node_position(node_indices[edge['source']], len(nodes))
            x1, y1 = self._get_node_position(node_indices[edge['target']], len(nodes))
            
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
            
            edge_text.append(f"Type: {edge['type']}<br>Strength: {edge['strength']:.2f}<br>Keywords: {', '.join(edge['keywords'])}")
        
        edge_trace = go.Scatter(
            x=edge_x, y=edge_y,
            line=dict(width=2, color='#888'),
            hoverinfo='text',
            mode='lines',
            text=edge_text
        )
        
        # Create node trace
        node_x = []
        node_y = []
        node_text = []
        
        for i, node in enumerate(nodes):
            x, y = self._get_node_position(i, len(nodes))
            node_x.append(x)
            node_y.append(y)
            node_text.append(node)
        
        node_trace = go.Scatter(
            x=node_x, y=node_y,
            mode='markers+text',
            hoverinfo='text',
            text=node_text,
            textposition="top center",
            marker=dict(
                size=20,
                color='lightblue',
                line=dict(width=2, color='DarkSlateGrey')
            )
        )
        
        # Create layout
        layout = go.Layout(
            title='Financial Knowledge Causal Relationships',
            showlegend=False,
            hovermode='closest',
            margin=dict(b=20, l=5, r=5, t=40),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)
        )
        
        fig = go.Figure(data=[edge_trace, node_trace], layout=layout)
        return fig
    
    def _get_node_position(self, index: int, total_nodes: int) -> Tuple[float, float]:
        """Calculate node position in a circular layout"""
        angle = 2 * np.pi * index / total_nodes
        radius = 1.0
        x = radius * np.cos(angle)
        y = radius * np.sin(angle)
        return x, y
    
    def query_relationships(self, query: str) -> List[Dict]:
        """
        Query relationships from the graph database.
        
        Args:
            query: Cypher query string
            
        Returns:
            Query results
        """
        if not self.driver:
            logger.error("Not connected to Neo4j")
            return []
        
        try:
            with self.driver.session() as session:
                result = session.run(query)
                return [record.data() for record in result]
        except Exception as e:
            logger.error(f"Query failed: {e}")
            return []
    
    def close_connection(self):
        """Close the Neo4j connection"""
        if self.driver:
            self.driver.close()
            logger.info("Neo4j connection closed")

def main():
    """Main function to demonstrate the causal relationship visualizer"""
    # Initialize visualizer
    visualizer = CausalRelationshipVisualizer()
    
    # Try to connect to Neo4j (will fail if not running locally)
    if visualizer.connect_to_neo4j():
        try:
            # Create schema
            visualizer.create_database_schema()
            
            # Load articles (assuming they exist)
            articles_file = 'extracted_articles.json'
            try:
                visualizer.load_articles_to_neo4j(articles_file)
                
                # Identify relationships
                relationships = visualizer.identify_causal_relationships()
                
                # Create visualization
                visualizer.create_visualization()
                
                # Example queries
                print("\n=== Example Graph Queries ===")
                
                # Get all relationships
                all_rels = visualizer.query_relationships(
                    "MATCH (a1:Article)-[r:RELATES_TO]->(a2:Article) RETURN a1.title, r.type, a2.title LIMIT 5"
                )
                print("Sample relationships:", all_rels)
                
                # Get causal relationships
                causal_rels = visualizer.query_relationships(
                    "MATCH (a1:Article)-[r:RELATES_TO]->(a2:Article) WHERE r.type = 'CAUSAL' RETURN a1.title, a2.title, r.strength ORDER BY r.strength DESC LIMIT 5"
                )
                print("Top causal relationships:", causal_rels)
                
            except FileNotFoundError:
                logger.warning(f"Articles file {articles_file} not found. Run the extractor first.")
            
        finally:
            visualizer.close_connection()
    else:
        logger.warning("Neo4j not available. Creating mock visualization...")
        
        # Create a mock visualization for demonstration
        mock_relationships = [
            {'source': 'Interest Rate', 'target': 'Inflation', 'type': 'CAUSAL', 'strength': 0.8, 'keywords': ['affects', 'influences']},
            {'source': 'Economic Growth', 'target': 'Employment', 'type': 'CAUSAL', 'strength': 0.9, 'keywords': ['drives', 'creates']},
            {'source': 'Market Volatility', 'target': 'Investor Sentiment', 'type': 'RELATED', 'strength': 0.7, 'keywords': ['impacts']}
        ]
        
        visualizer = CausalRelationshipVisualizer()
        fig = visualizer._create_network_graph(mock_relationships)
        fig.write_html("mock_causal_graph.html")
        logger.info("Mock visualization saved to mock_causal_graph.html")

if __name__ == "__main__":
    main()
