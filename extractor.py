import pandas as pd
import requests
from bs4 import BeautifulSoup
import time
import concurrent.futures
from urllib.parse import urlparse
import logging
from typing import Dict, List, Optional
import json
from dataclasses import dataclass
import re
from transformers import pipeline
import os
import glob
import random

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class ArticleData:
    """Data structure for extracted article information"""
    url: str
    title: str
    content: str
    summary: str
    source: str
    extraction_time: str
    status: str

class FinancialArticleExtractor:
    """
    A scalable web scraper for extracting financial knowledge articles.
    Designed to handle 1,000+ articles with rate limiting and parallel processing.
    """
    
    def __init__(self, max_workers: int = 5, delay: float = 1.0, local_investopedia_dir: Optional[str] = 'investopedia-asp'):
        """
        Initialize the extractor with configurable parameters.
        
        Args:
            max_workers: Maximum number of concurrent workers
            delay: Delay between requests in seconds (rate limiting)
        """
        self.max_workers = max_workers
        self.delay = delay
        self.local_investopedia_dir = local_investopedia_dir
        self.session = requests.Session()

        # Pool of desktop and mobile User-Agents
        self.user_agents = [
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36',
            'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4 Safari/605.1.15',
            'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0 Safari/537.36',
            'Mozilla/5.0 (iPhone; CPU iPhone OS 17_4 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4 Mobile/15E148 Safari/604.1',
            'Mozilla/5.0 (iPad; CPU OS 17_4 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4 Mobile/15E148 Safari/604.1'
        ]
        
        # Initialize summarization pipeline
        try:
            self.summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
        except Exception as e:
            logger.warning(f"Could not load summarization model: {e}")
            self.summarizer = None
    
    def extract_single_article(self, url: str, source: str) -> ArticleData:
        """
        Extract information from a single article URL.
        
        Args:
            url: The URL to extract from
            source: The source identifier (wiki, investopedia, etc.)
            
        Returns:
            ArticleData object containing extracted information
        """
        try:
            logger.info(f"Extracting from: {url}")
            
            # If Investopedia, use local mirror only; skip delay
            if source != 'investopedia':
                time.sleep(self.delay)
            
            # Prefer local Investopedia mirror; do not hit network for Investopedia
            response = None
            local_html: Optional[str] = None
            if source == 'investopedia':
                local_html = self._read_local_investopedia_html(url)
                if local_html is None:
                    raise RuntimeError(f"Local Investopedia HTML not found for URL: {url}")
            else:
                response = self._fetch(url)

            title = ''
            content = ''
            if local_html is not None:
                soup = BeautifulSoup(local_html, 'html.parser')
                title = self._extract_title(soup, source)
                content = self._extract_content(soup, source)
            else:
                # Parse HTML
                soup = BeautifulSoup(response.content, 'html.parser')
                
                # Extract title
                title = self._extract_title(soup, source)
                
                # Extract content
                content = self._extract_content(soup, source)
            
            # Generate summary
            summary = self._generate_summary(content)
            
            return ArticleData(
                url=url,
                title=title,
                content=content,
                summary=summary,
                source=source,
                extraction_time=time.strftime('%Y-%m-%d %H:%M:%S'),
                status='success'
            )
            
        except Exception as e:
            logger.error(f"Error extracting from {url}: {str(e)}")
            return ArticleData(
                url=url,
                title='',
                content='',
                summary='',
                source=source,
                extraction_time=time.strftime('%Y-%m-%d %H:%M:%S'),
                status=f'error: {str(e)}'
            )
    
    def _extract_title(self, soup: BeautifulSoup, source: str) -> str:
        """Extract title based on source type"""
        if source == 'wiki':
            # Wikipedia title extraction
            title_elem = soup.find('h1', {'id': 'firstHeading'})
            if title_elem:
                return title_elem.get_text().strip()
        elif source == 'investopedia':
            # Investopedia title extraction
            title_elem = soup.find('h1') or soup.find('title')
            if title_elem:
                return title_elem.get_text().strip()
        
        # Fallback to page title
        title_elem = soup.find('title')
        return title_elem.get_text().strip() if title_elem else 'No title found'
    
    def _extract_content(self, soup: BeautifulSoup, source: str) -> str:
        """Extract meaningful content based on source type"""
        if source == 'wiki':
            # Wikipedia content extraction
            content_div = soup.find('div', {'id': 'mw-content-text'})
            if content_div:
                # Remove navigation, references, etc.
                for elem in content_div.find_all(['table', 'div', 'span'], class_=re.compile(r'nav|ref|toc|infobox')):
                    elem.decompose()
                
                # Get paragraphs
                paragraphs = content_div.find_all('p')
                content = ' '.join([p.get_text().strip() for p in paragraphs if p.get_text().strip()])
                return content[:5000]  # Limit content length
        
        elif source == 'investopedia':
            # Investopedia content extraction
            content_div = soup.find('div', class_=re.compile(r'content|article-body'))
            if content_div:
                paragraphs = content_div.find_all('p')
                content = ' '.join([p.get_text().strip() for p in paragraphs if p.get_text().strip()])
                return content[:5000]
        
        # Fallback: get all paragraph text
        paragraphs = soup.find_all('p')
        content = ' '.join([p.get_text().strip() for p in paragraphs if p.get_text().strip()])
        return content[:5000]

    def _build_headers(self, url: str) -> Dict[str, str]:
        """Construct realistic headers with rotated User-Agent and proper Referer."""
        parsed = urlparse(url)
        host = parsed.hostname or ""

        ua = random.choice(self.user_agents)
        headers = {
            'User-Agent': ua,
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.9',
            'Cache-Control': 'no-cache',
            'Pragma': 'no-cache',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
            'DNT': '1',
            'Referer': f'https://{host}/' if host else 'https://www.google.com/'
        }
        return headers

    def _fetch(self, url: str) -> requests.Response:
        """Fetch a URL with header rotation and targeted 403 handling."""
        last_exc: Optional[Exception] = None
        for attempt in range(1, 6):
            try:
                headers = self._build_headers(url)
                resp = self.session.get(url, headers=headers, timeout=30, allow_redirects=True)
                if resp.status_code == 403:
                    # Try again with different UA and Google referer after short backoff
                    time.sleep(self.delay + attempt * 0.5)
                    # Force a Google referer and mobile UA on next try
                    headers = self._build_headers(url)
                    headers['Referer'] = 'https://www.google.com/'
                    headers['User-Agent'] = random.choice(self.user_agents)
                    resp = self.session.get(url, headers=headers, timeout=30, allow_redirects=True)
                resp.raise_for_status()
                return resp
            except Exception as exc:
                last_exc = exc
                # Progressive backoff
                time.sleep(self.delay + attempt * 0.7)
                continue
        # If we got here, all attempts failed
        assert last_exc is not None
        raise last_exc

    # Removed remote readability fallback per user request (no retry/alternate fetch paths)

    def _derive_title_from_url(self, url: str) -> str:
        parsed = urlparse(url)
        slug = (parsed.path or '/').rstrip('/').split('/')[-1]
        slug = slug.replace('_', ' ').replace('-', ' ')
        return slug.title() if slug else url

    def _has_local_investopedia(self, url: str) -> bool:
        """Check if a local cached HTML file exists for this Investopedia URL."""
        if not self.local_investopedia_dir or not os.path.isdir(self.local_investopedia_dir):
            return False
        candidates = self._candidate_local_filenames(url)
        for c in candidates:
            if os.path.isfile(c):
                return True
        # Also try glob contains last segment
        last = (urlparse(url).path or '/').rstrip('/').split('/')[-1]
        matches = glob.glob(os.path.join(self.local_investopedia_dir, f"*{last}*"))
        return any(os.path.isfile(m) for m in matches)

    def _read_local_investopedia_html(self, url: str) -> Optional[str]:
        """Read local Investopedia HTML content if available (case-insensitive, fuzzy)."""
        base_dir = self.local_investopedia_dir or ''
        if not base_dir:
            return None
        if not os.path.isabs(base_dir):
            base_dir = os.path.join(os.getcwd(), base_dir)
        if not os.path.isdir(base_dir):
            return None

        candidates = [p.lower() for p in self._candidate_local_names(url)]

        def normalize(text: str) -> str:
            # Lowercase and remove all non-alphanumeric characters for fuzzy contains checks
            return re.sub(r'[^a-z0-9]', '', text.lower())

        norm_candidates = [normalize(c) for c in candidates]

        try:
            for root, _, files in os.walk(base_dir):
                for fname in files:
                    fname_l = fname.lower()
                    fname_noext = os.path.splitext(fname_l)[0]
                    norm_fname = normalize(fname_noext)

                    # match if filename contains any candidate token (case-insensitive) or normalized contains
                    basic_hit = any(token in fname_l for token in candidates)
                    norm_hit = any(token in norm_fname for token in norm_candidates)
                    if basic_hit or norm_hit:
                        full_path = os.path.join(root, fname)
                        try:
                            with open(full_path, 'r', encoding='utf-8', errors='ignore') as f:
                                logger.info(f"Using local Investopedia file: {full_path}")
                                return f.read()
                        except Exception:
                            continue
        except Exception:
            return None
        return None

    def _candidate_local_names(self, url: str) -> List[str]:
        """Build likely name tokens for matching local filenames (case-insensitive)."""
        parsed = urlparse(url)
        path = (parsed.path or '/').strip('/')  # terms/i/investing.asp
        last = path.split('/')[-1]  # investing.asp
        name_no_ext = last.rsplit('.', 1)[0] if '.' in last else last  # investing
        safe_path = path.replace('/', '_')  # terms_i_investing.asp
        tokens = [
            last,
            safe_path,
            name_no_ext,
        ]
        # Also include without dashes/underscores
        tokens.append(name_no_ext.replace('-', ' ').replace('_', ' '))
        return list({t for t in tokens if t})
    
    def _generate_summary(self, content: str) -> str:
        """Generate a summary of the content"""
        if not content or len(content) < 100:
            return content
        
        if self.summarizer:
            try:
                # Truncate content if too long for the model
                truncated_content = content[:1024]
                summary = self.summarizer(truncated_content, max_length=130, min_length=30, do_sample=False)
                return summary[0]['summary_text']
            except Exception as e:
                logger.warning(f"Summarization failed: {e}")
        
        # Fallback: simple summary (first few sentences)
        sentences = content.split('. ')
        return '. '.join(sentences[:3]) + '.'
    
    def extract_batch(self, csv_file: str, output_file: str = 'extracted_articles.json') -> List[ArticleData]:
        """
        Extract articles from a CSV file containing URLs.
        
        Args:
            csv_file: Path to CSV file with URL data
            output_file: Output file for extracted data
            
        Returns:
            List of extracted ArticleData objects
        """
        # Read CSV
        df = pd.read_csv(csv_file)
        logger.info(f"Processing {len(df)} URLs from {csv_file}")
        
        # Prepare data for parallel processing
        urls_and_sources = [(row['URL'], row['source']) for _, row in df.iterrows()]
        
        # Process URLs in parallel
        extracted_articles = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all tasks
            future_to_url = {
                executor.submit(self.extract_single_article, url, source): url 
                for url, source in urls_and_sources
            }
            
            # Collect results as they complete
            for future in concurrent.futures.as_completed(future_to_url):
                url = future_to_url[future]
                try:
                    result = future.result()
                    extracted_articles.append(result)
                    logger.info(f"Completed extraction for: {url}")
                except Exception as e:
                    logger.error(f"Exception occurred for {url}: {e}")
        
        # Save results
        self._save_results(extracted_articles, output_file)
        
        # Print summary
        successful = sum(1 for article in extracted_articles if article.status == 'success')
        logger.info(f"Extraction complete: {successful}/{len(extracted_articles)} successful")
        
        return extracted_articles
    
    def _save_results(self, articles: List[ArticleData], output_file: str):
        """Save extracted articles to JSON file"""
        # Convert to dictionary format for JSON serialization
        articles_dict = []
        for article in articles:
            articles_dict.append({
                'url': article.url,
                'title': article.title,
                'content': article.content,
                'summary': article.summary,
                'source': article.source,
                'extraction_time': article.extraction_time,
                'status': article.status
            })
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(articles_dict, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Results saved to {output_file}")

def main():
    """Main function to demonstrate the extractor"""
    # Initialize extractor with conservative settings
    extractor = FinancialArticleExtractor(max_workers=3, delay=2.0)
    
    # Extract articles from CSV
    csv_file = 'FinCatch_Sources_Medium.csv'
    output_file = 'extracted_articles.json'
    
    try:
        articles = extractor.extract_batch(csv_file, output_file)
        
        # Display sample results
        print("\n=== Sample Extracted Articles ===")
        for i, article in enumerate(articles[:3]):
            print(f"\nArticle {i+1}:")
            print(f"Title: {article.title}")
            print(f"Source: {article.source}")
            print(f"Summary: {article.summary[:200]}...")
            print(f"Status: {article.status}")
            
    except Exception as e:
        logger.error(f"Extraction failed: {e}")

if __name__ == "__main__":
    main()
