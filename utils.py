# Utility functions
import os
import logging
from typing import List, Dict, Any, Optional
from langchain.schema import Document
from langchain.document_loaders import (
    TextLoader,
    PyPDFLoader,
    UnstructuredWordDocumentLoader,
    CSVLoader,
    JSONLoader
)
import hashlib
import json

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)

class DocumentProcessor:
    """Utility class for processing various document types"""
    
    @staticmethod
    def load_document(file_path: str, file_type: Optional[str] = None) -> List[Document]:
        """Load document based on file type"""
        
        if not file_type:
            # Detect file type from extension
            _, ext = os.path.splitext(file_path)
            file_type = ext.lower().lstrip('.')
        
        try:
            if file_type in ['txt', 'text']:
                loader = TextLoader(file_path)
            elif file_type == 'pdf':
                loader = PyPDFLoader(file_path)
            elif file_type in ['doc', 'docx']:
                loader = UnstructuredWordDocumentLoader(file_path)
            elif file_type == 'csv':
                loader = CSVLoader(file_path)
            elif file_type == 'json':
                loader = JSONLoader(
                    file_path,
                    jq_schema='.[]',
                    text_content=False
                )
            else:
                raise ValueError(f"Unsupported file type: {file_type}")
            
            documents = loader.load()
            
            # Add metadata
            for doc in documents:
                doc.metadata['source_file'] = os.path.basename(file_path)
                doc.metadata['file_type'] = file_type
                doc.metadata['doc_id'] = DocumentProcessor.generate_doc_id(doc.page_content)
            
            return documents
            
        except Exception as e:
            logger.error(f"Error loading document {file_path}: {e}")
            raise
    
    @staticmethod
    def generate_doc_id(content: str) -> str:
        """Generate unique ID for document content"""
        return hashlib.md5(content.encode()).hexdigest()[:12]
    
    @staticmethod
    def process_text(text: str, metadata: Optional[Dict[str, Any]] = None) -> Document:
        """Process raw text into Document"""
        doc = Document(
            page_content=text,
            metadata=metadata or {}
        )
        doc.metadata['doc_id'] = DocumentProcessor.generate_doc_id(text)
        return doc
    
    @staticmethod
    def load_knowledge_base(knowledge_base_path: str) -> List[Document]:
        """Load all documents from the knowledge base PDFs folder"""
        documents = []
        
        if not os.path.exists(knowledge_base_path):
            logger.warning(f"Knowledge base path does not exist: {knowledge_base_path}")
            return documents
        
        # Get all PDF files from the knowledge base folder
        for filename in os.listdir(knowledge_base_path):
            if filename.lower().endswith('.pdf'):
                file_path = os.path.join(knowledge_base_path, filename)
                try:
                    logger.info(f"Loading document: {filename}")
                    docs = DocumentProcessor.load_document(file_path)
                    documents.extend(docs)
                    logger.info(f"Successfully loaded {len(docs)} chunks from {filename}")
                except Exception as e:
                    logger.error(f"Error loading {filename}: {e}")
                    continue
        
        logger.info(f"Total documents loaded from PDFs folder: {len(documents)}")
        return documents

class QueryOptimizer:
    """Utilities for query optimization"""
    
    @staticmethod
    def expand_acronyms(query: str, acronym_dict: Optional[Dict[str, str]] = None) -> str:
        """Expand known acronyms in query"""
        if not acronym_dict:
            acronym_dict = {
                'AI': 'Artificial Intelligence',
                'ML': 'Machine Learning',
                'DL': 'Deep Learning',
                'NLP': 'Natural Language Processing',
                'RAG': 'Retrieval Augmented Generation',
                'LLM': 'Large Language Model'
            }
        
        words = query.split()
        expanded = []
        for word in words:
            upper_word = word.upper()
            if upper_word in acronym_dict:
                expanded.append(f"{word} ({acronym_dict[upper_word]})")
            else:
                expanded.append(word)
        
        return " ".join(expanded)
    
    @staticmethod
    def remove_stop_words(query: str) -> str:
        """Remove common stop words from query"""
        stop_words = {
            'the', 'is', 'at', 'which', 'on', 'and', 'a', 'an',
            'as', 'are', 'was', 'were', 'be', 'been', 'being',
            'have', 'has', 'had', 'do', 'does', 'did', 'will',
            'would', 'could', 'should', 'may', 'might', 'must',
            'can', 'shall', 'to', 'of', 'in', 'for', 'with',
            'by', 'from', 'about', 'into', 'through', 'during',
            'before', 'after', 'above', 'below', 'up', 'down',
            'out', 'off', 'over', 'under', 'again', 'further'
        }
        
        words = query.lower().split()
        filtered = [w for w in words if w not in stop_words]
        return " ".join(filtered)
    
    @staticmethod
    def extract_keywords(query: str, max_keywords: int = 5) -> List[str]:
        """Extract important keywords from query"""
        # Remove stop words first
        cleaned = QueryOptimizer.remove_stop_words(query)
        
        # Split and sort by length (longer words often more specific)
        words = cleaned.split()
        words.sort(key=len, reverse=True)
        
        # Return top keywords
        return words[:max_keywords]

class ResponseFormatter:
    """Utilities for formatting responses"""
    
    @staticmethod
    def format_sources(sources: List[Dict[str, Any]]) -> str:
        """Format sources for display"""
        if not sources:
            return "No sources available."
        
        formatted = []
        for i, source in enumerate(sources, 1):
            source_type = source.get('type', 'unknown')
            content = source.get('content', '')[:100]
            formatted.append(f"{i}. [{source_type}] {content}...")
        
        return "\n".join(formatted)
    
    @staticmethod
    def create_citation(text: str, sources: List[Dict[str, Any]]) -> str:
        """Add citations to text"""
        if not sources:
            return text
        
        # Add citations at the end
        citations = "\n\nSources:\n" + ResponseFormatter.format_sources(sources)
        return text + citations
    
    @staticmethod
    def highlight_keywords(text: str, keywords: List[str]) -> str:
        """Highlight keywords in text"""
        for keyword in keywords:
            text = text.replace(keyword, f"**{keyword}**")
        return text

class MetricsCollector:
    """Collect and analyze system metrics"""
    
    def __init__(self):
        self.metrics = {
            'queries_processed': 0,
            'avg_response_time': 0,
            'kb_hits': 0,
            'web_searches': 0,
            'errors': 0
        }
    
    def record_query(self, response_time: float, kb_hit: bool, web_search_used: bool):
        """Record metrics for a query"""
        self.metrics['queries_processed'] += 1
        
        # Update average response time
        n = self.metrics['queries_processed']
        self.metrics['avg_response_time'] = (
            (self.metrics['avg_response_time'] * (n - 1) + response_time) / n
        )
        
        if kb_hit:
            self.metrics['kb_hits'] += 1
        if web_search_used:
            self.metrics['web_searches'] += 1
    
    def record_error(self):
        """Record an error"""
        self.metrics['errors'] += 1
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get current metrics"""
        return self.metrics.copy()
    
    def reset_metrics(self):
        """Reset all metrics"""
        self.metrics = {
            'queries_processed': 0,
            'avg_response_time': 0,
            'kb_hits': 0,
            'web_searches': 0,
            'errors': 0
        }

# Singleton instances
document_processor = DocumentProcessor()
query_optimizer = QueryOptimizer()
response_formatter = ResponseFormatter()
metrics_collector = MetricsCollector()