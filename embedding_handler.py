
import nltk
from nltk.tokenize import word_tokenize
from llama_index.core.node_parser import SemanticSplitterNodeParser
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import Document
from langchain_ollama import OllamaEmbeddings
import numpy as np


class EmbeddingHandler:
    """
    Handles all embedding-related operations including chunking and tokenization.
    Can be used across different modules for consistent embedding generation.
    """
    
    def __init__(self, model_name="llama3"):
        """
        Initialize EmbeddingHandler with embedding model.
        
        Args:
            model_name: Name of the Ollama model to use (default: "llama3")
        """
        # Initialize embedding model
        self.embeddings = OllamaEmbeddings(model=model_name)
        
        # Initialize HuggingFace model for semantic splitting
        self.embed_model = HuggingFaceEmbedding(
            model_name="BAAI/bge-small-en-v1.5"
        )
        
        # Initialize semantic splitter
        self.splitter = SemanticSplitterNodeParser(
            embed_model=self.embed_model,
            buffer_size=1,
            breakpoint_percentile_threshold=90
        )
    
    def _ensure_tokenizers(self):
        """Ensure NLTK tokenizer resources are available"""
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt', quiet=True)
        try:
            nltk.data.find('tokenizers/punkt_tab/english')
        except LookupError:
            try:
                nltk.download('punkt_tab', quiet=True)
            except Exception:
                pass
    
    def tokenize(self, text):
        """
        Tokenize text using NLTK with fallback to regex.
        
        Args:
            text: Text to tokenize
            
        Returns:
            List of tokens
        """
        try:
            self._ensure_tokenizers()
            return word_tokenize(text)
        except LookupError:
            import re
            return re.findall(r"\w+|[^\w\s]", text)
    
    def get_chunks(self, text):
        """
        Get semantic chunks from text using LlamaIndex.
        
        Args:
            text: Text to chunk
            
        Returns:
            List of text chunks
        """
        doc = Document(text=text)
        nodes = self.splitter.get_nodes_from_documents([doc])
        return [node.text for node in nodes]
    
    def get_embeddings_for_chunks(self, chunks):
        """
        Generate embeddings for a list of text chunks.
        
        Args:
            chunks: List of text chunks
            
        Returns:
            List of embedding vectors
        """
        return self.embeddings.embed_documents(chunks)
    
    def get_embedding_for_query(self, query):
        """
        Generate embedding for a single query.
        
        Args:
            query: Query text
            
        Returns:
            Embedding vector
        """
        return self.embeddings.embed_query(query)
    
    def get_embeddings_from_text(self, text):
        """
        Complete pipeline: chunk text and generate embeddings.
        
        Args:
            text: Input text
            
        Returns:
            Tuple of (chunks, embeddings)
        """
        chunks = self.get_chunks(text)
        embeddings = self.get_embeddings_for_chunks(chunks)
        return chunks, embeddings

