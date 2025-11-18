import os
import fitz
from hnsw_indexing import Indexing
from embedding_handler import EmbeddingHandler
import numpy as np
class FileHandler:
    def __init__(self, file_path, model_name="llama3"):
        """
        Initialize FileHandler with a file path.
        
        Args:
            file_path: Path to the file to process
            model_name: Ollama model name for embeddings (default: "llama3")
        """
        self.file_path = file_path
        self.file_text = ""
        
        # Initialize embedding handler
        self.embedding_handler = EmbeddingHandler(model_name=model_name)
        
        # Initialize index (will be created when chunks are embedded)
        self.index = None
        self.chunks = []

    def is_supported_file_type(self):
        """Check if the file type is supported (.txt or .pdf)"""
        extension = os.path.splitext(self.file_path)[1].lower()
        return extension in (".txt", ".pdf")

    def extract_text(self):
        """Extract text from the file (supports .txt and .pdf)"""
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"File not found: {self.file_path}")
        if not self.is_supported_file_type():
            raise ValueError("Unsupported file type. Only .txt and .pdf are supported.")

        if self.file_path.lower().endswith(".txt"):
            with open(self.file_path, "r", encoding="utf-8") as f:
                text = f.read()
        else:
            doc = fitz.open(self.file_path)
            pages = [page.get_text() for page in doc]
            text = "\n".join(pages)
            doc.close()

        self.file_text = text
        return text

    def tokenize(self):
        """
        Tokenize the entire file text (for analysis purposes only).
        NOT needed for vector DB chunking.
        """
        if not self.file_text:
            self.extract_text()
        
        return self.embedding_handler.tokenize(self.file_text)

    def get_chunks(self):
        """
        Get semantic chunks using LlamaIndex.
        Returns list of strings ready for embedding.
        """
        if not self.file_text:
            self.extract_text()
        
        self.chunks = self.embedding_handler.get_chunks(self.file_text)
        return self.chunks

    def get_embeddings(self):
        """Get embeddings for all chunks in the document."""
        if not self.file_text:
            self.extract_text()

        chunks = self.get_chunks()
        embeddings = self.embedding_handler.get_embeddings_for_chunks(chunks)

        return embeddings
    
    def create_index(self):
        """
        Create HNSW index from document chunks.
        Returns the created index.
        """
        if not self.file_text:
            self.extract_text()
        
        # Get chunks and embeddings
        self.chunks, embeddings = self.embedding_handler.get_embeddings_from_text(self.file_text)
        embeddings_array = np.array(embeddings)
        
        # Initialize index with correct dimension
        dim = embeddings_array.shape[1]
        num_elements = embeddings_array.shape[0]
        self.index = Indexing(dim=dim, num_elements=num_elements)
        
        # Add embeddings to index
        self.index.add_elements(embeddings_array)
        
        return self.index
    
    def search(self, query, k=5):
        """
        Search for similar chunks using a query.
        
        Args:
            query: Query string
            k: Number of results to return
        
        Returns:
            List of (chunk_text, distance) tuples
        """
        if self.index is None:
            raise ValueError("Index not created. Call create_index() first.")
        
        # Limit k to number of available chunks
        k = min(k, len(self.chunks))
        
        # Get query embedding
        query_embedding = np.array([self.embedding_handler.get_embedding_for_query(query)])
        
        # Search
        labels, distances = self.index.search_queries(query_embedding, k=k)
        
        # Return chunks with distances
        results = [(self.chunks[idx], dist) for idx, dist in zip(labels[0], distances[0])]
        return results

if __name__ == "__main__":
    fh = FileHandler("Instamart-coverletter.pdf")
    chunks = fh.get_chunks()
    
    print(f"Total chunks: {len(chunks)}\n")
    for i, chunk in enumerate(chunks, 1):
        print(f"--- Chunk {i} ({len(chunk)} chars) ---")
        print(chunk[:200] + "..." if len(chunk) > 200 else chunk)
        print("\n")

    print("\n\n\n")
    print("=====================")
    vector = fh.get_embeddings()
    # print(vector)  # Show the first 100 characters of the vector

    fh.create_index()

    results = fh.search(query='''My
primary tech stack has been around Python and FastAPI, with occasional use cases for JavaScript
and Express. I have worked on containerizing their application, building CI/CD pipelines, hosting''')
    
    print("\n--- Search Results ---")
    for i, (chunk, distance) in enumerate(results, 1):
        print(f"\nResult {i} (distance: {distance:.4f}):")
        print(chunk[:200] + "..." if len(chunk) > 200 else chunk)

