import os
import fitz
import nltk
from nltk.tokenize import word_tokenize
from langchain_text_splitters import RecursiveCharacterTextSplitter

class FileHandler:
    def __init__(self, file_path, chunk_size=2000, chunk_overlap=200):
        """
        Initialize FileHandler with a file path and chunking parameters.
        
        Args:
            file_path: Path to the file to process
            chunk_size: Maximum size of each chunk (default: 500)
            chunk_overlap: Overlap between chunks (default: 100)
        """
        self.file_path = file_path
        self.file_text = ""
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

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
            doc.close()  # Close the PDF document

        self.file_text = text
        return text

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

    def tokenize(self):
        """
        Tokenize the entire file text (for analysis purposes only).
        NOT needed for vector DB chunking.
        """
        if not self.file_text:
            self.extract_text()

        try:
            self._ensure_tokenizers()
            return word_tokenize(self.file_text)
        except LookupError:
            import re
            return re.findall(r"\w+|[^\w\s]", self.file_text)

    def get_chunks(self):
        """
        Get text chunks ready for embedding.
        Returns list of strings, NOT token lists.
        """
        if not self.file_text:
            self.extract_text()
        return self.text_splitter.split_text(self.file_text)
    


if __name__ == "__main__":
    # Usage example
    file_path = "/Users/sri/Desktop/self/vector-db/Instamart-coverletter.pdf"
    
    # Create handler
    fh = FileHandler(file_path, chunk_size=500, chunk_overlap=100)
    
    # Extract text
    text = fh.extract_text()
    print("=" * 50)
    print("EXTRACTED TEXT:")
    print("=" * 50)
    print(text[:200] + "...\n")  # Print first 200 chars
    
    # Get chunks (ready for embedding)
    chunks = fh.get_chunks()
    print("=" * 50)
    print(f"CHUNKS (Total: {len(chunks)}):")
    print("=" * 50)
    for i, chunk in enumerate(chunks, 1):
        print(f"\n--- Chunk {i} ({len(chunk)} characters) ---")
        print(chunk[:150] + "..." if len(chunk) > 150 else chunk)
    