"""Enterprise RAG Evaluation Platform."""
from .core import Passage, Retriever, chunk_text, grounding_score, precision_at_k, recall_at_k, tokenize

__version__ = "1.0.0"
__all__ = ["Passage", "Retriever", "chunk_text", "grounding_score", "precision_at_k", "recall_at_k", "tokenize", "__version__"]
