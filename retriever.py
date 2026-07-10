import logging
from embedding import EmbeddingGenerator
from vector_store import search_vector_store

logger = logging.getLogger("Retriever")

class Retriever:
    def __init__(self):
        self.embedding_generator = EmbeddingGenerator()

    def retrieve(self, query: str, paper_id: int, top_k: int = 4) -> list:
        """
        Embeds the query, searches the vector database, and returns the top K chunks.
        
        Args:
            query: The user's text question.
            paper_id: The ID of the research paper in the database.
            top_k: Number of relevant chunks to retrieve.
            
        Returns:
            list: List of matching chunks (with text, page number, section name, and similarity score).
        """
        logger.info(f"[Retriever] Retrieving context for query: '{query}' from Paper {paper_id}...")
        
        # 1. Generate query embedding
        query_embs = self.embedding_generator.generate_embeddings([query])
        if not query_embs:
            logger.warning("[Retriever] Failed to generate query embedding.")
            return []
            
        query_emb = query_embs[0]
        
        # 2. Query similarity search
        matching_chunks = search_vector_store(query_emb, paper_id, top_k=top_k)
        
        logger.info(f"[Retriever] Retrieved {len(matching_chunks)} chunks for query.")
        return matching_chunks
