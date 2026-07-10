import re
import logging
import numpy as np

logger = logging.getLogger("Embedding")

class EmbeddingGenerator:
    _model = None
    _fallback_mode = False

    @classmethod
    def get_model(cls):
        """
        Lazy-loads the SentenceTransformer model and caches it.
        If it fails, sets fallback_mode to True.
        """
        if cls._model is None and not cls._fallback_mode:
            try:
                from sentence_transformers import SentenceTransformer
                logger.info("[Embedding] Loading SentenceTransformer 'all-MiniLM-L6-v2'...")
                # Download and cache local model
                cls._model = SentenceTransformer("all-MiniLM-L6-v2")
                logger.info("[Embedding] SentenceTransformer loaded successfully.")
            except Exception as e:
                logger.warning(f"[Embedding] Could not load SentenceTransformer: {e}. Falling back to TF-IDF vectorizer.")
                cls._fallback_mode = True
        return cls._model

    def generate_embeddings(self, texts: list) -> list:
        """
        Generates vector embeddings for a list of texts.
        Uses SentenceTransformers if available, otherwise falls back to a TF-IDF term frequency vector representation.
        
        Args:
            texts: List of strings to embed.
            
        Returns:
            list: List of float lists representing the embeddings.
        """
        if not texts:
            return []
            
        model = self.get_model()
        
        if model and not self._fallback_mode:
            try:
                # Generate embeddings using SentenceTransformer (runs on CPU/GPU depending on torch availability)
                embeddings = model.encode(texts, show_progress_bar=False)
                return [emb.tolist() for emb in embeddings]
            except Exception as e:
                logger.error(f"[Embedding] SentenceTransformer encoding failed: {e}. Attempting fallback...")
                
        # --- TF-IDF Fallback Vectorizer ---
        logger.info(f"[Embedding] Running fallback bag-of-words vectorizer for {len(texts)} chunks.")
        
        # Simple tokenization
        def tokenize(text):
            return [w for w in re.sub(r'[^\w\s]', '', text.lower()).split() if len(w) > 2]
            
        # 1. Build vocabulary of top words from the input texts
        vocab = set()
        word_counts = {}
        for text in texts:
            words = tokenize(text)
            for w in words:
                word_counts[w] = word_counts.get(w, 0) + 1
                
        # Select top 384 words (to match MiniLM dimensions)
        sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
        top_words = [item[0] for item in sorted_words[:384]]
        
        # Ensure we have at least some words
        if not top_words:
            top_words = ["paper", "model", "results", "method", "data"]
            
        vocab_map = {word: idx for idx, word in enumerate(top_words)}
        vector_dim = 384
        
        # 2. Compute term frequency vectors
        embeddings = []
        for text in texts:
            vec = np.zeros(vector_dim)
            words = tokenize(text)
            for w in words:
                if w in vocab_map:
                    vec[vocab_map[w]] += 1
            # Normalize vector (L2 norm)
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            embeddings.append(vec.tolist())
            
        return embeddings
