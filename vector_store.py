import os
import json
import logging
import numpy as np

logger = logging.getLogger("VectorStore")
UPLOAD_DIR = "storage/uploads"

def get_store_filepath(paper_id):
    return os.path.join(UPLOAD_DIR, f"paper_{paper_id}_vector_store.json")

def get_faiss_filepath(paper_id):
    return os.path.join(UPLOAD_DIR, f"paper_{paper_id}_faiss.index")

def build_vector_store(chunks: list, embeddings: list, paper_id: int):
    """
    Saves chunks and embeddings to local storage.
    Builds and saves a FAISS index if FAISS is available.
    Also saves a JSON file for metadata preservation and exact numpy similarity fallback.
    """
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    
    # 1. Save JSON store (holds text, page, section metadata, and raw embeddings)
    json_path = get_store_filepath(paper_id)
    vector_data = []
    
    for chunk, emb in zip(chunks, embeddings):
        vector_data.append({
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "page": chunk["page"],
            "section": chunk["section"],
            "embedding": emb
        })
        
    try:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(vector_data, f, ensure_ascii=False, indent=2)
        logger.info(f"[Vector Store] Chunks and metadata saved to JSON: {json_path}")
    except Exception as e:
        logger.error(f"[Vector Store] Failed to save JSON store: {e}")
        
    # 2. Try to build and save FAISS index
    try:
        import faiss
        emb_matrix = np.array(embeddings, dtype=np.float32)
        dimension = emb_matrix.shape[1]
        
        # Inner Product index (since we use normalized embeddings, this yields cosine similarity)
        index = faiss.IndexFlatIP(dimension)
        # Normalize vectors prior to indexing (SentenceTransformers are already normalized, but let's be safe)
        faiss.normalize_L2(emb_matrix)
        index.add(emb_matrix)
        
        faiss_path = get_faiss_filepath(paper_id)
        faiss.write_index(index, faiss_path)
        logger.info(f"[Vector Store] FAISS index written successfully to {faiss_path}")
    except Exception as e:
        logger.warning(f"[Vector Store] FAISS index creation skipped/failed: {e}. Falling back to numpy search.")

def search_vector_store(query_embedding: list, paper_id: int, top_k: int = 4) -> list:
    """
    Searches the vector database for the top_k most similar chunks.
    Tries FAISS first, then falls back to exact numpy-based cosine similarity.
    """
    json_path = get_store_filepath(paper_id)
    if not os.path.exists(json_path):
        logger.error(f"[Vector Store] Vector store file {json_path} does not exist!")
        return []
        
    # Attempt FAISS Search
    faiss_path = get_faiss_filepath(paper_id)
    if os.path.exists(faiss_path):
        try:
            import faiss
            index = faiss.read_index(faiss_path)
            q_vec = np.array([query_embedding], dtype=np.float32)
            faiss.normalize_L2(q_vec)
            
            # Search
            scores, indices = index.search(q_vec, top_k)
            
            # Load metadata chunks
            with open(json_path, "r", encoding="utf-8") as f:
                vector_data = json.load(f)
                
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(vector_data):
                    continue
                chunk = vector_data[idx]
                results.append({
                    "text": chunk["text"],
                    "page": chunk["page"],
                    "section": chunk["section"],
                    "score": float(score)
                })
            return results
        except Exception as e:
            logger.warning(f"[Vector Store] FAISS search failed: {e}. Falling back to numpy.")
            
    # NumPy Cosine Similarity Fallback
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            vector_data = json.load(f)
            
        if not vector_data:
            return []
            
        # Extract embeddings and query vector
        embeddings = np.array([chunk["embedding"] for chunk in vector_data], dtype=np.float32)
        q_vec = np.array(query_embedding, dtype=np.float32)
        
        # Normalize vectors for exact cosine similarity
        emb_norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        # Avoid division by zero
        emb_norms[emb_norms == 0] = 1e-10
        norm_embeddings = embeddings / emb_norms
        
        q_norm = np.linalg.norm(q_vec)
        if q_norm > 0:
            norm_q = q_vec / q_norm
        else:
            norm_q = q_vec
            
        # Calculate dot product
        similarities = np.dot(norm_embeddings, norm_q)
        
        # Sort indices descending
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            chunk = vector_data[idx]
            results.append({
                "text": chunk["text"],
                "page": chunk["page"],
                "section": chunk["section"],
                "score": float(similarities[idx])
            })
        return results
    except Exception as e:
        logger.error(f"[Vector Store] NumPy fallback search failed: {e}")
        return []
