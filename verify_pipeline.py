import os
import sys
import logging

# Configure basic logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Verification")

def test_imports():
    logger.info("--- Testing Imports ---")
    modules = [
        "ocr_processor",
        "pdf_processor",
        "chunker",
        "embedding",
        "vector_store",
        "retriever",
        "groq_chat",
        "summarizer",
        "report_generator",
        "routes"
    ]
    
    success = True
    for mod in modules:
        try:
            __import__(mod)
            logger.info(f"✓ Successfully imported {mod}")
        except Exception as e:
            logger.error(f"✗ Failed to import {mod}: {e}")
            success = False
            
    return success

def test_processing():
    logger.info("\n--- Testing PDF Processing, OCR, and Chunking ---")
    
    # Check if there is an uploaded file
    uploads_dir = "storage/uploads"
    files = [f for f in os.listdir(uploads_dir) if f.endswith(".pdf")]
    
    if not files:
        logger.warning("No PDF files found in storage/uploads. Skipping pipeline tests.")
        return
        
    test_file = os.path.join(uploads_dir, files[0])
    logger.info(f"Using test file: {test_file}")
    
    from pdf_processor import PDFProcessor
    from chunker import Chunker
    from embedding import EmbeddingGenerator
    from vector_store import build_vector_store, search_vector_store
    
    # 1. Test page extraction & cleaning
    pdf_proc = PDFProcessor()
    res = pdf_proc.extract_pages(test_file)
    if not res["success"]:
        logger.error(f"Failed to extract pages: {res.get('error')}")
        return
        
    logger.info(f"✓ Extracted {res['num_pages']} pages.")
    logger.info(f"Detected sections: {list(res['sections_map'].keys())}")
    
    # 2. Test chunking
    chunker = Chunker()
    chunks = chunker.chunk_paper(res["pages"], paper_id=999)
    if not chunks:
        logger.error("No chunks generated!")
        return
        
    logger.info(f"✓ Generated {len(chunks)} chunks.")
    logger.info(f"Sample chunk metadata: {chunks[0]}")
    
    # 3. Test embeddings
    logger.info("Generating embeddings (Sentence-Transformers or fallback)...")
    generator = EmbeddingGenerator()
    embs = generator.generate_embeddings([c["text"] for c in chunks[:5]])
    logger.info(f"✓ Generated {len(embs)} embeddings. Dimension: {len(embs[0])}")
    
    # 4. Test vector store build and search
    logger.info("Building vector store...")
    build_vector_store(chunks[:5], embs, paper_id=999)
    logger.info("✓ Vector store built.")
    
    logger.info("Testing vector search...")
    query_emb = embs[0]
    search_results = search_vector_store(query_emb, paper_id=999, top_k=2)
    logger.info(f"✓ Search returned {len(search_results)} results.")
    for idx, r in enumerate(search_results):
        logger.info(f"  Result {idx+1}: Page {r['page']}, Section {r['section']}, Score: {r['score']:.4f}")

def main():
    logger.info("Starting Redesigned Backend Verification")
    
    imports_ok = test_imports()
    if not imports_ok:
        logger.error("Imports failed. Make sure all files are created and dependencies are installed.")
        sys.exit(1)
        
    test_processing()
    logger.info("\nVerification run complete!")

if __name__ == "__main__":
    main()
