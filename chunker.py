import re
import logging

logger = logging.getLogger("Chunker")

class Chunker:
    def __init__(self, chunk_size: int = 1200, chunk_overlap: int = 250):
        """
        Args:
            chunk_size: Target size in characters for each chunk.
            chunk_overlap: Overlap in characters between contiguous chunks in the same section.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_paper(self, pages_data: list, paper_id: int) -> list:
        """
        Chunks the extracted PDF pages intelligently by section and page.
        Does not split randomly; respects section boundaries and page numbers.
        
        Args:
            pages_data: List of page dicts from PDFProcessor.
            paper_id: DB ID of the paper (used to build unique chunk_ids).
            
        Returns:
            list: List of chunk dicts:
                {
                    "chunk_id": str,
                    "text": str,
                    "page": int,
                    "section": str
                }
        """
        logger.info(f"[Chunker] Chunking paper {paper_id} by section and page bounds...")
        chunks = []
        global_chunk_idx = 0
        
        for p in pages_data:
            page_num = p["page_num"]
            page_text = p["text"]
            active_section = p["active_section"]
            
            if not page_text.strip():
                continue
                
            # If the page contains section transitions, split the text of the page by headings
            # to associate the correct section with each text block.
            paragraphs = page_text.split("\n\n")
            section_blocks = []
            current_block_text = []
            current_sec = active_section
            
            # Map headings to sections
            section_headings = {
                "abstract": "Abstract",
                "introduction": "Introduction",
                "related work": "Related Work",
                "literature review": "Related Work",
                "methodology": "Methodology",
                "method": "Methodology",
                "proposed method": "Methodology",
                "architecture": "Methodology",
                "framework": "Methodology",
                "experiments": "Experiments",
                "experimental setup": "Experiments",
                "evaluation": "Experiments",
                "results": "Results",
                "findings": "Results",
                "discussion": "Discussion",
                "conclusion": "Conclusion",
                "conclusions": "Conclusion",
                "references": "References",
                "bibliography": "References"
            }
            
            for para in paragraphs:
                para_strip = para.strip()
                if not para_strip:
                    continue
                    
                # Check if this paragraph is a section heading
                is_heading = False
                para_lower = para_strip.lower()
                for h_key, s_val in section_headings.items():
                    # Heading regex e.g. "^(3\.)?\s*methodology$"
                    pattern = rf"^\s*(?:\d+[\s\.\)]+)?{h_key}\s*$"
                    if re.match(pattern, para_lower):
                        # Transition to new section
                        if current_block_text:
                            section_blocks.append({
                                "section": current_sec,
                                "text": "\n\n".join(current_block_text)
                            })
                            current_block_text = []
                        current_sec = s_val
                        is_heading = True
                        break
                
                if not is_heading:
                    current_block_text.append(para)
                    
            if current_block_text:
                section_blocks.append({
                    "section": current_sec,
                    "text": "\n\n".join(current_block_text)
                })
                
            # Now sub-chunk each section block if it exceeds the chunk_size
            for block in section_blocks:
                sec_name = block["section"]
                block_text = block["text"]
                
                # Split by words to estimate word counts/characters
                if len(block_text) <= self.chunk_size:
                    chunk_id = f"p{paper_id}_c{global_chunk_idx}"
                    chunks.append({
                        "chunk_id": chunk_id,
                        "text": block_text,
                        "page": page_num,
                        "section": sec_name
                    })
                    global_chunk_idx += 1
                else:
                    # Overlapping window chunking
                    words = block_text.split()
                    word_chunk_size = self.chunk_size // 5  # approx 5 chars per word
                    word_overlap = self.chunk_overlap // 5
                    step = max(50, word_chunk_size - word_overlap)
                    
                    i = 0
                    while i < len(words):
                        chunk_words = words[i:i + word_chunk_size]
                        chunk_txt = " ".join(chunk_words)
                        if chunk_txt.strip():
                            chunk_id = f"p{paper_id}_c{global_chunk_idx}"
                            chunks.append({
                                "chunk_id": chunk_id,
                                "text": chunk_txt,
                                "page": page_num,
                                "section": sec_name
                            })
                            global_chunk_idx += 1
                        i += step
                        
        logger.info(f"[Chunker] Created {len(chunks)} chunks for Paper ID {paper_id}.")
        return chunks
