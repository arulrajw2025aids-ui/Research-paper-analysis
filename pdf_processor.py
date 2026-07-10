import re
import fitz  # PyMuPDF
import logging
from collections import Counter
from ocr_processor import OCRProcessor

logger = logging.getLogger("PDFProcessor")

class PDFProcessor:
    def __init__(self):
        self.ocr_processor = OCRProcessor()

    def clean_text_lines(self, doc) -> set:
        """
        Scans all pages in the document to detect lines that appear repeatedly 
        near the top or bottom of pages (standard headers/footers).
        Returns a set of line texts to ignore during page extraction.
        """
        line_positions = []  # List of (line_text, is_top_or_bottom)
        num_pages = len(doc)
        
        for page_idx in range(num_pages):
            page = doc.load_page(page_idx)
            text = page.get_text("text")
            lines = [l.strip() for l in text.split("\n") if l.strip()]
            
            # Record first 3 lines (possible headers) and last 3 lines (possible footers)
            for i, line in enumerate(lines[:3]):
                line_positions.append((line, "top"))
            for i, line in enumerate(lines[-3:]):
                line_positions.append((line, "bottom"))
                
        # Count frequency of top and bottom lines
        top_counter = Counter([item[0] for item in line_positions if item[1] == "top"])
        bottom_counter = Counter([item[0] for item in line_positions if item[1] == "bottom"])
        
        lines_to_remove = set()
        # If a top/bottom line appears on 3 or more pages, mark it for removal
        threshold = min(3, max(2, num_pages // 3))
        for line, count in top_counter.items():
            if count >= threshold and len(line) > 3:
                lines_to_remove.add(line)
        for line, count in bottom_counter.items():
            if count >= threshold and len(line) > 3:
                lines_to_remove.add(line)
                
        return lines_to_remove

    def detect_section_header(self, line: str) -> str:
        """
        Checks if a line of text matches standard academic section headings.
        Returns the section name if matched, else None.
        """
        line_clean = line.strip().lower()
        
        # Heading regexes
        section_patterns = {
            "Abstract": r"^\s*(?:executive\s+)?abstract\s*$",
            "Introduction": r"^\s*(?:\d+[\s\.\)]+)?introduction\s*$",
            "Related Work": r"^\s*(?:\d+[\s\.\)]+)?(?:related\s+work|literature\s+review)\s*$",
            "Methodology": r"^\s*(?:\d+[\s\.\)]+)?(?:methodology|methods|proposed\s+method|system\s+model|architecture|our\s+approach|framework)\s*$",
            "Experiments": r"^\s*(?:\d+[\s\.\)]+)?(?:experiments|experimental\s+setup|evaluation|experimental\s+evaluation)\s*$",
            "Results": r"^\s*(?:\d+[\s\.\)]+)?(?:results|experimental\s+results|findings|discussion\s+and\s+results)\s*$",
            "Discussion": r"^\s*(?:\d+[\s\.\)]+)?discussion\s*$",
            "Conclusion": r"^\s*(?:\d+[\s\.\)]+)?(?:conclusion|conclusions|concluding\s+remarks|summary\s+and\s+conclusion)\s*$",
            "References": r"^\s*(?:\d+[\s\.\)]+)?(?:references|bibliography|literature\s+cited)\s*$"
        }
        
        for section, pattern in section_patterns.items():
            if re.match(pattern, line_clean):
                return section
        return None

    def extract_pages(self, filepath: str) -> dict:
        """
        Extracts clean text page-by-page from a PDF, performing OCR on scanned pages,
        and identifying academic sections.
        
        Returns:
            dict: {
                "success": bool,
                "pages": [{"page_num": int, "text": str, "sections": list}],
                "sections_map": {section_name: first_page_found},
                "full_text": str,
                "num_pages": int,
                "error": str (optional)
            }
        """
        logger.info(f"[PDF Processor] Processing file: {filepath}")
        
        try:
            doc = fitz.open(filepath)
            num_pages = len(doc)
            
            # Detect repeated headers and footers to ignore
            header_footers = self.clean_text_lines(doc)
            
            pages_data = []
            sections_map = {}
            current_section = "Introduction"  # default starting section after title/abstract
            
            # Academic papers page number regex (e.g., "1", "Page 2 of 10")
            page_num_regex = re.compile(r'^\s*(?:page|Page)?\s*\d+\s*(?:of\s*\d+)?\s*$', re.IGNORECASE)
            
            for page_idx in range(num_pages):
                page_num = page_idx + 1
                page = doc.load_page(page_idx)
                
                # 1. Try to extract digital text
                page_text = page.get_text("text")
                
                # 2. Check if page is empty or scanned
                clean_raw = page_text.strip()
                if not clean_raw and len(page.get_images()) == 0:
                    # Truly empty page without images
                    logger.info(f"[PDF Processor] Page {page_num} is empty. Skipping.")
                    continue
                    
                # If very short text but has images, or mostly non-alphanumeric, perform OCR
                alpha_chars = sum(c.isalpha() for c in clean_raw)
                is_scanned = (len(clean_raw) < 100 and len(page.get_images()) > 0) or (len(clean_raw) > 0 and alpha_chars / len(clean_raw) < 0.3)
                
                if is_scanned:
                    logger.info(f"[PDF Processor] Page {page_num} appears to be scanned. Rerouting to OCR...")
                    pix = page.get_pixmap(dpi=150)  # Render page image
                    img_bytes = pix.tobytes("png")
                    extracted_text = self.ocr_processor.ocr_image(img_bytes)
                    # Clean common OCR artifacts
                    extracted_text = re.sub(r'[_\|\[\]\{\}]+', ' ', extracted_text)
                else:
                    extracted_text = page_text
                
                # 3. Clean page text
                lines = extracted_text.split("\n")
                cleaned_lines = []
                page_sections = []
                
                for line in lines:
                    stripped = line.strip()
                    if not stripped:
                        continue
                        
                    # Skip page numbers
                    if page_num_regex.match(stripped):
                        continue
                    if stripped.isdigit() and len(stripped) <= 3:
                        continue
                        
                    # Skip detected headers/footers
                    if stripped in header_footers:
                        continue
                        
                    # Skip common URL patterns (DOIs, etc.)
                    if re.match(r'^https?://(?:dx\.)?doi\.org/', stripped):
                        continue
                    if re.match(r'^arXiv:\d+\.\d+', stripped):
                        continue
                        
                    # Check for section headings
                    section_found = self.detect_section_header(stripped)
                    if section_found:
                        current_section = section_found
                        page_sections.append(section_found)
                        if section_found not in sections_map:
                            sections_map[section_found] = page_num
                            
                    cleaned_lines.append(stripped)
                
                # Reconstruct paragraph groupings for this page
                paragraphs = []
                current_para = []
                
                for line in cleaned_lines:
                    current_para.append(line)
                    # Sentence/Heading terminator heuristics
                    is_heading = self.detect_section_header(line) is not None
                    if line.endswith(('.', '?', '!')) or is_heading or len(line) < 40:
                        paragraphs.append(" ".join(current_para))
                        current_para = []
                        
                if current_para:
                    paragraphs.append(" ".join(current_para))
                    
                page_clean_text = "\n\n".join(paragraphs)
                
                pages_data.append({
                    "page_num": page_num,
                    "text": page_clean_text,
                    "sections": page_sections,
                    "active_section": current_section
                })
            
            # Combine all pages for full text representation
            full_text_list = []
            for p in pages_data:
                full_text_list.append(f"--- PAGE {p['page_num']} ---")
                full_text_list.append(p["text"])
            full_text = "\n\n".join(full_text_list)
            
            logger.info(f"[PDF Processor] Extracted {num_pages} pages successfully. Sections detected: {list(sections_map.keys())}")
            return {
                "success": True,
                "pages": pages_data,
                "sections_map": sections_map,
                "full_text": full_text,
                "num_pages": num_pages
            }
            
        except Exception as e:
            logger.error(f"[PDF Processor] Failed to process PDF: {e}")
            return {
                "success": False,
                "pages": [],
                "sections_map": {},
                "full_text": "",
                "num_pages": 0,
                "error": str(e)
            }
