import logging

logger = logging.getLogger("OCRProcessor")

class OCRProcessor:
    _reader = None

    @classmethod
    def get_reader(cls):
        """
        Lazy-loads and caches the EasyOCR Reader instance.
        Detects CUDA GPU availability to speed up extraction.
        """
        if cls._reader is None:
            try:
                import easyocr
                try:
                    import torch
                    gpu_available = torch.cuda.is_available()
                except ImportError:
                    gpu_available = False
                logger.info(f"[OCR] Initializing EasyOCR Reader (GPU: {gpu_available})...")
                cls._reader = easyocr.Reader(['en'], gpu=gpu_available)
                logger.info("[OCR] EasyOCR Reader initialized successfully.")
            except Exception as e:
                logger.error(f"[OCR] Failed to initialize EasyOCR: {e}")
                cls._reader = None
        return cls._reader

    def ocr_image(self, image_bytes: bytes) -> str:
        """
        Performs OCR on image bytes and returns the extracted text.
        
        Args:
            image_bytes: The raw bytes of the image to perform OCR on.
            
        Returns:
            str: Extracted text from the image, or empty string on failure.
        """
        reader = self.get_reader()
        if not reader:
            logger.warning("[OCR] EasyOCR reader is not available. Skipping OCR.")
            return ""
            
        try:
            results = reader.readtext(image_bytes)
            # The result is a list of tuples: (bbox, text, confidence)
            # Filter out text with very low confidence (e.g. < 0.15)
            extracted_texts = []
            for bbox, text, confidence in results:
                if confidence >= 0.15 and text.strip():
                    extracted_texts.append(text.strip())
            
            full_text = " ".join(extracted_texts)
            logger.info(f"[OCR] Extracted {len(full_text)} characters from page image.")
            return full_text
        except Exception as e:
            logger.error(f"[OCR] OCR execution failed: {e}")
            return ""
