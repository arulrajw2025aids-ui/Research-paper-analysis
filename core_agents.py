import os
import json
import logging
from groq_chat import GroqChat
from retriever import Retriever

logger = logging.getLogger("Agents")

class PaperUnderstandingAgent:
    """
    Agent 1: Paper Understanding Agent
    Responsibilities:
    - Detect paper metadata (Title, Authors, Year, Venue/Domain)
    - Identify sections and classify domain
    """
    def __init__(self):
        self.groq_client = GroqChat()

    def run(self, first_pages_text: str, filename: str, api_key: str = None, model: str = None) -> dict:
        logger.info("[Agent 1] Running Paper Understanding Agent...")
        
        system_prompt = (
            "You are an expert academic metadata extractor. Analyze the provided text of a research paper's first pages "
            "and extract: Title, Authors, Year, and Venue/Domain.\n"
            "Rules:\n"
            "1. Rely ONLY on the provided text. Never invent or assume values.\n"
            "2. If Authors are not explicitly found, write 'Unknown'.\n"
            "3. If Year of publication is not found, write 'Unknown'.\n"
            "4. If Venue/Domain is not found, classify the general domain based on content (e.g. 'Machine Learning', 'Computer Vision', 'NLP', 'Data Science', 'Others').\n"
            "5. The output MUST be a valid JSON object matching the requested schema."
        )

        user_prompt = (
            f"Filename: {filename}\n"
            f"First Pages Text:\n{first_pages_text[:10000]}\n\n"
            f"Format your response as a raw JSON object with these exact keys:\n"
            f'{{\n  "title": "Extracted Paper Title (or filename if not found)",\n'
            f'  "authors": "Author 1, Author 2 (comma-separated, or Unknown)",\n'
            f'  "year": "Publication Year (or Unknown)",\n'
            f'  "venue_or_domain": "Classified domain or publication venue"\n}}'
        )

        response = self.groq_client.call_llm(system_prompt, user_prompt, api_key, model, json_mode=True)
        
        try:
            # Clean markdown formatting if any
            cleaned = response.strip()
            if cleaned.startswith("```json"):
                cleaned = cleaned[7:]
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]
            cleaned = cleaned.strip()
            
            metadata = json.loads(cleaned)
            logger.info(f"[Agent 1] Successfully extracted metadata: {metadata}")
            return metadata
        except Exception as e:
            logger.error(f"[Agent 1] Failed to parse metadata JSON: {e}. Falling back to default.")
            return {
                "title": filename.replace(".pdf", "").replace("_", " ").title(),
                "authors": "Unknown",
                "year": "Unknown",
                "venue_or_domain": "Others"
            }


class SummarizationAgent:
    """
    Agent 2: Summarization Agent
    Responsibilities:
    - Produce structured summaries: Executive Summary, Detailed Summary, Key Contributions,
      Novelty, Research Gap, Methodology, Dataset, Algorithms, Results, Future Scope, Keywords.
    - Zero hallucination policy: If information is missing, report 'Not mentioned in the paper.'
    """
    def __init__(self):
        self.groq_client = GroqChat()

    def run(self, paper_title: str, text_for_summary: str, api_key: str = None, model: str = None) -> dict:
        logger.info(f"[Agent 2] Running Summarization Agent for '{paper_title}'...")
        
        system_prompt = (
            "You are an expert document summarization agent. Analyze the provided text "
            "and determine if it is an academic research paper or a general document.\n"
            "Rules:\n"
            "1. Output must be strictly derived from the provided text only. Never invent facts.\n"
            "2. If it is an academic research paper, extract scientific fields exactly as described.\n"
            "3. If a section's information is completely missing, write 'Not mentioned in the paper.'\n"
            "4. Return ONLY a valid JSON object matching the requested schema."
        )

        user_prompt = (
            f"Document Title: {paper_title}\n\n"
            f"Document Text Content:\n{text_for_summary[:25000]}\n\n"
            f"Extract and generate summaries. Your response MUST be a JSON object with these exact keys:\n"
            f'{{\n'
            f'  "title": "Extracted Title",\n'
            f'  "abstract_summary": "Abstract Summary (Executive Summary)",\n'
            f'  "introduction": "Introduction / Problem Statement",\n'
            f'  "methodology": "Overview of methodology, algorithms, and datasets used.",\n'
            f'  "results": "Key quantitative findings and core outcomes.",\n'
            f'  "advantages": "Advantages and novel contributions of the proposed approach.",\n'
            f'  "limitations": "Limitations or constraints of the research.",\n'
            f'  "future_work": "Future research scope and next steps.",\n'
            f'  "key_contributions": "Key contributions of this paper.",\n'
            f'  "conclusion": "Final conclusions drawn by the authors.",\n'
            f'  "bullet_summary": "A 3-5 point bulleted summary of the entire paper.",\n'
            f'  "keywords": [\n'
            f'    {{"word": "Keyword1", "category": "General"}}\n'
            f'  ]\n'
            f'}}'
        )

        try:
            response = self.groq_client.call_llm(system_prompt, user_prompt, api_key, model, json_mode=True)
            cleaned = response.strip()
            if cleaned.startswith("```json"):
                cleaned = cleaned[7:]
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]
            cleaned = cleaned.strip()
            
            summary_data = json.loads(cleaned)
            logger.info("[Agent 2] Successfully generated detailed summary data.")
            return summary_data
        except Exception as e:
            logger.error(f"[Agent 2] Failed to generate/parse summary JSON: {e}")
            raise e


class QuestionAnsweringAgent:
    """
    Agent 3: Question Answering Agent
    Responsibilities:
    - Retrieve top relevant chunks for a question.
    - Generate answers based ONLY on retrieved context.
    - Include page and section citations.
    """
    def __init__(self):
        self.retriever = Retriever()
        self.groq_client = GroqChat()

    def ask(self, paper_id: int, paper_title: str, question: str, api_key: str = None, model: str = None) -> str:
        logger.info(f"[Agent 3] Running QA Agent for question: '{question}'...")
        
        # 1. Retrieve top 4 relevant chunks from vector store
        chunks = self.retriever.retrieve(question, paper_id, top_k=4)
        
        # 2. Call Groq with strict RAG constraints
        answer = self.groq_client.chat_qa(
            context_chunks=chunks,
            question=question,
            paper_title=paper_title,
            api_key=api_key,
            model=model
        )
        
        return answer
