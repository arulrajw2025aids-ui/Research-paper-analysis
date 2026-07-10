import os
import json
import logging
import httpx
import time
import asyncio

logger = logging.getLogger("GroqChat")

class GroqAPIError(Exception):
    """Custom exception for Groq API failures."""
    pass

class GroqChat:
    def __init__(self):
        # Default fallback values from env variables
        self.default_api_key = os.environ.get("GROQ_API_KEY", "")
        self.default_model = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")

    def _call_raw_api(self, messages: list, api_key: str, model: str, json_mode: bool = False) -> str:
        """
        Direct REST call to Groq API using httpx with retry logic for network stability.
        """
        key = api_key or self.default_api_key
        model_name = model or self.default_model
        
        if not key:
            logger.error("[Groq] No API Key provided.")
            raise GroqAPIError("Groq API Key is missing. Please configure it in your Profile settings.")
            
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
            "User-Agent": "MAS-Summarizer/2.0"
        }
        
        data = {
            "model": model_name,
            "messages": messages,
            "temperature": 0.1  # Low temperature to prevent hallucinations
        }
        
        if json_mode:
            data["response_format"] = {"type": "json_object"}
            
        max_retries = 3
        for attempt in range(max_retries):
            try:
                with httpx.Client(timeout=45.0) as client:
                    response = client.post(url, headers=headers, json=data)
                    response.raise_for_status()
                    res_body = response.json()
                    return res_body["choices"][0]["message"]["content"]
            except httpx.HTTPStatusError as e:
                error_body = e.response.text
                logger.error(f"[Groq] API request failed with status {e.response.status_code}: {error_body}")
                if e.response.status_code in [429, 500, 502, 503, 504] and attempt < max_retries - 1:
                    wait_time = 2 ** attempt
                    logger.info(f"Retrying in {wait_time} seconds...")
                    time.sleep(wait_time)
                    continue
                if e.response.status_code == 401:
                    raise GroqAPIError("Invalid Groq API Key.") from e
                raise GroqAPIError(f"Groq API error ({e.response.status_code}): {error_body}") from e
            except httpx.RequestError as e:
                logger.error(f"[Groq] API request connection failed: {e}")
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt
                    time.sleep(wait_time)
                    continue
                raise GroqAPIError(f"Groq API connection failed: {e}") from e
            except Exception as e:
                logger.error(f"[Groq] API request failed: {e}")
                raise GroqAPIError(f"Groq API call failed: {str(e)}") from e

    def call_llm(self, system_prompt: str, user_prompt: str, api_key: str = None, model: str = None, json_mode: bool = False) -> str:
        """
        Executes a basic prompt-completion with Groq.
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        return self._call_raw_api(messages, api_key, model, json_mode)

    def chat_qa(self, context_chunks: list, question: str, paper_title: str, api_key: str = None, model: str = None) -> str:
        """
        Formats retrieved chunks into a prompt and calls Groq for strict citation Q&A.
        """
        # Formulate retrieved context with clear citations
        context_str_list = []
        for idx, chunk in enumerate(context_chunks):
            citation = f"Page {chunk['page']}, Section: {chunk['section']}"
            context_str_list.append(f"--- Context Chunk {idx+1} ({citation}) ---\n{chunk['text']}")
            
        context_block = "\n\n".join(context_str_list)
        if not context_block:
            context_block = "No direct context retrieved from the paper."

        system_prompt = (
            "You are an expert research assistant.\n"
            "Answer ONLY using the retrieved context from the uploaded research paper.\n"
            "Never use external knowledge. Never invent answers.\n"
            "If the answer does not exist in the provided context, reply exactly with:\n"
            "'I could not find this information in the uploaded research paper.'\n"
            "Always cite the page number and section if available."
        )

        user_prompt = (
            f"Research Paper Title: {paper_title}\n\n"
            f"Retrieved Context from Paper:\n"
            f"{context_block}\n\n"
            f"User Question: {question}\n\n"
            f"Answer:"
        )
        
        logger.info(f"[Groq] Executing RAG chat QA for paper '{paper_title}'...")
        return self.call_llm(system_prompt, user_prompt, api_key, model)
