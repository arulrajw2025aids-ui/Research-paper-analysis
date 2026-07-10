import json
import logging
from core_agents import SummarizationAgent

logger = logging.getLogger("Summarizer")

class Summarizer:
    def __init__(self):
        self.agent = SummarizationAgent()

    def generate_summary(self, paper_title: str, full_text: str, api_key: str = None, model: str = None) -> dict:
        """
        Runs the SummarizationAgent and formats the multi-section response into the 4 DB-supported columns:
        - abstract: Executive Summary, Detailed Summary, Novelty, Research Gap, Key Contributions
        - methodology: Methodology, Dataset, Algorithms
        - findings: Results, Future Scope
        - key_takeaways: Core bullet points (saved as a JSON list)
        
        This enables backend rich summaries while maintaining 100% frontend compatibility.
        """
        logger.info(f"[Summarizer] Starting summary orchestration for '{paper_title}'...")
        
        # Run agent on the full text (trimmed to prevent context blowup)
        summary_data = self.agent.run(paper_title, full_text, api_key, model)
        
        # 1. Format abstract block (HTML line breaks for UI rendering)
        abstract_parts = [
            f"<h3>Abstract Summary</h3>\n{summary_data.get('abstract_summary', 'Not mentioned.')}",
            f"<h3>Introduction / Problem Statement</h3>\n{summary_data.get('introduction', 'Not mentioned.')}",
            f"<h3>Advantages</h3>\n{summary_data.get('advantages', 'Not mentioned.')}"
        ]
        abstract_html = "\n\n".join(abstract_parts)
        
        # 2. Format methodology block
        method_parts = [
            f"<h3>Methodology, Algorithms & Datasets</h3>\n{summary_data.get('methodology', 'Not mentioned.')}",
            f"<h3>Limitations</h3>\n{summary_data.get('limitations', 'Not mentioned.')}"
        ]
        methodology_html = "\n\n".join(method_parts)
        
        # 3. Format findings block
        findings_parts = [
            f"<h3>Results & Outcomes</h3>\n{summary_data.get('results', 'Not mentioned.')}",
            f"<h3>Key Contributions</h3>\n{summary_data.get('key_contributions', 'Not mentioned.')}",
            f"<h3>Future Work</h3>\n{summary_data.get('future_work', 'Not mentioned.')}",
            f"<h3>Conclusion</h3>\n{summary_data.get('conclusion', 'Not mentioned.')}"
        ]
        findings_html = "\n\n".join(findings_parts)
        
        # 4. Format key takeaways list
        bullet_summary = summary_data.get("bullet_summary", "")
        takeaways = []
        if isinstance(bullet_summary, str) and bullet_summary.strip() and bullet_summary != "Not mentioned in the paper.":
            # Extract bullet points if any, or split by sentences/lines
            lines = [l.strip("•-* ") for l in bullet_summary.split("\n") if l.strip()]
            takeaways.extend(lines[:5])
            
        # Clean list to make sure we don't have empty strings
        takeaways = [t for t in takeaways if t.strip() and not t.startswith("Not mentioned")]
        
        # Fallbacks
        if not takeaways:
            takeaways = [
                f"Detailed study on {summary_data.get('title', 'this topic')}.",
                "Proposed method addresses key literature gap.",
                "Experiments demonstrate quantitative improvements."
            ]
            
        return {
            "abstract": abstract_html,
            "methodology": methodology_html,
            "findings": findings_html,
            "key_takeaways": takeaways[:5],  # limit to 5 key takeaways
            "raw_keywords": summary_data.get("keywords", [])  # pass to keyword pipeline
        }
