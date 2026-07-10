import os
import json
import shutil
import logging
from datetime import datetime, timedelta
from typing import List, Optional
from fastapi import FastAPI, Depends, HTTPException, status, File, UploadFile, Form, Request, BackgroundTasks
from fastapi.responses import HTMLResponse, FileResponse, RedirectResponse
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from pydantic import BaseModel, EmailStr

# Imports from existing project modules
from database import get_db, init_db, User, Paper, Summary, Keyword, RelatedLink, SessionLocal
from auth import get_current_user, create_access_token, verify_password, get_password_hash, exchange_google_code
from auth import GOOGLE_CLIENT_ID, GOOGLE_REDIRECT_URI

# Imports from new refactored modules
from pdf_processor import PDFProcessor
from chunker import Chunker
from embedding import EmbeddingGenerator
from vector_store import build_vector_store
from core_agents import PaperUnderstandingAgent, QuestionAnsweringAgent, SummarizationAgent
from report_generator import ReportGenerator

# Initialize Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Routes")

app = FastAPI(title="MAS Summarizer Backend", version="2.0.0")

# Setup CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "storage/uploads"
REPORTS_DIR = "storage/reports"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# Run DB initialization
init_db()

# --- Pydantic Schema Definitions ---
class UserRegister(BaseModel):
    fullName: str
    email: EmailStr
    password: str

class UserLogin(BaseModel):
    email: EmailStr
    password: str

class Token(BaseModel):
    access_token: str
    token_type: str

class UserOut(BaseModel):
    id: int
    full_name: str
    email: str
    created_at: datetime
    llm_provider: Optional[str] = "groq"
    groq_model: Optional[str] = "llama-3.3-70b-versatile"
    groq_api_key: Optional[str] = ""
    class Config:
        from_attributes = True

class UserSettingsUpdate(BaseModel):
    fullName: Optional[str] = None
    llmProvider: Optional[str] = None
    groqModel: Optional[str] = None
    groqApiKey: Optional[str] = None

def mask_key(key: str) -> str:
    if not key:
        return ""
    if len(key) <= 8:
        return "••••"
    return f"••••{key[-4:]}"

def make_user_response(user) -> dict:
    return {
        "id": user.id,
        "full_name": user.full_name,
        "email": user.email,
        "created_at": user.created_at,
        "llm_provider": getattr(user, "llm_provider", "groq") or "groq",
        "groq_model": getattr(user, "groq_model", "llama-3.3-70b-versatile") or "llama-3.3-70b-versatile",
        "groq_api_key": mask_key(getattr(user, "groq_api_key", ""))
    }

class KeywordOut(BaseModel):
    word: str
    category: str
    class Config:
        from_attributes = True

class RelatedLinkOut(BaseModel):
    title: str
    similarity_score: float
    url: str
    class Config:
        from_attributes = True

class SummaryOut(BaseModel):
    abstract: str
    methodology: str
    findings: str
    key_takeaways: List[str]

class PaperOut(BaseModel):
    id: int
    title: str
    authors: str
    venue_or_domain: str
    year: str
    description: str
    filename: str
    status: str
    error_message: Optional[str] = ""
    upload_date: datetime
    keywords: List[KeywordOut] = []
    related_links: List[RelatedLinkOut] = []
    summary: Optional[SummaryOut] = None

    class Config:
        from_attributes = True

def make_paper_response(p: Paper) -> PaperOut:
    sum_data = None
    if p.summary:
        try:
            if isinstance(p.summary.key_takeaways, str):
                takeaways = json.loads(p.summary.key_takeaways)
            elif isinstance(p.summary.key_takeaways, list):
                takeaways = p.summary.key_takeaways
            else:
                takeaways = []
                
            if not isinstance(takeaways, list):
                takeaways = [str(takeaways)] if takeaways else []
        except Exception:
            takeaways = []
            
        sum_data = SummaryOut(
            abstract=p.summary.abstract or "",
            methodology=p.summary.methodology or "",
            findings=p.summary.findings or "",
            key_takeaways=takeaways
        )
        
    return PaperOut(
        id=p.id,
        title=p.title,
        authors=p.authors or "Unknown",
        venue_or_domain=p.venue_or_domain or "Unknown",
        year=p.year or "",
        description=p.description or "",
        filename=p.filename,
        status=p.status,
        error_message=getattr(p, 'error_message', ''),
        upload_date=p.upload_date,
        keywords=[KeywordOut(word=k.word, category=k.category) for k in p.keywords] if p.keywords else [],
        related_links=[RelatedLinkOut(title=r.title, similarity_score=r.similarity_score, url=r.url) for r in p.related_links] if p.related_links else [],
        summary=sum_data
    )

class ChatQuestion(BaseModel):
    question: str


# --- Pipeline Orchestrator Function ---
class PipelineError(Exception):
    """Custom exception for pipeline processing failures."""
    pass

# --- Pipeline Orchestrator Function ---
def run_pipeline(db: Session, paper_id: int) -> bool:
    """
    Runs the redesigned multi-agent processing pipeline on an uploaded PDF paper.
    """
    logger.info(f"[Pipeline] Starting RAG processing for Paper ID: {paper_id}")
    
    # 1. Fetch paper and owner configuration
    paper = db.query(Paper).filter(Paper.id == paper_id).first()
    if not paper:
        raise PipelineError(f"Paper ID {paper_id} not found.")
        
    user = db.query(User).filter(User.id == paper.user_id).first()
    api_key = getattr(user, "groq_api_key", "") if user else ""
    model = getattr(user, "groq_model", "") if user else ""
    
    # Save the original status to restore on failure
    original_status = paper.status
    
    try:
        # Mark as processing in a clean transaction
        paper.status = "Processing"
        db.commit()
    except Exception as e:
        logger.error(f"[Pipeline] Failed to set status to Processing: {e}")
        raise PipelineError(f"Failed to start pipeline processing: {str(e)}")
        
    try:
        # 2. PDF Processing (OCR & Page extraction)
        pdf_processor = PDFProcessor()
        pdf_result = pdf_processor.extract_pages(paper.filepath)
        if not pdf_result["success"]:
            raise Exception(pdf_result.get("error", "Failed to parse PDF"))
            
        full_text = pdf_result["full_text"]
        pages_data = pdf_result["pages"]
        
        # 4. Chunking (Intelligent section-aware chunking)
        chunker = Chunker()
        chunks = chunker.chunk_paper(pages_data, paper_id)
        
        # 5. Embedding generation
        embedding_generator = EmbeddingGenerator()
        chunk_texts = [c["text"] for c in chunks]
        embeddings = embedding_generator.generate_embeddings(chunk_texts)
        
        # 6. Build Vector Store (FAISS & fallback JSON)
        build_vector_store(chunks, embeddings, paper_id)
            
        # 3. Agent 1: Paper Understanding (Metadata Extraction)
        # Extract title and authors using the text of the first 2 pages
        first_pages_text = "\n\n".join([p["text"] for p in pages_data[:2]])
        understanding_agent = PaperUnderstandingAgent()
        metadata = understanding_agent.run(first_pages_text, paper.filename, api_key=api_key, model=model)
        
        # Update Paper metadata dynamically (do not commit yet)
        if metadata.get("title") and metadata["title"] != "Unknown":
            paper.title = metadata["title"]
        if metadata.get("authors") and metadata["authors"] != "Unknown":
            paper.authors = metadata["authors"]
        if metadata.get("year") and metadata["year"] != "Unknown":
            paper.year = metadata["year"]
        if metadata.get("venue_or_domain") and metadata["venue_or_domain"] != "Unknown":
            paper.venue_or_domain = metadata["venue_or_domain"]

        # 7. Agent 2: Summarization & Key Takeaways
        # Extract keywords and format summary into UI-compatible categories
        from summarizer import Summarizer
        summarizer_service = Summarizer()
        summary_results = summarizer_service.generate_summary(paper.title, full_text, api_key=api_key, model=model)
        
        # Save/UPSERT summary to database
        existing_summary = db.query(Summary).filter(Summary.paper_id == paper_id).first()
        if existing_summary:
            existing_summary.abstract = summary_results["abstract"]
            existing_summary.methodology = summary_results["methodology"]
            existing_summary.findings = summary_results["findings"]
            existing_summary.key_takeaways = json.dumps(summary_results["key_takeaways"])
            existing_summary.created_at = datetime.utcnow()
        else:
            db_summary = Summary(
                paper_id=paper_id,
                abstract=summary_results["abstract"],
                methodology=summary_results["methodology"],
                findings=summary_results["findings"],
                key_takeaways=json.dumps(summary_results["key_takeaways"]),
                created_at=datetime.utcnow()
            )
            db.add(db_summary)
            
        # 8. Save Keywords
        db.query(Keyword).filter(Keyword.paper_id == paper_id).delete()
        for kw in summary_results["raw_keywords"]:
            db_kw = Keyword(
                paper_id=paper_id,
                word=kw["word"],
                category=kw["category"]
            )
            db.add(db_kw)
            
        # 9. Save Related Links (arXiv queries based on keywords)
        db.query(RelatedLink).filter(RelatedLink.paper_id == paper_id).delete()
        
        # Inline Related Links generation
        import urllib.parse
        query_words = [k["word"] for k in summary_results["raw_keywords"]]
        if not query_words:
            query_words = ["Machine Learning", "Data Science"]
            
        related_data = [
            {
                "title": f"Recent Advances in {query_words[0]}: A Comprehensive Survey",
                "similarity_score": 0.91,
                "url": f"https://arxiv.org/search/?query={urllib.parse.quote(query_words[0] + ' survey')}&searchtype=all&source=header"
            },
            {
                "title": f"Empirical Evaluation of {query_words[1] if len(query_words) > 1 else query_words[0]} Architectures in Production Systems",
                "similarity_score": 0.83,
                "url": f"https://arxiv.org/search/?query={urllib.parse.quote(query_words[1] if len(query_words) > 1 else query_words[0] + ' optimization')}&searchtype=all&source=header"
            },
            {
                "title": f"Foundations of {query_words[-1]}: Theoretical Constraints and Future Horizons",
                "similarity_score": 0.76,
                "url": f"https://arxiv.org/search/?query={urllib.parse.quote(query_words[-1])}&searchtype=all&source=header"
            }
        ]
        
        for rl in related_data:
            db_rl = RelatedLink(
                paper_id=paper_id,
                title=rl["title"],
                similarity_score=rl["similarity_score"],
                url=rl["url"]
            )
            db.add(db_rl)
            
        # Complete
        paper.status = "Summarized"
        db.commit()
        logger.info(f"[Pipeline] Successfully summarized Paper ID: {paper_id}")
        return True
        
    except Exception as e:
        db.rollback()
        logger.error(f"[Pipeline] Processing failed for Paper ID {paper_id}: {e}")
        try:
            # Re-fetch paper in a clean session state and restore status
            db.expire(paper)
            paper = db.query(Paper).filter(Paper.id == paper_id).first()
            paper.status = original_status if original_status == "Summarized" else "Failed"
            db.commit()
        except Exception as rollback_err:
            logger.error(f"[Pipeline] Failed to restore paper status during rollback: {rollback_err}")
        
        # Save error message to DB
        try:
            paper = db.query(Paper).filter(Paper.id == paper_id).first()
            if paper:
                paper.error_message = str(e)
                db.commit()
        except Exception:
            pass
            
        raise PipelineError(f"Pipeline failed for Paper ID {paper_id}: {str(e)}")


# --- HTML Page Serving Routes ---
def serve_html_file(filename: str) -> HTMLResponse:
    filepath = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="Page template not found")
    with open(filepath, "r", encoding="utf-8") as f:
        html_content = f.read()
    return HTMLResponse(content=html_content)

@app.get("/robot_assistant.png")
def serve_robot_assistant():
    return FileResponse("robot_assistant.png")

@app.get("/assistant.js")
def serve_assistant_js():
    return FileResponse("assistant.js")

@app.get("/", response_class=HTMLResponse)
def page_home():
    return serve_html_file("mas-summarizer.html")

@app.get("/login", response_class=HTMLResponse)
def page_login():
    return serve_html_file("mas-login-register.html")

@app.get("/dashboard", response_class=HTMLResponse)
def page_dashboard():
    return serve_html_file("mas-dashboard.html")

@app.get("/upload", response_class=HTMLResponse)
def page_upload():
    return serve_html_file("mas-upload-paper-v2.html")

@app.get("/summarization", response_class=HTMLResponse)
def page_summarization():
    return serve_html_file("mas-summarization.html")

@app.get("/keywords", response_class=HTMLResponse)
def page_keywords():
    return serve_html_file("mas-keywords.html")

@app.get("/analysis", response_class=HTMLResponse)
def page_analysis():
    return serve_html_file("mas-analysis.html")

@app.get("/related", response_class=HTMLResponse)
def page_related():
    return serve_html_file("mas-related.html")

@app.get("/history", response_class=HTMLResponse)
def page_history():
    return serve_html_file("mas-history.html")

@app.get("/profile", response_class=HTMLResponse)
def page_profile():
    return serve_html_file("mas-profile.html")


# --- API Auth Endpoints ---
@app.post("/api/auth/register", response_model=UserOut)
def register(user_data: UserRegister, db: Session = Depends(get_db)):
    existing_user = db.query(User).filter(User.email == user_data.email).first()
    if existing_user:
        raise HTTPException(status_code=400, detail="Email is already registered.")
    
    hashed_pwd = get_password_hash(user_data.password)
    db_user = User(
        full_name=user_data.fullName,
        email=user_data.email,
        password_hash=hashed_pwd
    )
    db.add(db_user)
    db.commit()
    db.refresh(db_user)
    return make_user_response(db_user)

@app.post("/api/auth/login", response_model=Token)
def login(credentials: UserLogin, db: Session = Depends(get_db)):
    db_user = db.query(User).filter(User.email == credentials.email).first()
    if not db_user or not db_user.password_hash or not verify_password(credentials.password, db_user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    
    token = create_access_token(data={"sub": db_user.email})
    return {"access_token": token, "token_type": "bearer"}

@app.get("/api/auth/google/init")
def google_oauth_init():
    from urllib.parse import urlencode
    params = urlencode({
        "client_id": GOOGLE_CLIENT_ID,
        "redirect_uri": GOOGLE_REDIRECT_URI,
        "response_type": "code",
        "scope": "openid email profile",
        "access_type": "offline",
    })
    return RedirectResponse("https://accounts.google.com/o/oauth2/v2/auth?" + params)

@app.get("/api/auth/google/callback", response_class=HTMLResponse)
def google_oauth_callback(code: str, db: Session = Depends(get_db)):
    user_info = exchange_google_code(code)
    db_user = db.query(User).filter(User.email == user_info["email"]).first()
    if not db_user:
        db_user = User(full_name=user_info["full_name"], email=user_info["email"], password_hash=None)
        db.add(db_user)
        db.commit()
        db.refresh(db_user)
    token = create_access_token(data={"sub": db_user.email})
    return HTMLResponse(content=f"""
        <script>
            localStorage.setItem('token', '{token}');
            window.location.href = '/dashboard';
        </script>
    """)

@app.get("/api/auth/me", response_model=UserOut)
def get_me(user: User = Depends(get_current_user)):
    return make_user_response(user)

@app.put("/api/auth/settings", response_model=UserOut)
def update_settings(
    settings: UserSettingsUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    if settings.fullName is not None:
        current_user.full_name = settings.fullName
    if settings.llmProvider is not None:
        if settings.llmProvider == "groq":
            current_user.llm_provider = settings.llmProvider
    if settings.groqModel is not None:
        current_user.groq_model = settings.groqModel
    if settings.groqApiKey is not None:
        val = settings.groqApiKey.strip()
        if val and not val.startswith("••••"):
            current_user.groq_api_key = val
        elif val == "":
            current_user.groq_api_key = ""
            
    db.commit()
    db.refresh(current_user)
    return make_user_response(current_user)


def run_pipeline_background(paper_id: int):
    """
    Run pipeline in the background using a fresh database session.
    """
    logger.info(f"[Background Task] Initiating RAG processing for Paper ID: {paper_id}")
    db = SessionLocal()
    try:
        run_pipeline(db, paper_id)
    except Exception as e:
        logger.error(f"[Background Task] Pipeline failed for Paper ID {paper_id}: {e}")
    finally:
        db.close()

# --- API Papers Endpoints ---
@app.post("/api/papers/upload", response_model=PaperOut, status_code=status.HTTP_202_ACCEPTED)
def upload_paper(
    title: str = Form(...),
    authors: Optional[str] = Form("Unknown"),
    year: Optional[str] = Form(""),
    domain: Optional[str] = Form("Unknown"),
    description: Optional[str] = Form(""),
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks = BackgroundTasks(),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user)
):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
        
    safe_filename = f"{datetime.now().timestamp()}_{file.filename}"
    filepath = os.path.join(UPLOAD_DIR, safe_filename)
    
    try:
        with open(filepath, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"File save error: {str(e)}")
        
    # ENFORCE: Uploading a new paper replaces the previous paper.
    existing_papers = db.query(Paper).filter(Paper.user_id == user.id).all()
    for p in existing_papers:
        if os.path.exists(p.filepath):
            try:
                os.remove(p.filepath)
            except Exception:
                pass
        # Clean vector store indices
        json_path = os.path.join(UPLOAD_DIR, f"paper_{p.id}_vector_store.json")
        faiss_path = os.path.join(UPLOAD_DIR, f"paper_{p.id}_faiss.index")
        for fpath in [json_path, faiss_path]:
            if os.path.exists(fpath):
                try:
                    os.remove(fpath)
                except Exception:
                    pass
        db.delete(p)
    db.commit()
        
    paper = Paper(
        user_id=user.id,
        title=title,
        authors=authors,
        venue_or_domain=domain,
        year=year,
        description=description,
        filename=file.filename,
        filepath=filepath,
        status="Processing"
    )
    db.add(paper)
    db.commit()
    db.refresh(paper)
    
    # Run the RAG pipeline in a background task
    background_tasks.add_task(run_pipeline_background, paper.id)
    
    return make_paper_response(paper)

@app.get("/api/papers", response_model=List[PaperOut])
def get_papers(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    papers = db.query(Paper).filter(Paper.user_id == user.id).order_by(Paper.upload_date.desc()).all()
    return [make_paper_response(p) for p in papers]

@app.get("/api/papers/{paper_id}", response_model=PaperOut)
def get_paper_details(paper_id: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    p = db.query(Paper).filter(Paper.id == paper_id, Paper.user_id == user.id).first()
    if not p:
        raise HTTPException(status_code=404, detail="Paper not found")
    return make_paper_response(p)


@app.post("/api/papers/{paper_id}/ask")
def ask_paper_question(
    paper_id: int,
    payload: ChatQuestion,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user)
):
    p = db.query(Paper).filter(Paper.id == paper_id, Paper.user_id == user.id).first()
    if not p:
        raise HTTPException(status_code=404, detail="Paper not found")
    if p.status != "Summarized" or not p.summary:
        raise HTTPException(status_code=400, detail="Paper must be fully summarized before starting a chat.")
        
    qa_agent = QuestionAnsweringAgent()
    
    # Extract Groq configurations from user settings — discard masked keys
    groq_key = getattr(user, "groq_api_key", "") or ""
    groq_model_name = getattr(user, "groq_model", "") or ""
    if "\u2022" in groq_key or groq_key.startswith("***") or groq_key.startswith("..."):
        groq_key = ""
    
    try:
        answer = qa_agent.ask(
            paper_id=p.id,
            paper_title=p.title,
            question=payload.question,
            api_key=groq_key,
            model=groq_model_name
        )
        return {"answer": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/chat/ask")
def ask_general_question(
    payload: ChatQuestion,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user)
):
    from groq_chat import GroqChat
    groq_chat = GroqChat()
    
    # 1. Fetch user's summarized papers
    papers = db.query(Paper).filter(Paper.user_id == user.id, Paper.status == "Summarized").all()
    
    # 2. Extract Groq config — discard masked keys (e.g. "••••xxxx") so env fallback is used
    groq_key = getattr(user, "groq_api_key", "") or ""
    groq_model_name = getattr(user, "groq_model", "") or ""
    # If the stored key looks like a masked display value, ignore it so the env-var key is used
    if "\u2022" in groq_key or groq_key.startswith("***") or groq_key.startswith("..."):
        groq_key = ""
    logger.info(f"[Chat] User={user.email}, has_db_key={bool(groq_key)}, model='{groq_model_name}'")
    
    # 3. Use router LLM if papers exist
    target_paper_id = None
    if papers:
        papers_list = []
        for p in papers:
            papers_list.append({
                "id": p.id,
                "title": p.title,
                "authors": p.authors or "Unknown",
                "summary": p.summary.abstract[:1000] if (p.summary and p.summary.abstract) else (p.description or "No abstract")
            })
            
        router_prompt = (
            "You are an intelligent query router. The current user is named " + str(user.full_name) + ".\n"
            "Analyze the user's question and decide if it specifically asks about details/contents/concepts of ONE specific paper from the user's library.\n"
            "Available papers in the user's library:\n"
            f"{json.dumps(papers_list, indent=2)}\n\n"
            f"User Question: {payload.question}\n\n"
            "If the question is specifically about details/contents of one of these papers, respond exactly in this format:\n"
            "ROUTE: <paper_id>\n"
            "If the question is general, asks to summarize/compare multiple papers, or can be answered using just the general list summaries above, respond exactly in this format:\n"
            "ROUTE: GENERAL"
        )
        
        try:
            route_res = groq_chat.call_llm(
                system_prompt="You are a routing agent. Output ONLY 'ROUTE: <paper_id>' or 'ROUTE: GENERAL'.",
                user_prompt=router_prompt,
                api_key=groq_key,
                model=groq_model_name
            ).strip()
            
            logger.info(f"Query Router decision: '{route_res}' for question '{payload.question}'")
            
            if "ROUTE:" in route_res:
                route_val = route_res.split("ROUTE:")[1].strip()
                if route_val.isdigit():
                    target_paper_id = int(route_val)
        except Exception as e:
            logger.error(f"Router routing failed: {e}")

    # 4. If routed to a specific paper, run full localized RAG
    if target_paper_id:
        p = db.query(Paper).filter(Paper.id == target_paper_id, Paper.user_id == user.id).first()
        if p:
            logger.info(f"Query routed to paper: {p.title} (ID {p.id})")
            from retriever import Retriever
            retriever = Retriever()
            try:
                chunks = retriever.retrieve(payload.question, p.id, top_k=4)
                answer = groq_chat.chat_qa(
                    context_chunks=chunks,
                    question=payload.question,
                    paper_title=p.title,
                    api_key=groq_key,
                    model=groq_model_name
                )
                return {"answer": answer}
            except Exception as e:
                logger.error(f"Failed localized RAG: {e}")

    # 5. Fallback: answer using metadata and summaries of all papers
    papers_context = ""
    if papers:
        papers_context = "Here are the research papers in the user's library:\n\n"
        for idx, p in enumerate(papers, 1):
            import re
            clean_abstract = re.sub('<[^<]+?>', '', p.summary.abstract or '') if p.summary else ''
            clean_methodology = re.sub('<[^<]+?>', '', p.summary.methodology or '') if p.summary else ''
            clean_findings = re.sub('<[^<]+?>', '', p.summary.findings or '') if p.summary else ''
            
            papers_context += f"Paper #{idx}:\n"
            papers_context += f"Title: {p.title}\n"
            papers_context += f"Authors: {p.authors or 'Unknown'}\n"
            papers_context += f"Abstract/Overview: {clean_abstract or p.description}\n"
            papers_context += f"Methodology: {clean_methodology}\n"
            papers_context += f"Findings: {clean_findings}\n"
            papers_context += "-" * 30 + "\n\n"
    else:
        papers_context = "The user's library is currently empty.\n"
        
    general_prompt = (
        f"You are a helpful Multi-Agent AI Research Assistant. The current user is named {user.full_name}.\n"
        "You have access to the user's library of uploaded research papers and their summaries.\n"
        "Use the following context to answer the user's question. If the user asks about themselves (e.g. 'give summary about arul'), "
        "recognize that their name is Arul and reference any relevant documents in their library (such as their scholarship form or assignments).\n\n"
        f"{papers_context}\n"
        f"User Question: {payload.question}\n"
        "Answer:"
    )

    try:
        answer = groq_chat.call_llm(
            system_prompt="You are a helpful academic research assistant.",
            user_prompt=general_prompt,
            api_key=groq_key,
            model=groq_model_name
        )
        return {"answer": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/api/papers/{paper_id}")
def delete_paper(paper_id: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    p = db.query(Paper).filter(Paper.id == paper_id, Paper.user_id == user.id).first()
    if not p:
        raise HTTPException(status_code=404, detail="Paper not found")
        
    if os.path.exists(p.filepath):
        try:
            os.remove(p.filepath)
        except Exception as e:
            logger.error(f"Error removing physical paper file: {e}")
            
    # Also clean vector store indices
    json_path = os.path.join(UPLOAD_DIR, f"paper_{p.id}_vector_store.json")
    faiss_path = os.path.join(UPLOAD_DIR, f"paper_{p.id}_faiss.index")
    for filepath in [json_path, faiss_path]:
        if os.path.exists(filepath):
            try:
                os.remove(filepath)
            except Exception as e:
                logger.error(f"Error removing vector store index: {e}")
            
    db.delete(p)
    db.commit()
    return {"detail": "Paper successfully deleted"}

@app.get("/api/papers/{paper_id}/download")
def download_paper_file(
    paper_id: int, 
    request: Request,
    token: Optional[str] = None,
    db: Session = Depends(get_db)
):
    auth_header = request.headers.get("Authorization")
    actual_token = None
    if auth_header and auth_header.startswith("Bearer "):
        actual_token = auth_header.split(" ")[1]
    elif token:
        actual_token = token
        
    if not actual_token:
        raise HTTPException(status_code=401, detail="Authentication token required.")
        
    try:
        from jose import jwt
        from auth import SECRET_KEY, ALGORITHM
        payload = jwt.decode(actual_token, SECRET_KEY, algorithms=[ALGORITHM])
        email: str = payload.get("sub")
        if email is None:
            raise HTTPException(status_code=401, detail="Could not validate credentials.")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=401, detail="Could not validate credentials.")
        
    user = db.query(User).filter(User.email == email).first()
    if not user:
        raise HTTPException(status_code=401, detail="Could not validate credentials.")
        
    p = db.query(Paper).filter(Paper.id == paper_id, Paper.user_id == user.id).first()
    if not p:
        raise HTTPException(status_code=404, detail="Paper not found")
    if not os.path.exists(p.filepath):
        raise HTTPException(status_code=404, detail="Physical file not found on disk")
    return FileResponse(p.filepath, media_type="application/pdf", filename=p.filename)

@app.get("/api/papers/{paper_id}/download-pdf")
def download_pdf_report(
    paper_id: int, 
    request: Request,
    token: Optional[str] = None,
    db: Session = Depends(get_db)
):
    auth_header = request.headers.get("Authorization")
    actual_token = None
    if auth_header and auth_header.startswith("Bearer "):
        actual_token = auth_header.split(" ")[1]
    elif token:
        actual_token = token
        
    if not actual_token:
        raise HTTPException(status_code=401, detail="Authentication token required.")
        
    try:
        from jose import jwt
        from auth import SECRET_KEY, ALGORITHM
        payload = jwt.decode(actual_token, SECRET_KEY, algorithms=[ALGORITHM])
        email: str = payload.get("sub")
        if email is None:
            raise HTTPException(status_code=401, detail="Could not validate credentials.")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=401, detail="Could not validate credentials.")
        
    user = db.query(User).filter(User.email == email).first()
    if not user:
        raise HTTPException(status_code=401, detail="Could not validate credentials.")
        
    p = db.query(Paper).filter(Paper.id == paper_id, Paper.user_id == user.id).first()
    if not p:
        raise HTTPException(status_code=404, detail="Paper not found")
    
    if p.status != "Summarized" or not p.summary:
        raise HTTPException(status_code=400, detail="Paper summary is not generated yet.")
    
    report_gen = ReportGenerator()
    pdf_filename = f"summary_report_{p.id}.pdf"
    pdf_path = os.path.join(REPORTS_DIR, pdf_filename)
    
    success = report_gen.generate_report(p, p.summary, p.keywords, pdf_path)
    if not success or not os.path.exists(pdf_path):
        raise HTTPException(status_code=500, detail="Failed to generate PDF summary report.")
        
    download_name = f"Summary_Report_{p.title.replace(' ', '_')}.pdf"
    return FileResponse(pdf_path, media_type="application/pdf", filename=download_name)

@app.get("/api/papers/{paper_id}/download-md")
def download_md_report(
    paper_id: int, 
    request: Request,
    token: Optional[str] = None,
    db: Session = Depends(get_db)
):
    auth_header = request.headers.get("Authorization")
    actual_token = None
    if auth_header and auth_header.startswith("Bearer "):
        actual_token = auth_header.split(" ")[1]
    elif token:
        actual_token = token
        
    if not actual_token:
        raise HTTPException(status_code=401, detail="Authentication token required.")
        
    try:
        from jose import jwt
        from auth import SECRET_KEY, ALGORITHM
        payload = jwt.decode(actual_token, SECRET_KEY, algorithms=[ALGORITHM])
        email: str = payload.get("sub")
        if email is None:
            raise HTTPException(status_code=401, detail="Could not validate credentials.")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=401, detail="Could not validate credentials.")
        
    user = db.query(User).filter(User.email == email).first()
    if not user:
        raise HTTPException(status_code=401, detail="Could not validate credentials.")
        
    p = db.query(Paper).filter(Paper.id == paper_id, Paper.user_id == user.id).first()
    if not p:
        raise HTTPException(status_code=404, detail="Paper not found")
    
    if p.status != "Summarized" or not p.summary:
        raise HTTPException(status_code=400, detail="Paper summary is not generated yet.")
    
    report_gen = ReportGenerator()
    md_filename = f"summary_report_{p.id}.md"
    md_path = os.path.join(REPORTS_DIR, md_filename)
    
    success = report_gen.generate_markdown_summary(p, p.summary, p.keywords, md_path)
    if not success or not os.path.exists(md_path):
        raise HTTPException(status_code=500, detail="Failed to generate Markdown summary report.")
        
    download_name = f"Summary_Report_{p.title.replace(' ', '_')}.md"
    return FileResponse(md_path, media_type="text/markdown", filename=download_name)


# --- Statistics Endpoints ---
@app.get("/api/stats")
def get_stats(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    total_papers = db.query(Paper).filter(Paper.user_id == user.id).count()
    total_summaries = db.query(Summary).join(Paper).filter(Paper.user_id == user.id).count()
    total_keywords = db.query(Keyword).join(Paper).filter(Paper.user_id == user.id).count()
    total_related = db.query(RelatedLink).join(Paper).filter(Paper.user_id == user.id).count()
    
    categories = {"Machine Learning": 0, "NLP": 0, "Computer Vision": 0, "Data Science": 0, "Others": 0}
    keywords_query = db.query(Keyword.category).join(Paper).filter(Paper.user_id == user.id).all()
    for row in keywords_query:
        cat = row[0]
        if cat in categories:
            categories[cat] += 1
        else:
            categories["Others"] += 1
            
    activity_labels = []
    activity_counts = []
    
    for i in range(6, -1, -1):
        day = datetime.now() - timedelta(days=i)
        day_str = day.strftime("%d %b")
        activity_labels.append(day_str)
        
        start_day = datetime(day.year, day.month, day.day)
        end_day = datetime(day.year, day.month, day.day, 23, 59, 59)
        
        count = db.query(Paper).filter(
            Paper.user_id == user.id,
            Paper.upload_date >= start_day,
            Paper.upload_date <= end_day
        ).count()
        
        activity_counts.append(count)
        
    return {
        "total_papers": total_papers,
        "total_summaries": total_summaries,
        "total_keywords": total_keywords,
        "total_related": total_related,
        "categories": categories,
        "activity": {
            "labels": activity_labels,
            "data": activity_counts
        }
    }


