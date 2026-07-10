import os
from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime, ForeignKey, Float
from sqlalchemy.orm import sessionmaker, relationship, declarative_base

DATABASE_URL = "sqlite:///./mas_database.db"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    full_name = Column(String, nullable=False)
    email = Column(String, unique=True, index=True, nullable=False)
    password_hash = Column(String, nullable=True)  # CHANGED: nullable for Google OAuth users
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # AI settings configuration
    llm_provider = Column(String, default="groq")
    groq_api_key = Column(String, default="")
    groq_model = Column(String, default="llama-3.3-70b-versatile")

    # Relationships
    papers = relationship("Paper", back_populates="owner", cascade="all, delete-orphan")

class Paper(Base):
    __tablename__ = "papers"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    title = Column(String, index=True, nullable=False)
    authors = Column(String, default="Unknown")
    venue_or_domain = Column(String, default="Unknown")
    year = Column(String, default="")
    description = Column(Text, default="")
    filename = Column(String, nullable=False)
    filepath = Column(String, nullable=False)
    status = Column(String, default="Pending")  # Pending, Processing, Summarized, Failed
    error_message = Column(Text, default="")
    upload_date = Column(DateTime, default=datetime.utcnow)

    # Relationships
    owner = relationship("User", back_populates="papers")
    summary = relationship("Summary", back_populates="paper", uselist=False, cascade="all, delete-orphan")
    keywords = relationship("Keyword", back_populates="paper", cascade="all, delete-orphan")
    related_links = relationship("RelatedLink", back_populates="paper", cascade="all, delete-orphan")

class Summary(Base):
    __tablename__ = "summaries"

    id = Column(Integer, primary_key=True, index=True)
    paper_id = Column(Integer, ForeignKey("papers.id"), unique=True)
    key_takeaways = Column(Text, default="[]")  # JSON string of takeaways
    abstract = Column(Text, default="")
    methodology = Column(Text, default="")
    findings = Column(Text, default="")
    created_at = Column(DateTime, default=datetime.utcnow)

    paper = relationship("Paper", back_populates="summary")

class Keyword(Base):
    __tablename__ = "keywords"

    id = Column(Integer, primary_key=True, index=True)
    paper_id = Column(Integer, ForeignKey("papers.id"))
    word = Column(String, index=True, nullable=False)
    category = Column(String, default="General")  # ML, NLP, CV, Data Science, etc.
    created_at = Column(DateTime, default=datetime.utcnow)

    paper = relationship("Paper", back_populates="keywords")

class RelatedLink(Base):
    __tablename__ = "related_links"

    id = Column(Integer, primary_key=True, index=True)
    paper_id = Column(Integer, ForeignKey("papers.id"))
    title = Column(String, nullable=False)
    similarity_score = Column(Float, default=0.0)
    url = Column(String, default="#")
    created_at = Column(DateTime, default=datetime.utcnow)

    paper = relationship("Paper", back_populates="related_links")

def init_db():
    Base.metadata.create_all(bind=engine)
    
    # Auto-migration: check if users/papers table columns exist, add if missing
    import sqlite3
    db_path = "./mas_database.db"
    if os.path.exists(db_path):
        try:
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            
            # Check existing columns in users
            cursor.execute("PRAGMA table_info(users)")
            columns = [row[1] for row in cursor.fetchall()]
            
            new_cols = {
                "llm_provider": "TEXT DEFAULT 'groq'",
                "groq_api_key": "TEXT DEFAULT ''",
                "groq_model": "TEXT DEFAULT 'llama-3.3-70b-versatile'"
            }
            
            for col, definition in new_cols.items():
                if col not in columns:
                    cursor.execute(f"ALTER TABLE users ADD COLUMN {col} {definition}")
                    print(f"[Database] Added column {col} to users table via migration.")
                    
            # Check existing columns in papers
            cursor.execute("PRAGMA table_info(papers)")
            paper_columns = [row[1] for row in cursor.fetchall()]
            
            if "error_message" not in paper_columns:
                cursor.execute("ALTER TABLE papers ADD COLUMN error_message TEXT DEFAULT ''")
                print("[Database] Added column error_message to papers table via migration.")
                    
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"[Database] Auto-migration error: {e}")

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
