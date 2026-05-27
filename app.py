"""
app.py — FastAPI backend for Mindprint frontend
Run: uvicorn app:app --reload --port 8000
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import os

from dotenv import load_dotenv
load_dotenv()

app = FastAPI(title="Mindprint API")

# ── CORS (allow the HTML frontend served from file:// or a dev server) ────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Lazy-load heavy models once ───────────────────────────────────────────────
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
import json

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
retriever = db.as_retriever(search_kwargs={"k": 5})
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

# ── Classifier prompt ─────────────────────────────────────────────────────────
classify_prompt = PromptTemplate.from_template("""
You are a behavioral signal analysis system. Analyze the emotional and linguistic 
patterns in a social media post and return a structured JSON assessment.

Respond ONLY with valid JSON. No extra text outside the JSON block.

Format:
{{
  "label": "<one of: Normal, Anxiety, Depression, Stress, Burnout, Mixed>",
  "wellness_score": <integer 0-10, where 10 is very healthy, 0 is severe distress>,
  "confidence": "<Low | Medium | High>",
  "signals": {{
    "sleep_issues": <true|false>,
    "isolation_language": <true|false>,
    "negative_self_talk": <true|false>,
    "hopelessness": <true|false>,
    "stress_language": <true|false>
  }},
  "explanation": "<2-3 sentences about the label and score based on language patterns>",
  "disclaimer": "This is a linguistic pattern analysis only, not a medical assessment."
}}

Similar historical posts for reference:
{context}

Post to analyze:
\"\"\"{post}\"\"\"

JSON:""")

# ── Query prompt ───────────────────────────────────────────────────────────────
query_prompt = PromptTemplate.from_template("""
You are a behavioral pattern analysis assistant. You analyze emotional and
linguistic patterns in social media posts. You do NOT diagnose medical conditions.

Using the retrieved posts below, identify:
- Dominant emotional signals present
- Recurring themes or language patterns
- Behavioral indicators (sleep issues, isolation, stress language)
- Overall wellness trend

Always end with: "Note: This is a pattern analysis only, not a medical assessment."

Retrieved posts:
{context}

Question: {question}

Analysis:""")


def format_docs_classify(docs):
    return "\n\n".join(
        f"[Status: {d.metadata.get('status','?')} | "
        f"Sentiment: {d.metadata.get('sentiment','?')} | "
        f"Hour: {d.metadata.get('post_hour','?')}:00]\n{d.page_content[:200]}"
        for d in docs
    )

def format_docs_query(docs):
    return "\n\n".join(
        f"[Status: {d.metadata.get('status','?')} | "
        f"Sentiment: {d.metadata.get('sentiment','?')} | "
        f"Hour: {d.metadata.get('post_hour','?')}:00]\n{d.page_content}"
        for d in docs
    )


# ── Request / Response models ─────────────────────────────────────────────────
class ClassifyRequest(BaseModel):
    post: str

class QueryRequest(BaseModel):
    question: str


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/classify")
def classify(req: ClassifyRequest):
    post = req.post.strip()
    if not post:
        raise HTTPException(status_code=400, detail="Post text is required.")

    docs = retriever.invoke(post)
    context = format_docs_classify(docs)

    chain = classify_prompt | llm | StrOutputParser()
    raw = chain.invoke({"post": post, "context": context})

    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        # strip markdown fences if LLM wrapped the JSON
        clean = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        try:
            result = json.loads(clean)
        except Exception:
            result = {"raw_response": raw, "error": "JSON parse failed"}

    # attach retrieved docs
    result["similar_historical_posts"] = [
        {
            "status": d.metadata.get("status", "?"),
            "sentiment": d.metadata.get("sentiment", "?"),
            "excerpt": d.page_content[:80]
        }
        for d in docs
    ]

    return result


@app.post("/query")
def query(req: QueryRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question is required.")

    docs = retriever.invoke(question)
    context = format_docs_query(docs)

    chain = query_prompt | llm | StrOutputParser()
    analysis = chain.invoke({"question": question, "context": context})

    retrieved_posts = [
        {
            "status": d.metadata.get("status", "?"),
            "sentiment": d.metadata.get("sentiment", "?"),
            "hour": d.metadata.get("post_hour", "?"),
            "excerpt": d.page_content[:120]
        }
        for d in docs
    ]

    return {
        "question": question,
        "analysis": analysis,
        "retrieved_posts": retrieved_posts
    }


# ── Serve the frontend from the same directory ───────────────────────────────
# Place index.html next to app.py and visit http://localhost:8000
if os.path.exists("index.html"):
    from fastapi.responses import FileResponse

    @app.get("/")
    def serve_frontend():
        return FileResponse("index.html")