import sys
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

# ── 1. Load vector DB ────────────────────────────────────────────────────────
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
retriever = db.as_retriever(search_kwargs={"k": 5})

# ── 2. Load Groq LLM ─────────────────────────────────────────────────────────
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

# ── 3. Prompt ────────────────────────────────────────────────────────────────
prompt = PromptTemplate.from_template("""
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

# ── 4. Format retrieved docs into a single string ────────────────────────────
def format_docs(docs):
    return "\n\n".join(
        f"[Status: {d.metadata['status']} | Sentiment: {d.metadata['sentiment']} | Hour: {d.metadata['post_hour']}:00]\n{d.page_content}"
        for d in docs
    )

# ── 5. Build chain ───────────────────────────────────────────────────────────
chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# ── 6. Run ───────────────────────────────────────────────────────────────────
question = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else \
    "What emotional patterns appear in posts about anxiety and sleeplessness?"

print(f"\nQuestion: {question}")
print("-" * 60)

result = chain.invoke(question)
print(result)

# ── 7. Also show retrieved posts ─────────────────────────────────────────────
print("\n── Retrieved posts ──────────────────────────────────────")
docs = retriever.invoke(question)
for i, doc in enumerate(docs):
    print(f"\n[{i+1}] Status: {doc.metadata['status']} | "
          f"Sentiment: {doc.metadata['sentiment']} | "
          f"Hour: {doc.metadata['post_hour']}:00")
    print(f"    \"{doc.page_content[:100]}...\"")