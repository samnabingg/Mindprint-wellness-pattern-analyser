import pandas as pd
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from dotenv import load_dotenv
from datetime import datetime, timedelta
import random
import os

load_dotenv()

# ── 1. Load the CSV ──────────────────────────────────────────────────────────
df = pd.read_csv("kaggle.csv")          
df = df.dropna(subset=["statement", "status"]) # drop empty rows
df = df[df["statement"].str.strip() != ""]     # drop blank statements
df = df.sample(n=2000, random_state=42)        # use 2000 rows to keep costs low
print(f"Loaded {len(df)} rows")

# ── 2. Add simulated timestamps (2018–2019 spread) ───────────────────────────
start_date = datetime(2018, 1, 1)
end_date   = datetime(2019, 12, 31)
date_range = (end_date - start_date).days

def random_date():
    offset = random.randint(0, date_range)
    dt = start_date + timedelta(days=offset)
    # simulate late-night posts for stress/depression (key for temporal analysis)
    if random.random() < 0.3:
        hour = random.randint(0, 4)   # 12am–4am
    else:
        hour = random.randint(7, 23)
    return dt.replace(hour=hour).isoformat()

df["timestamp"] = [random_date() for _ in range(len(df))]

# ── 3. Add sentiment scores with VADER ───────────────────────────────────────
analyzer = SentimentIntensityAnalyzer()

def get_sentiment(text):
    scores = analyzer.polarity_scores(str(text))
    return scores["compound"]  # -1 (very negative) to +1 (very positive)

df["sentiment"] = df["statement"].apply(get_sentiment)
print("Sentiment scoring done.")

# ── 4. Convert rows to LangChain Documents ───────────────────────────────────
docs = []
for _, row in df.iterrows():
    doc = Document(
        page_content=str(row["statement"]),
        metadata={
            "status":    row["status"],
            "timestamp": row["timestamp"],
            "sentiment": round(float(row["sentiment"]), 3),
            "post_hour": int(row["timestamp"][11:13]),  # extract hour for analysis
        }
    )
    docs.append(doc)

print(f"Created {len(docs)} documents.")

# ── 5. Embed and store in ChromaDB ───────────────────────────────────────────
print("Embedding and storing... (this takes ~1-2 minutes)")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

db = Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    persist_directory="./chroma_db"
)


print("Done! Vector database saved to ./chroma_db")
print(f"Sample entry — Status: {docs[0].metadata['status']} | "
      f"Sentiment: {docs[0].metadata['sentiment']} | "
      f"Time: {docs[0].metadata['timestamp']}")