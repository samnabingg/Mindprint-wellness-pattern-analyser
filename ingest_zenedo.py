import pandas as pd
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from dotenv import load_dotenv
import glob
import os

load_dotenv()

# ── 1. Load all 4 Zenodo CSVs ────────────────────────────────────────────────
files = [
    "anxiety_2018_features_tfidf_256.csv",
    "anxiety_2019_features_tfidf_256.csv",
    "depression_2018_features_tfidf_256.csv",
    "depression_2019_features_tfidf_256.csv",
]

dfs = []
for f in files:
    if os.path.exists(f):
        df = pd.read_csv(f, usecols=[
            "subreddit", "date", "post",
            "sent_compound", "sent_neg", "sent_pos",
            "suicidality_total", "isolation_total",
            "economic_stress_total", "n_words"
        ])
        df["source_file"] = f
        dfs.append(df)
        print(f"Loaded {len(df)} rows from {f}")
    else:
        print(f"WARNING: {f} not found")

combined = pd.concat(dfs, ignore_index=True)

# ── 2. Clean ─────────────────────────────────────────────────────────────────
combined = combined.dropna(subset=["post", "date"])
combined = combined[combined["post"].str.strip() != ""]
combined = combined[combined["post"].str.len() > 30]  # skip very short posts
print(f"\nTotal rows after cleaning: {len(combined)}")

# ── 3. Parse real timestamps ──────────────────────────────────────────────────
combined["date"] = pd.to_datetime(combined["date"], errors="coerce")
combined = combined.dropna(subset=["date"])
combined["post_hour"] = combined["date"].dt.hour
combined["timestamp"] = combined["date"].dt.isoformat() if hasattr(combined["date"].dt, "isoformat") else combined["date"].astype(str)

# ── 4. Sample to keep costs/time manageable (adjust as needed) ───────────────
combined = combined.sample(n=min(3000, len(combined)), random_state=42)
print(f"Using {len(combined)} rows for ingestion")

# ── 5. Convert to Documents ───────────────────────────────────────────────────
docs = []
for _, row in combined.iterrows():
    doc = Document(
        page_content=str(row["post"]),
        metadata={
            "status":           str(row["subreddit"]),
            "timestamp":        str(row["date"]),
            "sentiment":        round(float(row["sent_compound"]), 3),
            "post_hour":        int(row["post_hour"]),
            "suicidality":      int(row["suicidality_total"]),
            "isolation":        int(row["isolation_total"]),
            "economic_stress":  int(row["economic_stress_total"]),
            "word_count":       int(row["n_words"]),
            "source":           "zenodo_harvard_mit",
        }
    )
    docs.append(doc)

print(f"Created {len(docs)} documents")

# ── 6. Add to EXISTING ChromaDB (don't overwrite Kaggle data) ────────────────
print("Embedding and storing... (2-3 minutes)")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
db.add_documents(docs)

print(f"\nDone! Zenodo data added to existing vector DB.")
print(f"Sample — Subreddit: {docs[0].metadata['status']} | "
      f"Sentiment: {docs[0].metadata['sentiment']} | "
      f"Isolation score: {docs[0].metadata['isolation']} | "
      f"Date: {docs[0].metadata['timestamp']}")