import sys
import json
import pandas as pd
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

# ── 1. Load vector DB + LLM ──────────────────────────────────────────────────
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
retriever = db.as_retriever(search_kwargs={"k": 5})
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

# ── 2. Prompt ────────────────────────────────────────────────────────────────
prompt = PromptTemplate.from_template("""
You are a behavioral signal analysis system. Your job is to analyze the 
emotional and linguistic patterns in a social media post and return a 
structured JSON assessment.

You MUST respond ONLY with valid JSON. No extra text, no explanation outside 
the JSON block.

Use this exact format:
{{
  "label": "<one of: Normal, Anxiety, Depression, Stress, Burnout, Mixed>",
  "wellness_score": <integer from 0 to 10, where 10 is very healthy, 0 is severe distress>,
  "confidence": "<Low | Medium | High>",
  "signals": {{
    "sleep_issues": <true or false>,
    "isolation_language": <true or false>,
    "negative_self_talk": <true or false>,
    "hopelessness": <true or false>,
    "stress_language": <true or false>
  }},
  "explanation": "<2-3 sentences explaining the label and score in plain English, based on language patterns only>",
  "similar_historical_posts": [
    {{
      "status": "<label of retrieved post>",
      "sentiment": <sentiment score>,
      "excerpt": "<first 80 chars of post>"
    }}
  ],
  "disclaimer": "This is a linguistic pattern analysis only, not a medical assessment."
}}

Similar posts from historical data:
{context}

Post to analyze:
\"\"\"{post}\"\"\"

JSON response:""")

# ── 3. Format retrieved docs ─────────────────────────────────────────────────
def format_docs(docs):
    return "\n\n".join(
        f"[Status: {d.metadata.get('status','?')} | "
        f"Sentiment: {d.metadata.get('sentiment','?')} | "
        f"Hour: {d.metadata.get('post_hour','?')}:00]\n{d.page_content[:200]}"
        for d in docs
    )

# ── 4. Core analysis function ────────────────────────────────────────────────
def analyze_post(post_text):
    docs = retriever.invoke(post_text)
    context = format_docs(docs)

    chain = prompt | llm | StrOutputParser()
    raw = chain.invoke({"post": post_text, "context": context})

    # attach retrieved docs to result
    try:
        result = json.loads(raw)
        result["similar_historical_posts"] = [
            {
                "status": d.metadata.get("status", "?"),
                "sentiment": d.metadata.get("sentiment", "?"),
                "excerpt": d.page_content[:80]
            }
            for d in docs
        ]
    except json.JSONDecodeError:
        result = {"raw_response": raw, "error": "JSON parse failed"}

    return result

# ── 5. Pretty print ──────────────────────────────────────────────────────────
def print_result(post, result):
    print(f"\n{'='*60}")
    print(f"POST: \"{post[:100]}...\"" if len(post) > 100 else f"POST: \"{post}\"")
    print(f"{'='*60}")

    if "error" in result:
        print(f"Error: {result.get('raw_response')}")
        return

    score = result.get("wellness_score", "?")
    label = result.get("label", "?")
    conf  = result.get("confidence", "?")

    # wellness bar
    filled = int(score) if isinstance(score, int) else 0
    bar = "█" * filled + "░" * (10 - filled)
    print(f"\nLabel       : {label}")
    print(f"Wellness    : [{bar}] {score}/10")
    print(f"Confidence  : {conf}")

    signals = result.get("signals", {})
    active = [k.replace("_", " ") for k, v in signals.items() if v]
    print(f"Signals     : {', '.join(active) if active else 'none detected'}")
    print(f"\nExplanation : {result.get('explanation', '')}")
    print(f"\nDisclaimer  : {result.get('disclaimer', '')}")

    print(f"\n── Similar historical posts ──")
    for i, p in enumerate(result.get("similar_historical_posts", [])[:3]):
        print(f"  [{i+1}] {p['status']} | sentiment {p['sentiment']} | \"{p['excerpt']}\"")

# ── 6. SINGLE POST MODE ──────────────────────────────────────────────────────
def run_single(post_text):
    print("Analyzing post...")
    result = analyze_post(post_text)
    print_result(post_text, result)
    return result

# ── 7. BATCH MODE ────────────────────────────────────────────────────────────
def run_batch(csv_path, text_col="statement", label_col="status",
              sample_n=10, output_path="batch_results.csv"):
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=[text_col])

    # sample evenly across labels for a balanced test
    if label_col in df.columns:
        df = (df.groupby(label_col, group_keys=False)
                .apply(lambda x: x.sample(min(len(x), sample_n // df[label_col].nunique()),
                                           random_state=42))
                .reset_index(drop=True))
    else:
        df = df.sample(n=min(sample_n, len(df)), random_state=42)

    print(f"Running batch analysis on {len(df)} posts...\n")

    results = []
    for i, row in df.iterrows():
        post = str(row[text_col])
        actual_label = row.get(label_col, "unknown") if label_col in df.columns else "unknown"
        print(f"[{i+1}/{len(df)}] Analyzing: \"{post[:60]}...\"")

        result = analyze_post(post)
        results.append({
            "post":           post[:200],
            "actual_label":   actual_label,
            "predicted_label": result.get("label", "error"),
            "wellness_score": result.get("wellness_score", "?"),
            "confidence":     result.get("confidence", "?"),
            "explanation":    result.get("explanation", ""),
            "sleep_issues":   result.get("signals", {}).get("sleep_issues", False),
            "isolation":      result.get("signals", {}).get("isolation_language", False),
            "negative_self_talk": result.get("signals", {}).get("negative_self_talk", False),
        })

    out_df = pd.DataFrame(results)
    out_df.to_csv(output_path, index=False)
    print(f"\nBatch complete. Results saved to {output_path}")

    # quick accuracy summary
    if label_col in df.columns:
        correct = sum(
            r["actual_label"].lower() == r["predicted_label"].lower()
            for r in results
            if r["predicted_label"] != "error"
        )
        print(f"Label match rate: {correct}/{len(results)} "
              f"({round(correct/len(results)*100)}%)")

    return out_df

# ── 8. Entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) > 1:
        arg = " ".join(sys.argv[1:])

        if arg.endswith(".csv"):
            # batch mode: python classifier.py kaggle.csv
            run_batch(arg, text_col="statement", label_col="status", sample_n=20)
        else:
            # single mode: python classifier.py "I can't sleep and feel hopeless"
            run_single(arg)
    else:
        # default test
        run_single("I haven't been able to sleep for days. Everything feels pointless and I don't want to talk to anyone.")