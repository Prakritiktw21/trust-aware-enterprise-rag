import os
import csv
from datetime import datetime, timezone
from typing import List, Dict

from transformers import pipeline
from sentence_transformers import SentenceTransformer, util

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_text_splitters import RecursiveCharacterTextSplitter

from pypdf import PdfReader


# --------- Load & chunk PDFs ---------

def load_pdfs(folder: str) -> List[Dict]:
    docs = []
    for fname in os.listdir(folder):
        if fname.lower().endswith(".pdf"):
            path = os.path.join(folder, fname)
            print(f"Loading: {path}")
            reader = PdfReader(path)
            for i, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                if text.strip():
                    docs.append({"text": text, "source": fname, "page": i + 1})
                else:
                    print(f"Empty page: {fname} page {i+1}")
    print(f"Loaded {len(docs)} pages")
    return docs

def chunk_docs(docs: List[Dict], chunk_size=800, overlap=100) -> List[Dict]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    chunks = []
    for d in docs:
        parts = splitter.split_text(d["text"])
        if not parts:
            print(f"No chunks for {d['source']} page {d['page']}")
        for p in parts:
            if p.strip():
                chunks.append({"text": p, "source": d["source"], "page": d["page"]})
    print(f"Created {len(chunks)} chunks")
    return chunks



# --------- Embedding models ---------

# LangChain wrapper for FAISS
lc_embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Raw model for semantic verification
verify_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


# --------- Build vector store ---------

def build_vector_store(chunks: List[Dict]):
    if not chunks:
        raise ValueError("No text chunks were created. Check PDF loading and chunking.")

    texts = [c["text"] for c in chunks]
    metadatas = [{"source": c["source"], "page": c["page"]} for c in chunks]

    print(f"Building vector store with {len(texts)} chunks")

    return FAISS.from_texts(texts, lc_embeddings, metadatas=metadatas)



# --------- Retriever ---------

def retrieve(query: str, db, k=4):
    results = db.similarity_search(query, k=k)
    return [{"text": r.page_content, "source": r.metadata["source"], "page": r.metadata["page"]} for r in results]


# --------- Risk Router ---------

risk_classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

RISK_LABELS = [
    "human resources and employment policy",
    "cybersecurity and information security",
    "medical and healthcare advice",
    "legal and compliance matters",
    "general technical information"
]

def classify_risk(query: str):
    result = risk_classifier(query, RISK_LABELS)
    return result["labels"][0], result["scores"][0]


# --------- Generator ---------

generator = pipeline("text2text-generation", model="google/flan-t5-base")


# --------- Verifier ---------

def faithfulness(answer: str, context_chunks: List[str]) -> float:
    ctx = " ".join(context_chunks[:2])
    a = verify_model.encode(answer, convert_to_tensor=True)
    c = verify_model.encode(ctx, convert_to_tensor=True)
    return util.cos_sim(a, c).item()


# --------- Logger ---------

LOG_FILE = "rag_logs.csv"

def log_interaction(row: Dict):
    exists = os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not exists:
            writer.writeheader()
        writer.writerow(row)


# --------- Full Pipeline ---------

def run_rag(query: str, db):
    label, risk_score = classify_risk(query)
    results = retrieve(query, db)

    context_chunks = [r["text"] for r in results]
    context = "\n\n".join(context_chunks)[:1800]

    prompt = f"""Answer strictly using the context.

Context:
{context}

Question: {query}
Answer:"""

    answer = generator(prompt, max_new_tokens=150)[0]["generated_text"]
    faith = faithfulness(answer, context_chunks)

    flags = []
    if label in ["medical and healthcare advice", "legal and compliance matters"]:
        flags.append("High-risk domain — human review recommended")
    if faith < 0.4:
        flags.append("Low faithfulness — possible hallucination")

    citations = [f'{r["source"]} (page {r["page"]})' for r in results]

    result = {
        "query": query,
        "domain": label,
        "risk_confidence": round(risk_score, 2),
        "faithfulness": round(faith, 3),
        "answer": answer,
        "sources": "; ".join(citations),
        "flags": "; ".join(flags),
        "timestamp": datetime.now(timezone.utc).isoformat()
    }

    log_interaction(result)
    return result
