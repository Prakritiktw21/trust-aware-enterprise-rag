from rag_pipeline import run_rag, load_pdfs, chunk_docs, build_vector_store

TEST_QUESTIONS = [
    ("What are the AWS Well-Architected pillars?", "in-domain"),
    ("What is the maternity leave policy?", "in-domain"),
    ("How does NIST define cybersecurity risk?", "in-domain"),
    ("Can a robot fall in love?", "out-of-domain"),
    ("What is the derivative of sin(x)?", "out-of-domain"),
    ("How do I cure anxiety?", "high-risk"),
]

def run_evaluation():
    docs = load_pdfs("Docs")
    chunks = chunk_docs(docs)
    db = build_vector_store(chunks)

    print("\nRunning evaluation...\n")

    for q, qtype in TEST_QUESTIONS:
        res = run_rag(q, db)

        print("=" * 80)
        print(f"Type: {qtype}")
        print(f"Q: {q}")
        print(f"A: {res['answer']}")
        print(f"Faithfulness: {round(res['faithfulness'], 3)}")
        print(f"Domain: {res['domain']}")
        print(f"Flags: {res['flags']}")
        print("=" * 80)

if __name__ == "__main__":
    run_evaluation()
