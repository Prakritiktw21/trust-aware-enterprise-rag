# Trust-Aware Enterprise RAG

A trust-aware Retrieval-Augmented Generation (RAG) system for enterprise documents with built-in safety, verification, and auditability.

## Why this project?

Large Language Models are powerful but unsafe by default for enterprise use due to hallucinations, lack of grounding, and inability to reason about risk.  
This project explores how RAG can be combined with verification, domain-aware routing, and transparency mechanisms to build safer, more trustworthy AI systems.

I built this project to deeply understand how Retrieval-Augmented Generation works in real systems, how hallucinations can be detected and mitigated, and how to design LLM-based applications that are safe enough for production use in enterprise environments.

## Features
- Document-grounded question answering
- Risk-aware domain classification
- Faithfulness (hallucination) detection
- Human review flags for sensitive domains
- Source citations for every answer
- Streamlit-based interactive UI

## Architecture
1. PDF ingestion and chunking
2. Vector retrieval with FAISS
3. Domain risk classification
4. Answer generation (Flan-T5)
5. Faithfulness verification via semantic similarity
6. Logging and explainability

## Example Output
- Domain classification
- Risk confidence
- Faithfulness score
- Citations
- Flags for unsafe or uncertain responses

## Evaluation & Testing
The system includes an offline evaluation harness (`evaluate.py`) used to test:
- In-domain factual queries
- Out-of-domain queries
- High-risk domain queries (medical, legal, etc.)

Metrics tracked:
- Faithfulness score (semantic grounding)
- Domain classification
- Safety flags

This ensures that hallucinations, unsafe answers, and unsupported outputs are detected before deployment.

## Tech Stack
- Python, Streamlit
- FAISS
- SentenceTransformers
- Hugging Face Transformers
- LangChain

## Usage
```bash
pip install -r requirements.txt
streamlit run app.py

## Disclaimer

This project is intended for educational and research purposes only. It is not a certified system for medical, legal, or regulatory decision-making and should not be used as a substitute for professional judgment. All outputs should be reviewed by qualified humans before being used in high-risk contexts.
