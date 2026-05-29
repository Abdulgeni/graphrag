# 🕸️ GraphRAG — Knowledge Graph + RAG

Smarter retrieval using entity relationships. Goes beyond text similarity to understand how concepts connect.

## 🚀 Live Demo

[graphrag.streamlit.app](https://graphrag.streamlit.app)

## 🧠 How It Works
1. Extracts entities (people, orgs, technologies, concepts)
2. Builds a knowledge graph of relationships
3. When you ask, finds connected concepts
4. Returns both related entities AND relevant chunks

## 🛠️ Tech Stack
Python | Streamlit | Sentence Transformers | NetworkX | PyPDF2

## ⚡ Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
