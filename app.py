import streamlit as st
import tempfile
import PyPDF2
import numpy as np
import networkx as nx
from sentence_transformers import SentenceTransformer
import re
from collections import Counter

st.set_page_config(page_title="GraphRAG", page_icon="🕸️")
st.title("🕸️ GraphRAG — Knowledge Graph + RAG")
st.markdown("Smarter retrieval using entity relationships, not just text similarity.")

# Sidebar
with st.sidebar:
    st.header("🧠 GraphRAG vs Regular RAG")
    st.markdown("""
    **Regular RAG:** Finds similar text
    
    **GraphRAG:** Finds related concepts
    - Person → Company → Industry
    - Product → Feature → Benefit
    - Cause → Effect → Solution
    
    ---
    🆓 100% Free
    """)

# Load model
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

# Extract entities from text
def extract_entities(text):
    """Simple entity extraction using patterns."""
    entities = {
        'people': [],
        'organizations': [],
        'technologies': [],
        'concepts': []
    }
    
    # Find capitalized phrases (potential entities)
    capitalized = re.findall(r'[A-Z][a-z]+(?:\s[A-Z][a-z]+)*', text)
    
    # Tech keywords
    tech_keywords = [
        'Python', 'Streamlit', 'RAG', 'API', 'AI', 'ML', 'GraphRAG',
        'LLM', 'Embedding', 'Vector', 'Database', 'Cloud', 'Docker',
        'Kubernetes', 'REST', 'GraphQL', 'SQL', 'NoSQL'
    ]
    
    for keyword in tech_keywords:
        if keyword.lower() in text.lower():
            entities['technologies'].append(keyword)
    
    # People (Mr./Ms./Dr. patterns)
    people = re.findall(r'(?:Dr\.|Mr\.|Ms\.)\s[A-Z][a-z]+', text)
    entities['people'] = list(set(people))
    
    # Organizations (Inc, Corp, LLC patterns)
    orgs = re.findall(r'[A-Z][a-z]+(?:\s[A-Z][a-z]+)*(?:\s(?:Inc|Corp|LLC|Ltd|Group))', text)
    entities['organizations'] = list(set(orgs))
    
    # General concepts (repeated important words)
    words = re.findall(r'\b[a-zA-Z]{5,}\b', text.lower())
    common_words = set(['about', 'which', 'their', 'there', 'would', 'could', 'should'])
    important = [w for w in words if w not in common_words]
    entities['concepts'] = [word for word, count in Counter(important).most_common(5)]
    
    return entities

# Build knowledge graph
def build_graph(chunks):
    """Create a knowledge graph from document chunks."""
    G = nx.Graph()
    
    for i, chunk in enumerate(chunks):
        entities = extract_entities(chunk)
        
        # Add all entities as nodes
        all_entities = (
            entities['people'] +
            entities['organizations'] +
            entities['technologies'] +
            entities['concepts']
        )
        
        # Connect entities that appear in the same chunk
        for j, entity1 in enumerate(all_entities):
            if entity1 not in G:
                G.add_node(entity1, type='entity')
            
            for entity2 in all_entities[j+1:]:
                if entity2 not in G:
                    G.add_node(entity2, type='entity')
                
                if G.has_edge(entity1, entity2):
                    G[entity1][entity2]['weight'] += 1
                else:
                    G.add_edge(entity1, entity2, weight=1)
    
    return G

# Upload
uploaded_files = st.file_uploader(
    "Upload PDF documents:",
    type="pdf",
    accept_multiple_files=True
)

if uploaded_files:
    all_chunks = []
    
    st.info(f"📂 Processing {len(uploaded_files)} documents...")
    
    for uploaded_file in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name
        
        pdf_reader = PyPDF2.PdfReader(tmp_path)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text()
        
        chunks = [chunk.strip() for chunk in text.split('\n\n') if len(chunk.strip()) > 100]
        all_chunks.extend(chunks)
        
        st.write(f"✅ {uploaded_file.name}: {len(chunks)} chunks")
    
    st.success(f"📦 Total: {len(all_chunks)} chunks")
    
    # Build knowledge graph
    with st.spinner("🕸️ Building knowledge graph..."):
        G = build_graph(all_chunks)
    
    st.success(f"🕸️ Knowledge graph built: {G.number_of_nodes()} entities, {G.number_of_edges()} connections")
    
    # Show graph stats
    with st.expander("📊 Knowledge Graph Stats"):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Entities", G.number_of_nodes())
        with col2:
            st.metric("Connections", G.number_of_edges())
        with col3:
            # Top connected entities
            degrees = dict(G.degree())
            top_entity = max(degrees, key=degrees.get) if degrees else "N/A"
            st.metric("Most Connected", top_entity)
    
    # Create embeddings
    with st.spinner("🔢 Creating embeddings..."):
        chunk_embeddings = model.encode(all_chunks)
    
    # Question
    question = st.text_input("Ask about relationships in your documents:")
    
    if question:
        with st.spinner("🔍 Searching with knowledge graph..."):
            # Extract entities from question
            q_entities = extract_entities(question)
            all_q_entities = (
                q_entities['people'] +
                q_entities['organizations'] +
                q_entities['technologies'] +
                q_entities['concepts']
            )
            
            # Find related entities from graph
            related = set()
            for entity in all_q_entities:
                if entity in G:
                    neighbors = list(G.neighbors(entity))
                    related.update(neighbors[:5])
            
            # Regular RAG search
            q_embedding = model.encode([question])[0]
            similarities = np.dot(chunk_embeddings, q_embedding) / (
                np.linalg.norm(chunk_embeddings, axis=1) * np.linalg.norm(q_embedding)
            )
            
            top_indices = np.argsort(similarities)[-5:][::-1]
            
            # Results
            st.subheader("🕸️ GraphRAG Results")
            
            if related:
                st.markdown("**Related entities found in knowledge graph:**")
                st.markdown(", ".join(list(related)[:10]))
            
            st.markdown("---")
            st.markdown("**Top document chunks:**")
            
            for rank, idx in enumerate(top_indices):
                score = similarities[idx]
                with st.expander(f"Chunk #{rank+1} | Score: {score:.2f}"):
                    st.write(all_chunks[idx][:500])