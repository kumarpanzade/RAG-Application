import os
import chromadb
from sentence_transformers import SentenceTransformer
from PyPDF2 import PdfReader
import requests
import streamlit as st
from typing import List, Dict, Any

from config import (
    OLLAMA_API_URL,
    OLLAMA_MODEL_NAME,
    OLLAMA_TEMPERATURE,
    OLLAMA_TOP_P,
    OLLAMA_MAX_TOKENS
)


def extract_text_from_pdf(pdf_file) -> str:
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text.strip()

def split_text_into_chunks(text: str, chunk_size: int = 500, overlap: int = 100) -> List[str]:
    if not text:
        return []
    
    chunks = []
    start = 0
    text_length = len(text)
    
    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunk = text[start:end].strip()
        
        if chunk:
            chunks.append(chunk)
        
        if end >= text_length:
            break
            
        start += chunk_size - overlap
    
    return chunks

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("BAAI/bge-large-en-v1.5")

def create_or_load_chroma_collection(collection_name: str = "rag-pdf-collection"):
    db_path = "db"
    if not os.path.exists(db_path):
        os.makedirs(db_path)
        
    client = chromadb.PersistentClient(path=db_path)
    
    try:
        collection = client.get_collection(collection_name)
    except:
        collection = client.create_collection(
            collection_name,
            metadata={"description": "Multi-PDF RAG collection"}
        )
        
    return collection

def embed_and_store_chunks(chunks: List[str], embedder, collection, filename: str):
    embeddings = embedder.encode(chunks).tolist()
    
    ids = [f"{filename}_chunk_{i:04d}" for i in range(len(chunks))]
    
    metadatas = [
        {
            "source": filename,
            "chunk_id": i,
            "total_chunks": len(chunks),
            "chunk_size": len(chunk)
        } 
        for i, chunk in enumerate(chunks)
    ]
    
    # Delete existing chunks for this file if any
    try:
        existing_results = collection.get(where={"source": filename})
        if existing_results and existing_results['ids']:
            collection.delete(where={"source": filename})
    except:
        pass
    
    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=ids,
        metadatas=metadatas
    )
    
    return True

def get_top_k_chunks(question: str, embedder, collection, k: int = 5, source_filter: str = None) -> Dict[str, Any]:
    question_embedding = embedder.encode([question])[0].tolist()
    
    query_params = {
        "query_embeddings": [question_embedding],
        "n_results": k
    }
    
    if source_filter:
        query_params["where"] = {"source": source_filter}
    
    results = collection.query(**query_params)
    
    if not results["documents"] or not results["documents"][0]:
        return {"context": "", "sources": [], "chunks": []}
    
    documents = results["documents"][0]
    metadatas = results["metadatas"][0] if results["metadatas"] else []
    distances = results["distances"][0] if results["distances"] else []
    
    context_parts = []
    sources = []
    chunk_info = []
    
    for i, (doc, metadata, distance) in enumerate(zip(documents, metadatas, distances)):
        source = metadata.get("source", "Unknown") if metadata else "Unknown"
        chunk_id = metadata.get("chunk_id", i) if metadata else i
        
        context_parts.append(f"[Source: {source}] {doc}")
        if source not in sources:
            sources.append(source)
        
        chunk_info.append({
            "text": doc,
            "source": source,
            "chunk_id": chunk_id,
            "distance": distance
        })
    
    return {
        "context": "\n\n".join(context_parts),
        "sources": sources,
        "chunks": chunk_info
    }

def ask_llm(question: str, context_info: Dict[str, Any]) -> Dict[str, Any]:
    context = context_info.get("context", "")
    sources = context_info.get("sources", [])
    
    if not context.strip():
        return {
            "answer": "No relevant context found. Please upload relevant PDFs.",
            "sources": [],
            "error": "No context available"
        }
    
    prompt = f"""You are a helpful AI assistant. Use the provided context from PDF documents to answer the question accurately.

Context from uploaded PDFs:
{context}

Question: {question}

Please provide a comprehensive answer based on the context above:"""

    try:
        response = requests.post(
            OLLAMA_API_URL,
            json={
                "model": OLLAMA_MODEL_NAME,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": OLLAMA_TEMPERATURE,
                    "top_p": OLLAMA_TOP_P,
                    "max_tokens": OLLAMA_MAX_TOKENS
                }
            },
            timeout=60
        )
        
        if response.status_code == 200:
            answer = response.json().get("response", "").strip()
            return {
                "answer": answer,
                "sources": sources,
                "error": None
            }
        else:
            return {
                "answer": "Error connecting to language model.",
                "sources": [],
                "error": f"API error: {response.status_code}"
            }
    
    except requests.exceptions.RequestException as e:
        return {
            "answer": "Failed to connect to the language model.",
            "sources": [],
            "error": str(e)
        }

def get_collection_stats(collection) -> Dict[str, Any]:
    all_data = collection.get()
    total_chunks = len(all_data['ids']) if all_data['ids'] else 0
    
    sources = []
    if all_data['metadatas']:
        sources = list(set(
            metadata.get('source', 'Unknown') 
            for metadata in all_data['metadatas']
        ))
        
    return {
        "total_chunks": total_chunks,
        "sources": sources,
        "source_count": len(sources)
    }

def clear_collection(collection):
    all_data = collection.get()
    if all_data['ids']:
        collection.delete(ids=all_data['ids'])
        return True
    return False