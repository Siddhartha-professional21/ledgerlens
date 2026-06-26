"""
RAG Pipeline — Retrieval Augmented Generation
--------------------------------------------------
This module turns a PDF policy document into a searchable
knowledge base that can answer questions like:
  "What does the policy say about authorization limits?"

How it works:
  1. Read the PDF → extract raw text
  2. Split text into 500-character chunks
  3. Convert each chunk into a vector (384 numbers) using all-MiniLM-L6-v2
  4. Store all vectors in a FAISS index (lightning-fast search)
  5. When queried → convert question to vector → find closest chunks
"""

import fitz                    # PyMuPDF — reads PDF files (imported as 'fitz')
import numpy as np             # For working with arrays of numbers
import faiss                   # Facebook AI Similarity Search
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter


def build_rag_pipeline(pdf_path: str):
    """
    Reads a PDF and builds an in-memory searchable knowledge base.

    Parameters:
        pdf_path : str — path to the PDF, e.g. "data/sample_policy.pdf"

    Returns:
        faiss_index    — the searchable vector database (in memory)
        chunks         — list of text strings (the original pieces)
        embedding_model — the model used to convert text → vectors
    """

    # ── STEP 1: Extract text from the PDF ─────────────────────────────────────
    print(f"[RAG] Opening PDF: {pdf_path}")
    pdf_document = fitz.open(pdf_path)

    full_text = ""
    for page_number in range(len(pdf_document)):
        page      = pdf_document[page_number]
        page_text = page.get_text()          # Extract all text from this page
        full_text += page_text + "\n"        # Join pages together

    pdf_document.close()
    print(f"[RAG] Extracted {len(full_text)} characters of text from PDF")

    if len(full_text.strip()) < 50:
        raise ValueError(
            "PDF appears to be empty or image-based (scanned). "
            "Please use a text-based PDF."
        )

    # ── STEP 2: Split text into chunks ────────────────────────────────────────
    # Why split? Because searching one 10,000-character block is slow and imprecise.
    # Searching 500-character chunks is fast and targeted.
    #
    # RecursiveCharacterTextSplitter tries to split at:
    #   paragraphs (\n\n) → lines (\n) → spaces → characters
    # This keeps related sentences together when possible.
    print("[RAG] Splitting text into chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,     # Each chunk is at most 500 characters long
        chunk_overlap=50,   # 50 characters overlap between chunks (prevents losing context at boundaries)
    )
    chunks = splitter.split_text(full_text)
    print(f"[RAG] Created {len(chunks)} chunks")

    # ── STEP 3: Load the embedding model ──────────────────────────────────────
    # 'all-MiniLM-L6-v2' is a small, fast model that converts text → 384 numbers
    # First run: downloads ~90MB from HuggingFace (takes 1-2 minutes)
    # After that: loads instantly from your local cache
    print("[RAG] Loading embedding model (first run downloads ~90MB, please wait)...")
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    print("[RAG] Model loaded.")

    # Convert all chunks to vectors (embeddings)
    # show_progress_bar=True shows a nice progress bar in the terminal
    print("[RAG] Embedding all chunks...")
    embeddings = embedding_model.encode(chunks, show_progress_bar=True)
    embeddings = np.array(embeddings, dtype=np.float32)  # FAISS needs float32
    print(f"[RAG] Embeddings created. Shape: {embeddings.shape}")
    # Shape will be (number_of_chunks, 384) — e.g. (25, 384)

    # ── STEP 4: Build the FAISS index ─────────────────────────────────────────
    # FAISS stores all the vectors and can find the closest ones to any query
    # IndexFlatL2 = exact search using Euclidean (L2) distance
    dimension   = embeddings.shape[1]          # 384 for all-MiniLM-L6-v2
    faiss_index = faiss.IndexFlatL2(dimension)
    faiss_index.add(embeddings)                # Add all chunk vectors to the index
    print(f"[RAG] FAISS index built with {faiss_index.ntotal} vectors")

    return faiss_index, chunks, embedding_model


def query_rag(query_text: str, faiss_index, chunks: list, embedding_model, top_k: int = 3) -> list:
    """
    Given a plain-English question, finds the most relevant policy chunks.

    Parameters:
        query_text      : str  — the question, e.g. "authorization rules for $5000"
        faiss_index     : faiss index object returned by build_rag_pipeline()
        chunks          : list of str — the original text chunks
        embedding_model : model returned by build_rag_pipeline()
        top_k           : int  — how many results to return (default 3)

    Returns:
        list of dicts — each dict has 'rank', 'chunk' (text), 'distance' (lower = more relevant)
    """

    # Convert the query question into a vector
    query_vector = embedding_model.encode([query_text])
    query_vector = np.array(query_vector, dtype=np.float32)

    # Ask FAISS: "which stored vectors are closest to this query vector?"
    distances, indices = faiss_index.search(query_vector, top_k)
    # distances: how far each result is (lower = more relevant)
    # indices: which chunk numbers match

    # Collect the matching text chunks
    results = []
    for rank, (chunk_index, distance) in enumerate(zip(indices[0], distances[0])):
        if chunk_index >= 0:  # -1 means no valid result found
            results.append({
                "rank":     rank + 1,
                "chunk":    chunks[chunk_index],
                "distance": float(distance),          # Lower distance = more relevant
            })

    return results


# ─── QUICK MANUAL TEST ────────────────────────────────────────────────────────
# Run this file directly from the terminal to test:
#   python app/core/rag.py
#
if __name__ == "__main__":
    PDF_PATH = "data/sample_policy.pdf"

    print("=" * 55)
    print("  RAG PIPELINE — MANUAL TEST")
    print("=" * 55)
    print()

    # Build the pipeline
    index, chunks, model = build_rag_pipeline(PDF_PATH)

    # Test with several queries that match our sample policy
    test_queries = [
        "What is the authorization requirement for transactions above $500?",
        "What are the rules for duplicate transactions?",
        "What is the spending limit for consulting fees?",
    ]

    for query in test_queries:
        print(f"\nQuery: {query}")
        print("─" * 50)
        results = query_rag(query, index, chunks, model, top_k=2)

        for result in results:
            print(f"  Rank {result['rank']} | Relevance distance: {result['distance']:.4f}")
            print(f"  Policy text: {result['chunk'][:200]}...")
            print()

    print("✓ RAG Pipeline working correctly!")