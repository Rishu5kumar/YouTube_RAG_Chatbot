import os
from dataclasses import dataclass
from typing import Optional
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
import numpy as np
from gensim.models import Word2Vec

load_dotenv()

CHAT_MODEL = os.getenv("HF_CHAT_MODEL", "google/gemma-2-2b-it")
INDEX_DIR = os.getenv("INDEX_DIR", "app/storage")

@dataclass
class RAGConfig:
    chunk_size: int = 1000
    chunk_overlap: int = 200
    k: int = 4

# Prompt template
from langchain_core.prompts import PromptTemplate
PROMPT = PromptTemplate(
    template=(
        "You are a helpful assistant.\n"
        "Answer ONLY from the provided transcript context.\n"
        "If the context is insufficient, say you don't know.\n\n"
        "{context}\n\nQuestion: {question}"
    ),
    input_variables=["context", "question"],
)

# --- Transcript fetch ---
def fetch_transcript_text(video_id: str) -> str:
    try:
        ytt_api = YouTubeTranscriptApi()
        fetched_transcript = ytt_api.fetch(video_id)
        fetched = fetched_transcript.to_raw_data()
        # fetched = YouTubeTranscriptApi.get_transcript(video_id)
        return " ".join(chunk["text"] for chunk in fetched)
    except TranscriptsDisabled:
        raise RuntimeError("Transcripts are disabled for this video.")
    except NoTranscriptFound:
        raise RuntimeError("No transcript found for this video.")
    except Exception as e:
        raise RuntimeError(f"Transcript fetch failed: {e}")
    
# --- Build Word2Vec embeddings ---
# --- Build Word2Vec embeddings ---
def build_embeddings(documents):
    sentences = [doc.page_content.lower().split() for doc in documents]
    model = Word2Vec(sentences, vector_size=100, window=5, min_count=1, workers=4)
    
    embeddings = []
    for doc in documents:
        tokens = doc.page_content.lower().split()
        vecs = [model.wv[t] for t in tokens if t in model.wv]
        if vecs:
            emb = np.mean(vecs, axis=0)
        else:
            emb = np.zeros(model.vector_size)
        embeddings.append(emb)
    
    return model, np.array(embeddings)


# --- Split transcript into documents ---
def process_transcript(text: str, cfg: Optional[RAGConfig] = None):
    cfg = cfg or RAGConfig()
    splitter = RecursiveCharacterTextSplitter(chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap)
    chunks = splitter.create_documents([text])
    return chunks

def persist_index(video_id: str, documents, embeddings):
    os.makedirs(INDEX_DIR, exist_ok=True)
    path = os.path.join(INDEX_DIR, f"{video_id}.npz")
    np.savez(path, embeddings=embeddings, texts=[doc.page_content for doc in documents])
    return path


def load_index(video_id: str):
    path = os.path.join(INDEX_DIR, f"{video_id}.npz")
    if not os.path.exists(path):
        raise RuntimeError("Index not found. Build it first.")
    data = np.load(path, allow_pickle=True)
    documents = [Document(page_content=text) for text in data["texts"]]
    embeddings = np.array(data["embeddings"])
    return documents, embeddings

def retrieve_relevant_chunks(query, model, documents, embeddings, top_k=4):
    query_tokens = query.lower().split()
    if not query_tokens:
        return []
    
    # Compute query vector
    vecs = [model.wv[t] for t in query_tokens if t in model.wv]
    if vecs:
        query_vec = np.mean(vecs, axis=0)
    else:
        query_vec = np.zeros(model.vector_size)

    # Cosine similarity with embeddings array
    scores = np.dot(embeddings, query_vec) / (np.linalg.norm(embeddings, axis=1) * np.linalg.norm(query_vec) + 1e-8)
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [documents[i] for i in top_indices]

# --- LLM ---
def make_llm() -> ChatHuggingFace:
    llm = HuggingFaceEndpoint(repo_id=CHAT_MODEL, task="conversational")
    return ChatHuggingFace(llm=llm)

# --- Answer generation ---
def answer_question_stream(video_id: str, query: str, k: int = 4):
    documents = load_index(video_id)
    model = Word2Vec([doc.page_content.lower().split() for doc in documents], vector_size=100, window=5, min_count=1, workers=1)
    relevant_docs = retrieve_relevant_chunks(query, model, documents, top_k=k)
    context = "\n\n".join([doc.page_content for doc in relevant_docs])
    
    llm = make_llm()
    prompt = PROMPT.invoke({"context": context, "question": query})
    answer_obj = llm.invoke(prompt)
    answer_text = getattr(answer_obj, "content", str(answer_obj))
    
    chunk_size = 50
    for i in range(0, len(answer_text), chunk_size):
        yield answer_text[i:i+chunk_size]

def answer_question(video_id: str, query: str, k: int = 4):
    documents = load_index(video_id)
    model = Word2Vec([doc.page_content.lower().split() for doc in documents], vector_size=100, window=5, min_count=1, workers=1)
    relevant_docs = retrieve_relevant_chunks(query, model, documents, top_k=k)
    context = "\n\n".join([doc.page_content for doc in relevant_docs])
    
    llm = make_llm()
    prompt = PROMPT.invoke({"context": context, "question": query})
    answer_obj = llm.invoke(prompt)
    answer_text = getattr(answer_obj, "content", str(answer_obj))
    
    return {
        "answer": answer_text,
        "context_docs": [doc.page_content for doc in relevant_docs],
    }

# --- Index video ---
def index_video(video_id: str, cfg: Optional[RAGConfig] = None):
    text = fetch_transcript_text(video_id)
    documents = process_transcript(text, cfg)
    model, documents = build_embeddings(documents)
    path = persist_index(video_id, documents)
    return path
