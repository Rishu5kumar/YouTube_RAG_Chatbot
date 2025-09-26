import re
import numpy as np
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from gensim.models import Word2Vec
from langchain.schema import Document
from nltk.tokenize import word_tokenize

YOUTUBE_ID_REGEX = r"(?:v=|\/)([0-9A-Za-z_-]{11}).*"

def extract_video_id(url_or_id: str) -> str | None:
    """Extract video ID from a YouTube URL or raw ID."""
    s = url_or_id.strip()
    if re.fullmatch(r"[0-9A-Za-z_-]{11}", s):
        return s
    m = re.search(YOUTUBE_ID_REGEX, s)
    return m.group(1) if m else None


# --- Transcript fetching --- #
def list_available_languages(video_id):
    """Return available transcript languages for a given video."""
    try:
        ytt_api = YouTubeTranscriptApi()
        transcripts = ytt_api.list(video_id)
        return [(t.language_code, t.language) for t in transcripts]
    except Exception:
        return []


def fetch_transcript(video_id, lang_code="en"):
    """Fetch transcript in specific language (default English)."""
    try:
        ytt_api = YouTubeTranscriptApi()
        transcripts = ytt_api.list(video_id)
        transcript = transcripts.find_transcript([lang_code])
        data = transcript.fetch()
        data = data.to_raw_data()
        return " ".join(chunk["text"] for chunk in data)
    except (TranscriptsDisabled, NoTranscriptFound, Exception):
        return None


# --- Chunking --- #
def chunk_text(text, chunk_size=1000, chunk_overlap=200):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_text(text)
    return [Document(page_content=chunk) for chunk in chunks]


# --- Word2Vec Embeddings --- #
def train_word2vec(chunks):
    sentences = [word_tokenize(chunk.page_content.lower()) for chunk in chunks]
    return Word2Vec(sentences, vector_size=100, window=5, min_count=1, workers=4)


def embed_text(text, model):
    tokens = word_tokenize(text.lower())
    token_vecs = [model.wv[word] for word in tokens if word in model.wv]
    return np.mean(token_vecs, axis=0) if token_vecs else np.zeros(model.vector_size)


def build_vector_store(chunks, model):
    return [(chunk.page_content, embed_text(chunk.page_content, model)) for chunk in chunks]


# --- Retrieval --- #
def cosine_similarity(vec1, vec2):
    if np.linalg.norm(vec1) == 0 or np.linalg.norm(vec2) == 0:
        return 0
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))


def retrieve_top_chunks(query, vector_store, model, top_k=3):
    query_vec = embed_text(query, model)
    scores = [(text, cosine_similarity(query_vec, emb)) for text, emb in vector_store]
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    return [text for text, _ in scores[:top_k]]


# --- Prompt Template --- #
def get_prompt_template():
    return PromptTemplate(
        template="""
You are a helpful assistant. Answer ONLY from the provided transcript context. 
If the context is insufficient, just say you don't know.

Context:
{context}

Question: {question}
""",
        input_variables=["context", "question"]
    )
