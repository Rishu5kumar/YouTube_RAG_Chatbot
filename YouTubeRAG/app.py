import os
import streamlit as st
from dotenv import load_dotenv
from utils import (
    extract_video_id,
    list_available_languages,
    fetch_transcript,
    chunk_text,
    train_word2vec,
    build_vector_store,
    retrieve_top_chunks,
    get_prompt_template
)
from styles import APP_CSS
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace

load_dotenv()
st.set_page_config(page_title="YouTube RAG Chat", layout="wide")
st.title("YouTube RAG Chat — Word2Vec + Cosine Similarity + Gemma")

# --- Sidebar Settings ---
with st.sidebar:
    st.header("Settings")
    chunk_size = st.slider("Chunk size", 300, 2000, 1000, 50)
    chunk_overlap = st.slider("Chunk overlap", 0, 400, 200, 10)
    top_k = st.slider("Top-K retrieval", 1, 10, 4)

# --- Video Input ---
video_input = st.text_input("YouTube URL or Video ID")
build_btn = st.button("Fetch & Build Index")

if build_btn:
    vid = extract_video_id(video_input)
    if not vid:
        st.error("Invalid video ID")
    else:
        with st.spinner("Checking available languages…"):
            langs = list_available_languages(vid)

        if not langs:
            st.error("No transcripts available for this video.")
        else:
            lang_options = {f"{name} ({code})": code for code, name in langs}
            chosen_lang = st.selectbox("Choose transcript language", list(lang_options.keys()))
            lang_code = lang_options[chosen_lang]

            with st.spinner(f"Fetching transcript in {chosen_lang}…"):
                transcript = fetch_transcript(vid, lang_code=lang_code)

            if not transcript:
                st.error("Transcript not available in this language.")
            else:
                chunks = chunk_text(transcript, chunk_size, chunk_overlap)

                with st.spinner("Training Word2Vec model…"):
                    model = train_word2vec(chunks)
                    vector_store = build_vector_store(chunks, model)

                st.session_state["vector_store"] = vector_store
                st.session_state["model"] = model
                st.session_state["video_id"] = vid
                st.session_state["lang"] = chosen_lang

                st.success(f"Transcript ready in {chosen_lang} ✅")

st.divider()

# --- Chat Section ---
if "vector_store" in st.session_state:
    st.subheader(f"Chat with the video ({st.session_state['lang']})")

    query = st.chat_input("Ask a question…")
    if query:
        with st.spinner("Retrieving relevant chunks…"):
            top_chunks = retrieve_top_chunks(query, st.session_state["vector_store"], st.session_state["model"], top_k)
            context_text = "\n\n".join(top_chunks)

        # LLM (Gemma-2)
        llm = HuggingFaceEndpoint(
            repo_id="google/gemma-2-2b-it",
            task="conversational"
        )
        model_chat = ChatHuggingFace(llm=llm)

        prompt = get_prompt_template()
        final_prompt = prompt.invoke({"context": context_text, "question": query})
        answer = model_chat.invoke(final_prompt)

        # --- Display ---
        st.markdown("### Answer")
        st.write(answer.content)

        with st.expander("Show Retrieved Context"):
            for i, chunk in enumerate(top_chunks, 1):
                st.code(chunk, language="text")
