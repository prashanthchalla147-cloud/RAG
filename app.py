import streamlit as st
from pathlib import Path
from typing import List

from config import DATA_DIR
from ingest import ingest as run_ingest
from rag import answer_question, build_context
from vector_store import get_collection, get_source_list


st.set_page_config(page_title="RAG SEARCH", page_icon=str(Path("assets/KPIP.png")), layout="wide")
st.image("assets/KPIP.png", width=175)
##st.title("RAG SEARCH")
st.caption("Ollama 3.2 local LLM with RAG")

collection = get_collection()
st.sidebar.metric("Indexed chunks", collection.count())
sources = get_source_list()
source_filter = None
if sources:
    selected_source = st.sidebar.selectbox(
        "Filter by source",
        ["All sources"] + sources,
        index=0,
    )
    source_filter = None if selected_source == "All sources" else selected_source

st.sidebar.markdown("### Upload & index documents")
with st.sidebar.expander("Upload documents and rebuild index", expanded=True):
    uploaded_files = st.file_uploader(
        "Upload PDF, TXT, MD or DOCX files",
        type=["pdf", "txt", "md", "docx"],
        accept_multiple_files=True,
    )

    if st.button("Upload files and run ingest"):
        if not uploaded_files:
            st.warning("Please select files to upload before running ingest.")
        else:
            saved_paths: List[Path] = []
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            for uploaded_file in uploaded_files:
                destination = DATA_DIR / uploaded_file.name
                destination.write_bytes(uploaded_file.read())
                saved_paths.append(destination)

            with st.spinner("Saving files and ingesting documents..."):
                run_ingest(reset=True)

            st.success(f"Saved {len(saved_paths)} file(s) to {DATA_DIR} and rebuilt the index.")
            st.rerun()

    if st.button("Rebuild index from existing data folder"):
        with st.spinner("Rebuilding index from existing documents..."):
            run_ingest(reset=True)
        st.success("Rebuild complete.")
        st.rerun()

st.sidebar.info("Upload docs in the sidebar, then run ingest to index them for question answering.")

question = st.chat_input("Ask a question about your documents")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating an answer..."):
            try:
                answer, matches = answer_question(question, source_filter)
                st.markdown(answer)
                # generate and show a concise two-line explanation
                try:
                    # import lazily to avoid import-time circular errors
                    from rag import explain_answer_with_ollama

                    context = build_context(matches)
                    explanation = explain_answer_with_ollama(answer, context)
                    st.markdown(f"**Concise explanation:**  \n{explanation}")
                except Exception:
                    # non-fatal: show nothing if explanation generation fails
                    pass

                if matches:
                    with st.expander("Retrieved context"):
                        for index, match in enumerate(matches, start=1):
                            metadata = match["metadata"]
                            st.markdown(
                                f"**{index}. {metadata.get('source', 'unknown')} — "
                                f"chunk {metadata.get('chunk', '?')}**"
                            )
                            st.caption(f"Cosine distance: {match['distance']:.4f}")
                            st.write(match["text"])
                            st.divider()
            except Exception as exc:
                answer = f"Error: {exc}"
                st.error(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
