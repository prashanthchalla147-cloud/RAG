from typing import Dict, List, Tuple

import requests

from config import OLLAMA_BASE_URL, OLLAMA_MODEL, TOP_K
from vector_store import query_documents


SYSTEM_PROMPT = """You are a retrieval-augmented assistant.
Answer only from the supplied context.
If the answer is not present in the context, say:
"I could not find that information in the indexed documents."
Do not invent details.
Cite supporting sources in the form [Source: filename, chunk N].
"""


def build_context(matches: List[Dict]) -> str:
    sections = []
    for match in matches:
        metadata = match["metadata"]
        source = metadata.get("source", "unknown")
        chunk = metadata.get("chunk", "?")
        sections.append(
            f"[Source: {source}, chunk {chunk}]\n{match['text']}"
        )
    return "\n\n---\n\n".join(sections)


def ask_ollama(question: str, context: str) -> str:
    payload = {
        "model": OLLAMA_MODEL,
        "stream": False,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"CONTEXT:\n{context}\n\nQUESTION:\n{question}",
            },
        ],
        "options": {
            "temperature": 0.1,
            "num_ctx": 4096,
        },
    }

    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json=payload,
            timeout=300,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            "Could not contact Ollama. Ensure Ollama is running and "
            f"the model '{OLLAMA_MODEL}' is installed."
        ) from exc

    data = response.json()
    return data["message"]["content"].strip()


def explain_answer_with_ollama(answer: str, context: str) -> str:
    """Request a concise two-line explanation for an answer from Ollama."""
    payload = {
        "model": OLLAMA_MODEL,
        "stream": False,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a concise explainer. Using ONLY the provided context, "
                    "write exactly two short sentences that explain or summarize the answer. "
                    "Do not add information not present in the context."
                ),
            },
            {
                "role": "user",
                "content": f"CONTEXT:\n{context}\n\nANSWER:\n{answer}\n\nINSTRUCTION:\nProvide exactly two short sentences as the explanation.",
            },
        ],
        "options": {"temperature": 0.0, "num_ctx": 4096},
    }

    try:
        response = requests.post(f"{OLLAMA_BASE_URL}/api/chat", json=payload, timeout=120)
        response.raise_for_status()
    except requests.RequestException as exc:
        return "Could not generate explanation (Ollama unreachable)."

    data = response.json()
    return data["message"]["content"].strip()


def answer_question(question: str, source_filter: str | None = None) -> Tuple[str, List[Dict]]:
    matches = query_documents(question, TOP_K, source_filter)
    if not matches:
        return (
            "No relevant documents were found. Try a broader question or select a different source.",
            [],
        )

    context = build_context(matches)
    answer = ask_ollama(question, context)
    return answer, matches


if __name__ == "__main__":
    print("Local Llama RAG. Type 'exit' to stop.")
    while True:
        user_question = input("\nQuestion: ").strip()
        if user_question.lower() in {"exit", "quit"}:
            break
        if not user_question:
            continue

        try:
            response, sources = answer_question(user_question)
            print(f"\nAnswer:\n{response}")
            # build context from retrieved sources and request a concise two-line explanation
            context = build_context(sources)
            explanation = explain_answer_with_ollama(response, context)
            print(f"\nExplanation:\n{explanation}")
            print("\nRetrieved sources:")
            for source in sources:
                meta = source["metadata"]
                print(
                    f"- {meta.get('source')} | chunk {meta.get('chunk')} "
                    f"| distance {source['distance']:.4f}"
                )
        except Exception as exc:
            print(f"\nError: {exc}")
