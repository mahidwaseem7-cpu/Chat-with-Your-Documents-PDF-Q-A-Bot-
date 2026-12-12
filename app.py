import logging

import streamlit as st

from rag.chain import NO_ANSWER, answer_question
from rag.chunking import document_id, make_chunks
from rag.pdf_loader import extract_pages, validate_pdf
from rag.vector_store import delete_document, store_chunks

MAX_CHUNKS = 200  # quota aur cost control
MAX_QUESTION_CHARS = 1000

st.set_page_config(page_title="AI Document Assistant", page_icon="📄")

if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("📄 AI Document Assistant")
st.write("PDF upload karein aur us ke baare mein sawal poochein.")


def process_document(name: str, data: bytes) -> dict:
    """Validation -> extraction -> chunking -> Pinecone."""
    page_count = validate_pdf(name, data)
    pages = extract_pages(data)
    doc_id = document_id(data)
    chunks = make_chunks(pages, doc_id)
    if len(chunks) > MAX_CHUNKS:
        raise ValueError("Document mein text bohat zyada hai. Chhoti PDF upload karein.")
    return {
        "doc_id": doc_id,
        "index": store_chunks(chunks),
        "info": f"{name} ({page_count} pages, {len(chunks)} chunks)",
        "empty_pages": page_count - len(pages),
    }


def remove_document() -> bool:
    """Current document Pinecone se delete karta hai aur chat saaf karta hai."""
    old = st.session_state.get("document")
    if old:
        try:
            delete_document(old["index"], old["doc_id"])
        except Exception as error:
            st.error(f"Delete fail hua: {type(error).__name__}")
            return False
    st.session_state.document = None
    st.session_state.file_id = None
    st.session_state.messages = []
    return True


st.session_state.setdefault("uploader_key", 0)
document = None
with st.sidebar:
    st.header("Document")
    consent = st.checkbox(
        "Mujhe maloom hai ke document ka text Gemini aur Pinecone ko bheja jayega."
    )
    # Key badalne se uploader khali ho jata hai
    uploaded_file = st.file_uploader(
        "PDF upload karein", type=["pdf"], key=f"pdf_{st.session_state.uploader_key}",
        disabled=not consent,
    )

    if uploaded_file:
        # Nayi file par purani chat aur document saaf karein
        if st.session_state.get("file_id") != uploaded_file.file_id:
            if not remove_document():
                st.stop()
            st.session_state.file_id = uploaded_file.file_id
        # Har rerun par dobara processing na ho
        if st.session_state.get("document") is None:
            try:
                with st.spinner("PDF process ho rahi hai..."):
                    st.session_state.document = process_document(
                        uploaded_file.name, uploaded_file.getvalue()
                    )
            except ValueError as error:
                st.error(str(error))
            except Exception as error:
                # Sirf error type log karein, document ka text ya keys nahi
                logging.error("Processing failed: %s", type(error).__name__)
                st.error(f"Processing fail hui: {type(error).__name__}")
        document = st.session_state.get("document")
        if document:
            st.success(f"Ready: {document['info']}")
            if document["empty_pages"]:
                st.warning(f"{document['empty_pages']} page(s) mein text nahi mila.")
    else:
        remove_document()  # user ne file hata di
        st.info("Abhi koi PDF upload nahi hui.")

    if st.button("Clear chat"):
        st.session_state.messages = []

    if document and st.button("Delete document"):
        if remove_document():
            st.session_state.uploader_key += 1
            st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Apna sawal likhein...", disabled=document is None,
                         max_chars=MAX_QUESTION_CHARS)

if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        matches = []
        try:
            with st.spinner("Jawab tayyar ho raha hai..."):
                result = answer_question(
                    document["index"], question, document["doc_id"],
                    history=st.session_state.messages,
                )
            answer, matches = result["answer"], result["matches"]
            if result["pages"]:
                pages = ", ".join(str(page) for page in result["pages"])
                answer += f"\n\n*Source: PDF Page {pages}*"
            elif matches and answer != NO_ANSWER:
                answer += "\n\n*Source page confirm nahi ho saka.*"
        except ValueError as error:
            answer = str(error)
        except Exception as error:
            logging.error("Answer failed: %s", type(error).__name__)
            answer = f"Jawab nahi ban saka: {type(error).__name__}"
        st.markdown(answer)
        if matches:
            with st.expander("Retrieved passages (debug)"):
                for m in matches:
                    st.caption(f"PDF Page {m['page']} | score {m['score']:.3f}")
                    st.text(m["text"][:400])
    st.session_state.messages += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]
