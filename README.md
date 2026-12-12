# AI Document Assistant

PDF upload karein aur us ke baare mein sawal poochein. App sirf PDF ke content se jawab deti hai aur saath mein **source page number** dikhati hai.

> Screenshots yahan add karein: `docs/screenshot-1.png`

## Features

- PDF upload aur validation (size, pages, password, corrupted file)
- Page-wise text extraction (scanned/image-only PDF ki pehchan)
- RAG: chunking, Gemini embeddings, Pinecone semantic search
- Jawab ke saath PDF page citations
- Jawab na milne par saaf message: *"I could not find sufficient information to answer this question from the uploaded document."*
- Follow-up sawal, aur document delete ka button

## Architecture

```mermaid
flowchart LR
    A[PDF upload] --> B[Text extraction]
    B --> C[Chunking]
    C --> D[Gemini embeddings]
    D --> E[(Pinecone)]
    Q[Question] --> F[Question embedding]
    F --> E
    E --> G[Relevant chunks]
    G --> H[Gemini answer]
    H --> I[Answer + page citations]
```

## Tech stack

Python, Streamlit, LangChain text splitters, Google Gemini API (`google-genai`), Pinecone.

## Prerequisites

- Python 3.12
- Gemini API key ([Google AI Studio](https://aistudio.google.com/apikey))
- Pinecone API key ([pinecone.io](https://www.pinecone.io))

## Installation (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env
```

`.env` file mein ye variables bharein (values kabhi GitHub par na dalen):

| Variable | Matlab |
|---|---|
| `GOOGLE_API_KEY` | Gemini API key |
| `PINECONE_API_KEY` | Pinecone API key |
| `PINECONE_INDEX_NAME` | Index ka naam (default: `ai-document-assistant`) |
| `GEMINI_MODEL` | Optional: Gemini model ka naam badalne ke liye |

## Run

```powershell
.venv\Scripts\python -m streamlit run app.py
```

## Tests

```powershell
.venv\Scripts\python -m pytest tests -q
```

Ye unit tests asli API call nahi karte. `test_embeddings.py` aur `test_pinecone.py` asli API use karte hain aur haath se chalane ke liye hain.

## Privacy

Document ka text embeddings aur jawab ke liye **Gemini API** ko bheja jata hai, aur chunks **Pinecone** mein store hote hain. Sirf wahi documents use karein jinhein process karne ki aapko ijazat ho. **Delete document** button Pinecone se vectors hata deta hai.

## Known limitations

- Sirf text wali PDF; scanned PDF (OCR) support nahi
- Ek waqt mein ek PDF, aur ek user (login nahi)
- Limits: 10 MB, 100 pages, 200 chunks, sawal 1000 characters
- Browser tab seedha band karne par vectors Pinecone mein reh jate hain
- Page citations Gemini ke batae hue excerpts par based hain, isliye kabhi ghalat ho sakti hain
- Free tier ke quota khatam ho sakte hain
