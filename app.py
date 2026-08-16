import os
import re
import json
from pathlib import Path

import faiss
import numpy as np
from docx import Document
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DOC_PATH = BASE_DIR / "Colour_Theory_KT_Document.docx"
STORAGE = BASE_DIR / "storage"
INDEX_PATH = STORAGE / "index.faiss"
META_PATH = STORAGE / "metadata.json"

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
TOP_K = int(os.getenv("TOP_K", "5"))
CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", "180"))
OVERLAP_WORDS = int(os.getenv("OVERLAP_WORDS", "35"))

app = FastAPI(
    title="Chromatica Colour Theory RAG",
    version="1.0.0",
    description="RAG system grounded in the Colour Theory KT document."
)

model = None
index = None
metadata = []

SYSTEM_PROMPT = """You are the Chromatica Knowledge Assistant.
Answer questions using ONLY the retrieved context from the Colour Theory KT document.
Do not invent project-specific facts.
If the retrieved context is insufficient, say:
"I couldn't find that information in the Colour Theory KT."
Be clear and technically useful.
Cite relevant source sections in the form [Section: ...].
Distinguish documented project behavior from general recommendations.
"""


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def extract_document():
    if not DOC_PATH.exists():
        raise FileNotFoundError(
            f"Knowledge document not found: {DOC_PATH.name}"
        )

    doc = Document(str(DOC_PATH))
    records = []
    current_section = "General"

    for paragraph in doc.paragraphs:
        text = clean(paragraph.text)
        if not text:
            continue

        if paragraph.style and paragraph.style.name.startswith("Heading"):
            current_section = text
        else:
            records.append({
                "section": current_section,
                "text": text,
                "type": "paragraph"
            })

    for table_number, table in enumerate(doc.tables, 1):
        rows = []
        for row in table.rows:
            rows.append(" | ".join(clean(cell.text) for cell in row.cells))
        table_text = "\n".join(rows).strip()

        if table_text:
            records.append({
                "section": current_section,
                "text": table_text,
                "type": f"table_{table_number}"
            })

    return records


def chunk_records(records):
    chunks = []

    for record in records:
        words = record["text"].split()

        if len(words) <= CHUNK_WORDS:
            chunks.append(record.copy())
            continue

        start = 0
        while start < len(words):
            end = min(start + CHUNK_WORDS, len(words))
            chunks.append({
                "section": record["section"],
                "text": " ".join(words[start:end]),
                "type": record["type"]
            })

            if end >= len(words):
                break

            start = max(0, end - OVERLAP_WORDS)

    return chunks


def build_index():
    global model, index, metadata

    STORAGE.mkdir(exist_ok=True)

    # Reuse an existing index if the metadata is available.
    if INDEX_PATH.exists() and META_PATH.exists():
        model = SentenceTransformer(EMBEDDING_MODEL)
        index = faiss.read_index(str(INDEX_PATH))
        metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
        return

    records = extract_document()
    metadata = chunk_records(records)

    model = SentenceTransformer(EMBEDDING_MODEL)

    vectors = model.encode(
        [item["text"] for item in metadata],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False
    ).astype("float32")

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    faiss.write_index(index, str(INDEX_PATH))
    META_PATH.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )


def retrieve(question: str, top_k: int = TOP_K):
    if model is None or index is None:
        build_index()

    query_vector = model.encode(
        [question],
        normalize_embeddings=True,
        convert_to_numpy=True
    ).astype("float32")

    scores, ids = index.search(query_vector, top_k)

    results = []
    for rank, (score, item_id) in enumerate(
        zip(scores[0], ids[0]), start=1
    ):
        if item_id < 0:
            continue

        item = metadata[int(item_id)].copy()
        item["rank"] = rank
        item["score"] = float(score)
        results.append(item)

    return results


def generate_answer(question: str, results: list):
    context = "\n\n---\n\n".join(
        f"[Section: {item['section']} | Rank: {item['rank']}]\n"
        f"{item['text']}"
        for item in results
    )

    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        return (
            "OPENAI_API_KEY is not configured. Retrieval is working, "
            "but an LLM answer cannot be generated yet.\n\n"
            "Relevant KT sections:\n" +
            "\n".join(
                f"- {r['section']} (similarity {r['score']:.3f})"
                for r in results
            )
        )

    client = OpenAI(api_key=api_key)

    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        temperature=0.1,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Retrieved KT context:\n\n"
                    f"{context}\n\n"
                    f"Question: {question}"
                )
            }
        ]
    )

    return response.choices[0].message.content.strip()


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    top_k: int = Field(default=TOP_K, ge=1, le=10)


@app.on_event("startup")
def startup():
    # The model/index are created automatically on first deployment.
    build_index()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "chromatica-rag",
        "document": DOC_PATH.name,
        "chunks": len(metadata),
        "embedding_model": EMBEDDING_MODEL
    }


@app.post("/ask")
def ask(request: AskRequest):
    try:
        results = retrieve(request.question, request.top_k)

        if not results:
            return {
                "answer": "I couldn't find that information in the Colour Theory KT.",
                "sources": []
            }

        answer = generate_answer(request.question, results)

        return {
            "answer": answer,
            "sources": [
                {
                    "rank": r["rank"],
                    "section": r["section"],
                    "score": round(r["score"], 4),
                    "text": r["text"]
                }
                for r in results
            ]
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"RAG request failed: {str(exc)}"
        )


@app.get("/", response_class=HTMLResponse)
def home():
    return """
<!doctype html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Chromatica RAG</title>
<style>
body{font-family:Arial,sans-serif;max-width:900px;margin:40px auto;padding:20px}
textarea{width:100%;min-height:100px;padding:12px;font-size:16px}
button{padding:12px 20px;margin-top:10px;cursor:pointer}
#answer{white-space:pre-wrap;margin-top:25px;padding:20px;background:#f5f5f5;border-radius:10px}
.source{margin-top:12px;padding:12px;border-left:4px solid #555;background:#fafafa}
</style>
</head>
<body>
<h1>🎨 Chromatica Colour Theory RAG</h1>
<p>Ask a question about the Colour Theory Knowledge Transfer document.</p>
<textarea id="q" placeholder="Example: Explain the authentication and authorization process."></textarea>
<br>
<button onclick="ask()">Ask</button>
<div id="answer"></div>
<div id="sources"></div>
<script>
async function ask(){
  const q=document.getElementById('q').value.trim();
  if(!q)return;
  document.getElementById('answer').textContent='Retrieving KT context...';
  document.getElementById('sources').innerHTML='';
  const res=await fetch('/ask',{
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({question:q,top_k:5})
  });
  const data=await res.json();
  if(!res.ok){
    document.getElementById('answer').textContent=data.detail||'Request failed';
    return;
  }
  document.getElementById('answer').textContent=data.answer;
  data.sources.forEach(s=>{
    const d=document.createElement('div');
    d.className='source';
    d.innerHTML='<b>'+s.rank+'. '+s.section+
      '</b> — similarity '+s.score+'<br>'+s.text;
    document.getElementById('sources').appendChild(d);
  });
}
</script>
</body>
</html>
"""


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000"))
    )
