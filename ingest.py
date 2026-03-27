import os
import pickle
import numpy as np
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "BAAI/bge-small-en"
DATA_DIR = "data"
INDEX_PATH = "index.faiss"
DOCS_PATH = "docs.pkl"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def load_pdf(path):
    reader = PdfReader(path)
    return "\n".join(p.extract_text() or "" for p in reader.pages)


def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Chunking por palavra, sem cortar no meio de uma palavra."""
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk_words = []
        char_count = 0
        j = i
        while j < len(words) and char_count + len(words[j]) + 1 <= size:
            chunk_words.append(words[j])
            char_count += len(words[j]) + 1
            j += 1
        if not chunk_words:
            chunk_words.append(words[j])
            j += 1
        chunks.append(" ".join(chunk_words))
        # Calcula quantas palavras voltar para o overlap
        overlap_words = []
        overlap_chars = 0
        for w in reversed(chunk_words):
            if overlap_chars + len(w) + 1 > overlap:
                break
            overlap_words.append(w)
            overlap_chars += len(w) + 1
        i = j - len(overlap_words)
    return chunks


def ingest_all_pdfs(data_dir=DATA_DIR):
    """Ingere todos os PDFs do diretorio data/."""
    pdf_files = [f for f in os.listdir(data_dir) if f.lower().endswith(".pdf")]
    if not pdf_files:
        print(f"Nenhum PDF encontrado em {data_dir}/")
        return

    print(f"Encontrados {len(pdf_files)} PDF(s)")
    print("Carregando modelo de embeddings...")
    model = SentenceTransformer(EMBED_MODEL)

    all_docs = []

    for pdf_file in pdf_files:
        pdf_path = os.path.join(data_dir, pdf_file)
        print(f"Lendo {pdf_file}...")
        text = load_pdf(pdf_path)
        chunks = chunk_text(text)
        print(f"  {len(chunks)} chunks criados")

        for i, chunk in enumerate(chunks):
            all_docs.append({
                "text": chunk,
                "source": pdf_file,
                "chunk_id": i,
            })

    if not all_docs:
        print("Nenhum texto extraido dos PDFs.")
        return

    print(f"\nTotal: {len(all_docs)} chunks de {len(pdf_files)} arquivo(s)")

    print("Gerando embeddings...")
    texts = [doc["text"] for doc in all_docs]
    embeddings = model.encode(texts, normalize_embeddings=True)

    print("Criando indice FAISS...")
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(np.array(embeddings).astype("float32"))

    faiss.write_index(index, INDEX_PATH)
    with open(DOCS_PATH, "wb") as f:
        pickle.dump(all_docs, f)

    print(f"Indexacao concluida! Indice salvo em {INDEX_PATH}")


if __name__ == "__main__":
    ingest_all_pdfs()
