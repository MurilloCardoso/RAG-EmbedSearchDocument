import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

EMBED_MODEL = "BAAI/bge-small-en"
LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
INDEX_PATH = "index.faiss"
DOCS_PATH = "docs.pkl"
TOP_K = 3

SYSTEM_PROMPT = (
    "Voce e um assistente que responde perguntas APENAS com base no contexto fornecido. "
    "Se a resposta nao estiver no contexto, diga 'Nao encontrei essa informacao nos documentos.' "
    "Nunca invente informacoes. Cite trechos relevantes quando possivel."
)


def load_resources():
    """Carrega modelo de embeddings, indice FAISS e documentos."""
    print("Carregando modelo de embeddings...")
    embed_model = SentenceTransformer(EMBED_MODEL)

    print("Carregando indice FAISS...")
    index = faiss.read_index(INDEX_PATH)
    with open(DOCS_PATH, "rb") as f:
        docs = pickle.load(f)

    print(f"Indice carregado: {index.ntotal} vetores, {len(docs)} documentos")
    return embed_model, index, docs


def load_llm():
    """Carrega o modelo Qwen para geracao de respostas."""
    print("Carregando LLM (pode demorar na primeira vez)...")
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL,
        torch_dtype="auto",
        device_map="auto",
    )
    print("LLM carregado!")
    return tokenizer, model


def search(query, embed_model, index, docs, top_k=TOP_K):
    """Busca os top_k chunks mais relevantes para a query."""
    query_input = f"Represent this sentence for searching relevant passages: {query}"
    q_emb = embed_model.encode([query_input], normalize_embeddings=True)
    scores, ids = index.search(np.array(q_emb).astype("float32"), top_k)

    results = []
    for score, idx in zip(scores[0], ids[0]):
        if idx == -1:
            continue
        doc = docs[idx]
        results.append({
            "text": doc["text"],
            "source": doc["source"],
            "chunk_id": doc["chunk_id"],
            "score": float(score),
        })
    return results


def build_prompt(query, results):
    """Monta o prompt com contexto para o LLM."""
    context_parts = []
    for i, r in enumerate(results, 1):
        context_parts.append(f"[Trecho {i} | {r['source']}]\n{r['text']}")
    context = "\n\n".join(context_parts)

    user_prompt = f"Contexto:\n{context}\n\nPergunta: {query}"
    return user_prompt


def generate_answer(user_prompt, tokenizer, model):
    """Gera resposta usando o Qwen."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=512,
        temperature=0.3,
        do_sample=True,
        top_p=0.9,
    )
    generated = outputs[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(generated, skip_special_tokens=True)


def main():
    embed_model, index, docs = load_resources()
    tokenizer, llm = load_llm()

    print("\n=== RAG MVP Pronto ===")
    print("Digite 'sair' para encerrar.\n")

    while True:
        query = input("Pergunta: ").strip()
        if not query:
            continue
        if query.lower() == "sair":
            break

        results = search(query, embed_model, index, docs)

        if not results:
            print("Nenhum trecho relevante encontrado.\n")
            continue

        print(f"\n--- {len(results)} trecho(s) encontrado(s) ---")
        for r in results:
            print(f"  [{r['source']} | chunk {r['chunk_id']}] score: {r['score']:.4f}")

        user_prompt = build_prompt(query, results)
        print("\nGerando resposta...")
        answer = generate_answer(user_prompt, tokenizer, llm)

        print(f"\nResposta:\n{answer}\n")


if __name__ == "__main__":
    main()
