"""
Estrutura de um documento no pipeline RAG.

Cada chunk e armazenado como um dicionario com:
  - text:     conteudo textual do chunk
  - source:   nome do arquivo PDF de origem
  - chunk_id: indice sequencial do chunk dentro do PDF

Exemplo:
    {
        "text": "O contrato estabelece que...",
        "source": "contrato_2024.pdf",
        "chunk_id": 0,
    }

Essa estrutura e usada em:
  - ingest.py: cria os docs e salva em docs.pkl
  - query.py:  carrega docs.pkl e usa para montar contexto
"""
