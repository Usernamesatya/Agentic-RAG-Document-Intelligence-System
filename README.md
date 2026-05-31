# Agentic RAG Document Intelligence System

## Architecture Overview

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────────┐
│              Orchestrator Agent (LangGraph)          │
│  ┌──────────┐  ┌──────────┐  ┌──────────────────┐  │
│  │  Router  │  │Retriever │  │  Answer Generator│  │
│  │  Agent   │  │  Agent   │  │      Agent       │  │
│  └──────────┘  └──────────┘  └──────────────────┘  │
└─────────────────────────────────────────────────────┘
         │              │
         ▼              ▼
   ┌──────────┐   ┌──────────────────┐
   │OCR+Parse │   │  Vector DB Layer │
   │ Pipeline │   │  FAISS | ChromaDB│
   └──────────┘   └──────────────────┘
                         │
                         ▼
                  ┌──────────────┐
                  │ HuggingFace  │
                  │     LLM      │
                  └──────────────┘
```

## Project Structure
```
agentic_rag/
├── src/
│   ├── agents/          # LangGraph agents
│   ├── pipeline/        # RAG pipeline
│   ├── vectordb/        # FAISS + ChromaDB
│   ├── ocr/             # Document OCR + parsing
│   ├── llm/             # HuggingFace LLM wrapper
│   ├── monitoring/      # Logging + observability
│   └── utils/           # Config, helpers
├── tests/               # Unit + integration tests
├── docker/              # Dockerfiles
├── azure/               # Azure deployment configs
├── ci_cd/               # GitHub Actions
└── docs/                # Architecture diagrams
```

## Quick Start
```bash
# 1. Clone and setup
git clone <repo>
cd agentic_rag
pip install -r requirements.txt

# 2. Set env variables
cp .env.example .env

# 3. Run locally
python src/main.py

# 4. Run with Docker
docker-compose up --build

# 5. Run tests
pytest tests/ -v
```
