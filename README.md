# 🔬 Research Agent API

An autonomous **RAG-based research agent** built with FastAPI. Given a natural-language query, it searches the web, scrapes relevant pages, embeds and indexes content using FAISS, retrieves the most relevant passages, and generates a grounded answer via Groq LLM.

## 🏗️ Architecture

```
Client → FastAPI → Orchestrator
                     ↓
        ┌──────── Search Layer ────────┐
        ↓                              ↓
   URL List                    Metadata (titles)
        ↓
   Scraper Layer (clean text)
        ↓
   Chunking Layer
        ↓
   Embedding Layer (all-MiniLM-L6-v2)
        ↓
   Vector Store (FAISS)
        ↓
   Retriever (Top-K relevant chunks)
        ↓
   LLM Layer (Groq - RAG prompt)
        ↓
   Post-Processor (JSON + sources + confidence)
        ↓
   API Response
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
python -m venv venv
.\venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

### 2. Set Your API Key

Create a `.env` file:
```
GROQ_API_KEY=your_groq_api_key_here
```

### 3. Run the Server

```bash
python main.py
```

The API will be available at `http://localhost:8000`.

### 4. Try It Out

```bash
curl -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the latest advances in quantum computing?"}'
```

Or open the interactive docs at `http://localhost:8000/docs`.

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET`  | `/health` | Health check |
| `POST` | `/research` | Execute research pipeline |

### Request Schema

```json
{
  "query": "Your research question",
  "num_sources": 8,
  "top_k": 5
}
```

### Response Schema

```json
{
  "query": "Your research question",
  "summary": "LLM-generated research answer...",
  "sources": [
    {
      "url": "https://example.com/article",
      "title": "Article Title",
      "relevant_chunk": "The relevant text passage..."
    }
  ],
  "confidence": "high",
  "total_chunks_analyzed": 42,
  "processing_time_seconds": 12.5
}
```

## 🛠️ Tech Stack

- **FastAPI** — async API framework
- **DuckDuckGo Search** — web search (no API key)
- **BeautifulSoup + httpx** — async web scraping
- **sentence-transformers** — text embeddings (all-MiniLM-L6-v2)
- **FAISS** — vector similarity search
- **Groq** — LLM inference (llama-3.3-70b-versatile)

## ⚙️ Configuration

All tunable parameters are in `config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `SEARCH_RESULTS_COUNT` | 8 | URLs to fetch per query |
| `CHUNK_SIZE` | 1600 | Chunk size in characters |
| `CHUNK_OVERLAP` | 200 | Overlap between chunks |
| `TOP_K` | 5 | Chunks to retrieve |
| `LLM_MODEL` | llama-3.3-70b-versatile | Groq model |
| `LLM_TEMPERATURE` | 0.1 | Generation temperature |
| `MIN_SIMILARITY_THRESHOLD` | 0.25 | Minimum cosine similarity |
