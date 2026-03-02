# Text-to-SQL: Natural Language Query Application

A containerized system that lets users query a sales database using natural language. The application translates questions into SQL using a locally-hosted 7B language model, executes the queries, and returns human-readable answers.

## Architecture

```
┌────────────┐     ┌────────────────┐     ┌──────────────┐
│     UI     │────▶│      API       │────▶│  PostgreSQL   │
│  Streamlit │     │    FastAPI     │     │   Database    │
│  :8501     │     │    :8000       │     │   :5432       │
└────────────┘     │  (orchestrator)│     └──────────────┘
                   │                │
                   │                │────▶┌──────────────┐
                   └────────────────┘     │    Ollama     │
                                          │  (LLM host)  │
                                          │   :11434      │
                                          └──────────────┘
```

| Container | Role | Image |
|-----------|------|-------|
| `db` | PostgreSQL 16 — stores sales data, loaded from CSV on first boot | `postgres:16-alpine` |
| `ollama` | Hosts `qwen2.5-coder:7b` for text-to-SQL and NL answer generation | `ollama/ollama` |
| `api` | FastAPI orchestrator — connects UI to DB and model | Custom (Python 3.12) |
| `ui` | Streamlit frontend — question input, SQL display, results table | Custom (Python 3.12) |

## Quick Start

### Prerequisites

- [Docker](https://docs.docker.com/get-docker/) and [Docker Compose](https://docs.docker.com/compose/install/) (V2)
- **~6 GB free disk space** (for the model download)
- **8 GB+ RAM recommended** (the 7B model runs on CPU if no GPU is available)

### Run

```bash
docker compose up --build
```

That's it. On first startup:

1. PostgreSQL creates the `sales` table and loads `data.csv` (~24,000 rows) — takes a few seconds.
2. The API service waits for Ollama, then pulls `qwen2.5-coder:7b` (~4 GB) — **this takes several minutes on first run** depending on network speed. Progress is logged to stdout.
3. Once the model is ready, the API starts accepting requests.

### Access

| Service | URL |
|---------|-----|
| **UI (Streamlit)** | [http://localhost:8501](http://localhost:8501) |
| **API docs (Swagger)** | [http://localhost:8000/docs](http://localhost:8000/docs) |
| **API health check** | [http://localhost:8000/health](http://localhost:8000/health) |

### Verify it's working

```bash
# Check health
curl http://localhost:8000/health

# Send a query
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the most bought product on Fridays?"}'
```

### Stop

```bash
docker compose down
```

To also delete the database volume and re-download the model:

```bash
docker compose down -v
```

## GPU Acceleration (Optional)

If you have an NVIDIA GPU and [nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) installed, uncomment the `deploy` block in `docker-compose.yml` under the `ollama` service. This significantly speeds up inference (from ~15-30s to ~2-5s per query).

## Project Structure

```
text-to-sql/
├── docker-compose.yml          # Orchestrates all 4 services
├── data.csv                    # Sales dataset (24,212 rows)
├── README.md
├── db/
│   └── init.sql                # Creates table, loads CSV, creates indexes
├── api/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── main.py                 # FastAPI app — endpoints and pipeline
│   ├── database.py             # Async PostgreSQL connection pool
│   ├── ollama_client.py        # Ollama HTTP client (generate, pull, health)
│   ├── prompts.py              # Prompt engineering (schema, few-shot, retry)
│   └── models.py               # Pydantic request/response schemas
└── ui/
    ├── Dockerfile
    ├── requirements.txt
    └── app.py                  # Streamlit frontend
```

## Design Decisions & Trade-offs

### Model choice: `qwen2.5-coder:7b`

- **Why this model:** It's a recent, instruction-tuned code model that handles both SQL generation and natural language summarization well. This allows us to reuse a single model for both the text-to-SQL task and the bonus NL translation task — just by switching the system prompt.
- **Why 7B:** Runs on CPU with 8GB RAM. A 13B+ model would produce better SQL but would be too slow/large for standard hardware and would hurt portability.
- **Quality mitigation:** Since 7B models make more mistakes than larger ones, we compensate with aggressive prompt engineering (see below).

### Prompting strategy (compensating for model size)

1. **Full schema injection:** Every request includes the complete `CREATE TABLE` DDL with column comments and sample values. The model never has to guess column names or types.
2. **Few-shot examples (5 curated pairs):** Hand-picked question→SQL pairs covering aggregation, filtering, grouping, date ranges, and distinct counting. These anchor the model's output format.
3. **Column value hints:** The schema comments list exact string values (e.g., `'Monday'` not `'Mon'`), preventing the #1 failure mode of small models: guessing wrong literals.
4. **Constrained output format:** The system prompt demands SQL-only output. `extract_sql()` strips markdown fences, prefixes, and extra statements as a fallback.
5. **SQL validation:** `sqlparse` checks syntax and blocks dangerous statement types before execution.
6. **Read-only transactions:** All generated SQL runs inside `readonly=True` PostgreSQL transactions — even if the model generates `DROP TABLE`, it will be rejected at the database level.
7. **Retry loop with error feedback:** If SQL execution fails, the error message is fed back to the model with the original question. Up to 2 retries are attempted, which catches most recoverable mistakes (wrong column names, syntax issues).

### Database: PostgreSQL

- Text-to-SQL models are predominantly trained on PostgreSQL syntax — dialect alignment maximizes output quality.
- Runs naturally as a containerized service (unlike SQLite which is file-based).
- The init script uses `SET datestyle = 'MDY'` to parse the CSV's `MM/DD/YYYY` dates directly into `DATE` columns — no staging table needed.

### API: Single FastAPI service

- One Python service orchestrates both DB and model calls. This avoids unnecessary inter-service HTTP hops while maintaining clean separation via modules.
- Async throughout (asyncpg + httpx) — doesn't block on Ollama inference.
- Auto-generated Swagger docs at `/docs` for API transparency.

### UI: Streamlit

- Chosen over Next.js to minimize architectural footprint — the entire stack stays in Python with no Node.js build step.
- Provides clear transparency: shows the generated SQL, retry count, raw results table, and NL answer.

## Scaling Discussion

If this system needed to handle larger datasets and higher traffic:

### Database layer
- **Read replicas:** Add PostgreSQL read replicas behind a connection pooler (PgBouncer) to distribute query load.
- **Partitioning:** Partition the sales table by date range for faster scans on large datasets.
- **Indexing:** The current indexes cover common query patterns. For multi-table schemas, materialized views and composite indexes would help.

### Model layer
- **Horizontal scaling:** Run multiple Ollama instances behind a load balancer. Each instance holds the model in memory and serves requests independently.
- **GPU acceleration:** Move from CPU to GPU inference for 5-10x speedup.
- **Model upgrade:** With better hardware, move to a 13B or 70B model for higher SQL accuracy and fewer retries.
- **Caching:** Cache frequent question→SQL pairs (e.g., Redis) to avoid redundant model calls.

### API layer
- **Multiple workers:** Run multiple Uvicorn workers (or Gunicorn with Uvicorn workers) to handle concurrent requests.
- **Rate limiting:** Add rate limiting to prevent abuse.
- **Queue-based processing:** For high traffic, move model inference to a task queue (Celery/Redis) and return results via polling or WebSocket.

### Frontend
- **CDN + static hosting:** Serve the frontend via a CDN for global distribution.
- **WebSocket streaming:** Stream model responses token-by-token for better perceived latency.

### Multi-table support
- **Dynamic schema injection:** Instead of hardcoding the schema in prompts, query `information_schema` at runtime and inject only relevant tables.
- **Schema summarization:** For very large schemas, use a two-stage approach — first select relevant tables, then generate SQL with only those tables in context.
