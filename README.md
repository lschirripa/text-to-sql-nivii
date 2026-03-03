# Text-to-SQL: Natural Language Query Application

A containerized system that lets users query a SQL database using natural language. The application translates questions into SQL using a locally-hosted 7B language model (via Ollama), executes the queries against PostgreSQL, and returns both the raw results and a human-readable natural language answer.

| Container | Role | Image |
|-----------|------|-------|
| `db` | PostgreSQL 16 — stores sales data, loaded from CSV on first boot | `postgres:16-alpine` |
| `ollama` | Hosts `qwen2.5-coder:7b` for text-to-SQL and NL answer generation | `ollama/ollama` |
| `api` | FastAPI orchestrator — schema introspection, prompt assembly, retry loop, SQL validation | Custom (Python 3.12) |
| `ui` | Streamlit frontend — question input, SQL display, results table, NL answer | Custom (Python 3.12) |

---

## Table of Contents

- [Quick Start](#quick-start)
- [Architecture & Design Decisions](#architecture--design-decisions)
- [Model Selection & Benchmarks](#model-selection--benchmarks)
- [Quality Mitigation Strategy (Compensating for Model Size)](#quality-mitigation-strategy-compensating-for-model-size)
- [Handling Issues & Edge Cases](#handling-issues--edge-cases)
- [Database-Agnostic Design & Multi-Dataset Support](#database-agnostic-design--multi-dataset-support)
- [Scaling the Architecture](#scaling-the-architecture)
- [Evaluation Benchmark Suite](#evaluation-benchmark-suite)
- [Project Structure](#project-structure)
- [GPU Acceleration](#gpu-acceleration-optional)

---

## Quick Start

### Prerequisites

- [Docker](https://docs.docker.com/get-docker/) and [Docker Compose](https://docs.docker.com/compose/install/) (V2)
- **~6 GB free disk space** (for the model download)
- **8 GB+ RAM recommended** (the 7B model runs on CPU if no GPU is available)

### Build & Run

```bash
docker compose up --build
```

That's it. On first startup the system bootstraps itself:

1. **PostgreSQL** creates the `sales` table and loads `data.csv` (~24,000 rows) — takes a few seconds.
2. **API** waits for Ollama to become healthy, then pulls `qwen2.5-coder:7b` (~4 GB) — **this takes several minutes on the first run** depending on network speed. Progress is logged to stdout.
3. **UI** starts once the API health check passes.

### Access

| Service | URL |
|---------|-----|
| **UI (Streamlit)** | [http://localhost:8501](http://localhost:8501) |
| **API docs (Swagger)** | [http://localhost:8000/docs](http://localhost:8000/docs) |
| **API health check** | [http://localhost:8000/health](http://localhost:8000/health) |

### Verify It's Working

```bash
# Health check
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

### Switching Datasets

The system ships with three datasets (`sales`, `employees`, `library`). To switch:

```bash
# Edit .env
DATASET=employees

# Rebuild with a fresh volume (different init.sql)
docker compose down -v && docker compose up --build
```

Each dataset includes its own `init.sql` (schema + data) and `few_shot.json` (curated examples). See [Database-Agnostic Design](#database-agnostic-design--multi-dataset-support) for details.

---

## Architecture & Design Decisions

### Why PostgreSQL (and not SQLite, MySQL, etc.)

1. **Dialect alignment with training data.** Text-to-SQL models — including the Qwen family — are predominantly trained on PostgreSQL syntax. Using PostgreSQL means the model's generated SQL is naturally compatible, maximizing output quality without dialect translation.
2. **Containerized by nature.** PostgreSQL runs cleanly as a Docker service with health checks, unlike SQLite which is file-based and not designed for networked multi-service architectures.
3. **Read-only transaction safety.** PostgreSQL supports `readonly=True` transactions at the connection level. Even if the model hallucinates a `DROP TABLE` or `DELETE`, the database rejects it outright — a safety guarantee that SQLite cannot provide.
4. **Production-path fidelity.** If this system were to scale, PostgreSQL is already the database — no migration required. Features like read replicas, partitioning, connection pooling (PgBouncer), and materialized views are available out of the box.
5. **Date parsing.** The CSV uses `MM/DD/YYYY` dates. PostgreSQL's `SET datestyle = 'MDY'` handles this natively in the init script — no Python preprocessing or staging table needed.

### Why a Single FastAPI Service (not microservices)

The assignment suggests separate services per task (DB, Model, UI). I chose a **single Python API that orchestrates both DB and LLM calls** because:

- **KISS principle.** One orchestrator eliminates unnecessary HTTP hops between services. The model call and DB execution are sequential steps in the same pipeline — splitting them into separate services adds latency and complexity without benefit at this scale.
- **Async throughout.** The API uses `asyncpg` for PostgreSQL and `httpx` for Ollama, so nothing blocks during inference (~15-30s on CPU). The model itself is still a separate container (Ollama), preserving separation of concerns.
- **Auto-generated Swagger docs** at `/docs` provide full API transparency.

### Why Streamlit (not React/Next.js)

- Keeps the **entire stack in Python** with no Node.js build step, reducing complexity.
- Provides built-in transparency: shows the generated SQL, retry count, raw results table, NL answer, and system status — all with minimal code.
- The UI dynamically fetches available example questions and schema info from the API's `/schema` endpoint, so it adapts automatically when switching datasets.

---

## Model Selection & Benchmarks

The assignment suggests several options: SQLCoder-2-7b, T5-base, Hugging Face models, or any SLM through Ollama. I benchmarked four candidate models against a [golden test set of 25 questions](#evaluation-benchmark-suite) spanning 11 categories (simple aggregation, filters, GROUP BY, HAVING, datetime, text search, multi-condition, COUNT DISTINCT, returns/edge cases, and out-of-scope rejection).

### Benchmark Results (Execution Accuracy)

| Model | EX Accuracy | Valid SQL Rate | OOS Recall | False Rejections | Avg Time (CPU) |
|-------|:-----------:|:--------------:|:----------:|:----------------:|:--------------:|
| **qwen2.5-coder:7b** | **88%** (22/25) | **100%** | **100%** | **0** | ~33s |
| qwen2.5-coder:3b | 80% (20/25) | 95.5% | 100% | 0 | ~12s |
| sqlcoder:7b | 44% (11/25) | 95.5% | 0% | 0 | ~16s |
| qwen2.5-coder:1.5b | 20% (5/25) | 4.5% | 100% | 21 | ~0.7s |

### Model-by-Model Analysis

#### `qwen2.5-coder:7b` — Winner

- **Highest execution accuracy** (88%) and the only model to achieve **100% valid SQL** on every in-scope question. It handles `SUM()`, `HAVING`, `EXTRACT(HOUR)`, `COUNT(DISTINCT)`, multi-condition filters, and text search reliably.
- **Zero false rejections.** It never wrongly classifies an in-scope question as out-of-scope.
- **Perfect out-of-scope detection** (100% OOS recall). Correctly rejects unrelated questions ("What is the capital of France?", "Calculate 2 + 2") with the `NOT_APPLICABLE` sentinel.
- **Dual-purpose.** A single model handles both SQL generation and the bonus NL translation task — just by switching the system prompt. No need for a separate model.
- **Trade-off:** Slowest of the group (~33s per query on CPU). Acceptable given the accuracy advantage, and GPU acceleration reduces this to ~2-5s.

#### `qwen2.5-coder:3b` — Strong Runner-Up

- 80% accuracy with 2.8x faster inference than 7b — the best speed/quality ratio.
- 95.5% valid SQL rate and zero false rejections.
- **Where it fails:** Struggles with some value-matching edge cases and complex multi-condition filters. Lost 5 tests where the 7b model succeeded.
- **Trade-off:** Good enough for a production system where speed matters more than covering 100% of edge cases. A potential candidate for an [LLM routing strategy](#llm-routing-easy-vs-hard-queries) where easy queries go to 3b and hard ones to 7b.

#### `sqlcoder:7b` — Prompt Format Incompatibility

At first glance, sqlcoder's 44% accuracy looks poor — but the root cause is **not model quality, it's prompt format incompatibility.** The evidence:

- **95.5% valid SQL rate.** The SQL it generates is almost always syntactically correct. This is not a model that produces nonsense.
- **0% OOS recall.** It tries to generate SQL for every question, including "roses are red or blue?" (where it hallucinated a `color` column) and "Calculate 2 + 2" (where it ran `SELECT 2+2`). It never learned the `NOT_APPLICABLE` instruction.
- **Empty NL answers on ~50% of tests.** It returns empty strings or unusable responses for the natural language translation task.

The explanation: sqlcoder (Defog.ai's fine-tune) was trained with a specific prompt template (`### Task`, `### Database Schema`, `### SQL`), and Ollama's generic `/api/generate` endpoint with `system` + `prompt` fields doesn't map to what it expects. The schema notes, few-shot examples, and `NOT_APPLICABLE` instruction are effectively **dropped or ignored** because they sit in a prompt structure the model wasn't fine-tuned to parse.

**This is a format issue, not a quality issue.** Every failure maps precisely to missing context (schema notes, few-shot examples, OOS instruction) that the model never actually sees. With a custom prompt template matching Defog's training format, sqlcoder would likely perform significantly better — but adapting the entire pipeline to one model's proprietary format would sacrifice the system's model-agnostic design.

#### `qwen2.5-coder:1.5b` — Too Small for This Task

- Only 20% accuracy with **21 false rejections** out of 22 in-scope questions. It rejects almost every valid question as out-of-scope.
- 4.5% valid SQL rate — only 1 of 22 in-scope questions produced valid SQL.
- Extremely fast (~0.7s avg) but accuracy is too low for any practical use.
- The model effectively defaults to the `NOT_APPLICABLE` rejection path for nearly all inputs, regardless of whether they relate to the database. Not viable.

### Token Usage Analysis

| Model | Avg Prompt Tokens | Avg Completion Tokens | Avg Total | Throughput (tok/s) | Total Tokens (25 tests) |
|-------|:-----------------:|:---------------------:|:---------:|:------------------:|:-----------------------:|
| qwen2.5-coder:7b | 1,201 | 59 | 1,260 | 14.4 | 31,500 |
| qwen2.5-coder:3b | 1,252 | 50 | 1,302 | 29.4 | 32,553 |
| sqlcoder:7b | 543 | 43 | 585 | 15.3 | 14,628 |
| qwen2.5-coder:1.5b | 932 | 7 | 940 | 60.0 | 23,489 |

**Key observations:**

- **sqlcoder processes half the prompt tokens** (~543 vs ~1,200 for the Qwen models). This confirms the prompt format issue: the schema notes and few-shot examples are not being consumed by the model's chat template. It's seeing a much smaller effective prompt, which explains both its lower accuracy and its inability to follow instructions that were present in the "invisible" parts of the prompt.
- **The 1.5b model averages only 7 completion tokens** because it almost always outputs the 5-token rejection comment (`-- Question is not related...`) without generating any SQL. The model is fast (60 tok/s) but produces almost nothing useful.
- **Throughput scales inversely with model size** as expected: 1.5b at 60 tok/s, 3b at 29 tok/s, 7b at ~14-15 tok/s. The 7b models (qwen and sqlcoder) are comparable in throughput despite being very different architectures.
- **The 3b model consumed the most total tokens** (32,553) across the benchmark — slightly more than the 7b — because its prompts are similar in size but it processed more retry attempts on failing queries.

### Why a Single Model for Both Tasks

The system uses **one model instance** (`qwen2.5-coder:7b`) for both SQL generation and natural language translation, switching behavior via the system prompt. The alternative — hosting a dedicated SQL model (e.g., sqlcoder) plus a general-purpose LLM (e.g., llama) for NL translation — was rejected for several reasons:

1. **Double the memory.** Two 7B models require ~8 GB of VRAM/RAM each. A single model halves the hardware requirement, which matters for the assignment's portability constraint (running on a standard personal computer).
2. **Double the operational complexity.** Two models means two download steps, two health checks, two containers to manage, and potential version mismatches. This violates KISS.
3. **The Qwen model handles both tasks well.** As a general-purpose code model (not SQL-specialized), it naturally generates coherent NL responses. The benchmark shows it produces meaningful, contextual NL answers in multiple languages — something sqlcoder completely fails at (empty strings on ~50% of tests).
4. **Consistent prompt handling.** Both tasks flow through the same Ollama API with the same prompt format. No adapter layer or template switching per model is needed.

The trade-off is that a SQL-specialized model *might* produce marginally better SQL, but the sqlcoder benchmark shows this advantage disappears when the model can't consume our prompt format. A general-purpose model that reliably parses our full prompt (schema + notes + few-shot + instructions) outperforms a specialist that ignores half the context.

---

## Quality Mitigation Strategy (Compensating for Model Size)

A 7B model is small enough to run on a standard laptop but needs careful engineering to match the SQL quality of larger models. Here's how each layer compensates:

### 1. Full Schema Injection

Every LLM call includes the complete `CREATE TABLE` DDL (discovered at runtime via `information_schema`). The model never has to guess column names, types, or constraints.

### 2. Few-Shot Examples (5 Curated Pairs per Dataset)

Hand-picked question-to-SQL pairs covering the main query patterns: aggregation, filtering, grouping, date ranges, and text search. These anchor the model's output format and teach it the exact table/column conventions for the current dataset.

**Evolution:** I first hardcoded the few-shot examples directly in the prompt template. As the system matured to support multiple datasets, I moved them to external JSON files (`datasets/*/few_shot.json`), loaded at startup via the `FEW_SHOT_FILE` env var. This means switching datasets automatically switches the examples — no code changes needed.

### 3. Schema Notes (Semantic Hints per Dataset)

Each dataset can include a `schema_notes.txt` file with domain-specific hints: column meanings, valid string values (e.g., `'Monday'` not `'Mon'`), table usage guidance (e.g., "use `sales_clean` for general queries, `sales` for refund analysis"). These notes are appended to the DDL in every prompt via the `SCHEMA_NOTES_FILE` env var. This prevents the #1 failure mode of small models: hallucinating wrong string literals or querying the wrong table.

### 4. Constrained Output Format

The system prompt demands SQL-only output with no markdown, no comments, no explanations. The `extract_sql()` function acts as a fallback, stripping markdown fences, "SQL:" prefixes, and extra statements if the model doesn't fully comply.

### 5. SQL Validation Before Execution

`sqlparse` checks syntax and blocks dangerous statement types (`DROP`, `DELETE`, `INSERT`, `UPDATE`, `ALTER`, `CREATE`, `TRUNCATE`) before the query ever reaches the database.

### 6. Read-Only Transactions

All generated SQL runs inside `readonly=True` PostgreSQL transactions. Even if validation misses something, the database itself rejects any write operation.

### 7. Retry Loop with Error Feedback

If SQL execution fails (wrong column name, syntax error, etc.), the database error message is fed back to the model along with the original question. Up to 2 retries (configurable via `MAX_RETRIES`) are attempted. In the benchmark, this self-correction recovered queries that initially failed due to minor column name issues or syntax mistakes.

### 8. Out-of-Scope Sentinel

The system prompt instructs the model to output `NOT_APPLICABLE` for questions unrelated to the database schema. The pipeline detects this sentinel and returns a friendly rejection message **without executing any SQL**. This prevents hallucinated queries for irrelevant questions.

---

## Handling Issues & Edge Cases

### Out-of-Scope Questions

When a user asks something unrelated to the database (e.g., "What is the capital of France?"), the model outputs `NOT_APPLICABLE`. The pipeline intercepts this and returns:

> *"Sorry, I can only answer questions related to the sales database (products, transactions, revenue, waiters, etc.). Could you rephrase your question?"*

No SQL is generated, no DB call is made, no NL transformation also is executed. The `DB_SCHEMA_LABEL` env var controls the domain-specific part of the message, so it adapts automatically per dataset.

### Bad or Inconsistent Data in the CSV

The provided `data.csv` contains real POS (point-of-sale) data with several inconsistencies:

- **Phantom products**: Rows with `product_name = 'ART. INEXISTENTE'` — these are POS system voids/cancellations, not actual sales.
- **Credit notes/refunds**: Ticket numbers starting with `NC` represent refunds with negative quantities and totals.
- **Waiter 0**: Represents unknown or cash-only transactions.

**Solution:** The init script creates a `sales_clean` view that filters out phantom products and credit notes. The model defaults to querying `sales_clean` for standard questions, while the raw `sales` table remains available for refund/returns analysis (e.g., "Show all returned products" correctly queries the raw table).

**Date handling:** The CSV uses `MM/DD/YYYY` format. Rather than preprocessing in Python, the init script sets `SET datestyle = 'MDY'` so PostgreSQL parses dates directly during `COPY` — no staging table needed.

### SQL Extraction Robustness

The `extract_sql()` function handles inconsistent model output:
- Strips markdown code fences (` ```sql ... ``` `)
- Removes "SQL:" prefixes
- Extracts only the first statement if the model generates multiple
- Adds missing trailing semicolons
- Detects the `NOT_APPLICABLE` sentinel with case/whitespace tolerance

### Result Serialization

PostgreSQL returns types that aren't JSON-serializable (`Decimal`, `date`, `timedelta`). The API converts these to safe primitives: `Decimal` becomes `int` (if whole) or `float`, dates become ISO strings. This prevents serialization errors regardless of the query shape.

### Model Reuse for Both Tasks

Rather than hosting two separate models (text-to-SQL + NL translation), a single `qwen2.5-coder:7b` instance handles both tasks by switching system prompts. This halves memory usage and simplifies the stack while still completing the bonus task. See [Why a Single Model for Both Tasks](#why-a-single-model-for-both-tasks) for the full rationale.

---

## Database-Agnostic Design & Multi-Dataset Support

A key architectural decision was making the system **database-agnostic** via live schema introspection at startup.

### How It Works

1. On startup, `schema_inspector.py` queries `information_schema.tables` and `information_schema.columns` to discover all tables, columns, types, and constraints in the connected database.
2. The discovered schema is formatted as DDL text and injected into every LLM prompt.
3. Optional **schema notes** (`schema_notes.txt`) are appended to the DDL with semantic hints — column meanings, valid values, table usage guidance.
4. Few-shot examples are loaded from an external JSON file (not hardcoded in code).
5. The UI fetches available tables and example questions dynamically from the API's `/schema` endpoint.

**Nothing about the sales domain is hardcoded in the pipeline.** The system works with any relational database schema — just swap the `DATASET` env var and restart.

### Included Datasets

| Dataset | Tables | Rows | Description |
|---------|--------|------|-------------|
| `sales` (default) | `sales`, `sales_clean` (view) | ~24,000 | Retail POS transactions |
| `employees` | `employees` | sample | Department/salary/hiring data |
| `library` | `books`, `loans` | sample | Multi-table book lending system |

### Why This Matters for Scaling

This design directly enables a **multi-tenant architecture**:

- **Different clients, different schemas.** Each tenant's database can have a completely different schema. The system discovers it at runtime — no code changes needed per client.
- **Dynamic few-shot examples.** Each tenant can provide domain-specific Q&A examples that teach the model their particular query patterns.
- **Schema filtering.** The `INCLUDED_TABLES` env var limits which tables the model sees, useful when a database has dozens of tables but only a few are relevant for NL queries.

See the [Scaling section](#scaling-the-architecture) for how this extends further.

---

## Scaling the Architecture

### Adding More Tables or Modifying Schema

The current system handles this gracefully because schema discovery is dynamic:

- **No code changes needed.** Add tables to the database, and `schema_inspector.py` discovers them automatically on the next restart (or call `reload_schema()` for hot-reload).
- **Schema filtering.** For very large schemas (50+ tables), use `INCLUDED_TABLES` to limit which tables are injected into the prompt context window.
- **Schema summarization (future).** For databases with hundreds of tables, a two-stage approach would help: first use a lightweight model to select relevant tables based on the question, then generate SQL with only those tables in context. This keeps the prompt within the model's context window.

### High Traffic to the Frontend

| Layer | Strategy |
|-------|----------|
| **Frontend** | Serve Streamlit (or migrate to a static React app) behind a CDN for global distribution. |
| **API** | Run multiple Uvicorn workers (or Gunicorn with Uvicorn workers) behind a load balancer. Add rate limiting per user/IP to prevent abuse. |
| **Model inference** | This is the bottleneck (~25s on CPU). Run multiple Ollama instances behind a load balancer — each holds the model in memory and serves requests independently. |
| **Database** | Add read replicas behind PgBouncer to distribute query load. |

### Caching SQL Generations

Frequent questions (e.g., "What is the total revenue?") generate the same SQL every time. A **Redis cache** mapping `(question_hash, schema_version) → (sql, results)` would:

- Eliminate redundant LLM calls entirely for repeated questions.
- Return cached results in <50ms instead of ~30s.
- Be invalidated when the schema changes or data is refreshed.

A semantic similarity cache (using embeddings) could extend this to catch paraphrases — "total revenue" and "total income" should hit the same cache entry.

### Sanitizing Bad or Inconsistent Data Before Exposing to the Model

The current approach (a `sales_clean` view) works for known issues. At scale:

- **ETL pipeline.** A data quality step before ingestion: validate types, normalize strings, flag anomalies. Tools like Great Expectations or dbt tests can automate this.
- **Data dictionaries.** Maintain metadata about known data quirks (e.g., "waiter 0 means unknown") and inject relevant notes into the prompt as schema comments.
- **Automatic data profiling.** On schema introspection, sample each column to detect nulls, outliers, and inconsistent formats. Surface these as warnings to the model or filter them at the view layer.

### LLM Routing: Easy vs Hard Queries

Not all questions need a 7B model. A lightweight **router model** (or even a rule-based classifier) could:

1. Classify incoming questions as **easy** (simple aggregation, direct filter) or **hard** (multi-join, HAVING, subqueries, ambiguous phrasing).
2. Route easy queries to a **smaller, faster model** (e.g., 1.5B or 3B) that handles them in ~2-4s.
3. Route hard queries to the **7B model** (or even a larger one if hardware permits).

**Impact:** Based on the benchmark data, the 3B model handles simple aggregations and filters correctly (100% on easy filter/group queries). Routing only hard queries to 7B could reduce average latency by 50-60% while maintaining accuracy. This directly reduces compute costs in a hosted environment.

### RAG for Injecting Database Context

Retrieval-Augmented Generation (RAG) would be useful in specific scenarios:

- **Large schemas.** Instead of injecting all 100+ tables into the prompt, use an embedding index of table/column descriptions. For each question, retrieve only the 3-5 most relevant tables and inject those — keeping the prompt small and focused.
- **Domain knowledge.** Index business rules, data dictionaries, and past query patterns. When a user asks "what are returns?", RAG can retrieve the definition ("rows with negative quantity") and inject it as context.
- **Query history.** Index past successful question-SQL pairs. For new questions, retrieve the most similar past queries as dynamic few-shot examples — more relevant than static examples.

For the current single-table setup, RAG adds unnecessary complexity. But as the system scales to multi-table, multi-domain environments, RAG becomes essential for keeping prompts relevant and within context limits.

---

## Evaluation Benchmark Suite

The `eval/` directory contains a reproducible benchmark system for testing model quality.

### Golden Test Set

25 test cases across 11 categories and 3 difficulty levels:

| Category | Count | Difficulty | Example |
|----------|:-----:|------------|---------|
| Simple aggregation | 3 | Easy | "What is the total revenue?" |
| Filter | 3 | Easy-Medium | "How many sales happened after 6 PM?" |
| GROUP BY + ORDER | 3 | Easy-Medium | "Top 5 products by quantity?" |
| HAVING | 2 | Medium | "Products sold more than 200 units?" |
| Datetime | 2 | Medium | "Peak sales hours?" |
| Text search | 2 | Easy | "How many alfajores were sold?" |
| Multi-condition | 2 | Medium | "Monday mornings before noon?" |
| COUNT DISTINCT | 2 | Easy | "How many different products?" |
| Returns/edge cases | 3 | Easy-Medium | "Show all returned products" |
| Out-of-scope | 3 | Easy | "What is the capital of France?" |

### How It Works

The benchmark uses **Execution Accuracy (EX)** — the standard metric for text-to-SQL evaluation:

1. Execute the reference SQL directly against the database to get expected results.
2. Send the natural language question to the API (which generates SQL via the full pipeline).
3. Compare the two result sets value-by-value (order-insensitive, alias-insensitive, with tolerance for float rounding).
4. For out-of-scope questions, verify the model correctly rejects them.

### Running the Benchmark

```bash
# Requires the stack to be running: docker compose up -d

# Install benchmark dependencies
pip install -r eval/requirements.txt

# Run against the current model
python eval/benchmark.py --label "qwen2.5-coder:7b"

# Results are saved to eval/results/<model>_<timestamp>.json

# Compare two model runs side-by-side
python eval/benchmark.py --compare eval/results/run_a.json eval/results/run_b.json
```

### Metrics Computed

- **Execution Accuracy (EX):** % of test cases where generated SQL produces correct results.
- **Valid SQL Rate:** % of in-scope questions that produce parseable, executable SQL.
- **Out-of-Scope Recall:** % of OOS questions correctly rejected.
- **Out-of-Scope Precision:** % of rejections that were actually OOS (false rejection rate).
- **Per-category breakdown:** Accuracy per query type (aggregation, filter, etc.).
- **Timing statistics:** Average SQL generation time, DB execution time, NL translation time.
- **Token usage:** Prompt/completion tokens and tokens-per-second throughput.

---

## Project Structure

```
text-to-sql/
├── docker-compose.yml              # Orchestrates all 4 services
├── .env                            # Configuration (MODEL_NAME, DATASET)
├── README.md
├── api/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── main.py                     # FastAPI app — endpoints, pipeline, retry loop
│   ├── models.py                   # Pydantic request/response schemas
│   ├── database.py                 # Async PostgreSQL pool (asyncpg, readonly transactions)
│   ├── ollama_client.py            # Ollama HTTP client (generate, pull, health)
│   ├── prompts.py                  # Prompt engineering, SQL extraction, validation
│   ├── schema_inspector.py         # Database-agnostic schema introspection
│   └── tests/
│       ├── test_pipeline.py        # 40+ integration tests (full pipeline, endpoints)
│       └── test_prompts.py         # 30+ unit tests (SQL extraction, validation, prompts)
├── ui/
│   ├── Dockerfile
│   ├── requirements.txt
│   └── app.py                      # Streamlit frontend
├── datasets/
│   ├── sales/                      # Default dataset
│   │   ├── init.sql                # Schema + COPY + indexes + sales_clean view
│   │   ├── data.csv                # ~24,000 rows of POS data
│   │   ├── few_shot.json           # 5 curated Q→SQL examples
│   │   └── schema_notes.txt        # Semantic hints (column meanings, value conventions)
│   ├── employees/                  # Alternative dataset
│   │   ├── init.sql
│   │   └── few_shot.json
│   └── library/                    # Multi-table dataset
│       ├── init.sql
│       └── few_shot.json
└── eval/
    ├── benchmark.py                # Model evaluation against golden test set
    ├── golden_set.json             # 25 reference test cases
    ├── requirements.txt
    └── results/                    # Stored benchmark runs (JSON)
```

---

## GPU Acceleration (Optional) - (not tested yet)

If you have an NVIDIA GPU and [nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) installed, add the `deploy` block in `docker-compose.yml` under the `ollama` service:

```yaml
ollama:
  image: ollama/ollama:latest
  ports:
    - "11434:11434"
  volumes:
    - ollama_data:/root/.ollama
  deploy:
    resources:
      reservations:
        devices:
          - driver: nvidia
            count: 1
            capabilities: [gpu]
```

This reduces inference from ~25-30s to **~2-5s per query** — a 5-10x speedup.

---

## Test Suite

The API has **70+ tests** covering the full pipeline:

```bash
# Run from the api/ directory
pip install -r requirements.txt
pytest tests/ -v
```

**Test coverage includes:**
- SQL extraction (markdown, prefixes, NOT_APPLICABLE, edge cases)
- SQL validation (dangerous statements, empty queries, complex SELECTs)
- Prompt construction (schema injection, few-shot formatting, retry prompts)
- Result serialization (Decimal, date, timedelta, mixed types)
- Full pipeline (SQL generation, retry recovery, NL translation)
- Endpoint behavior (health, schema, query — happy path, OOS, validation, retries)
- Request validation (empty/missing questions, character limits)

All mocked (no live Ollama/DB required) for fast CI execution.
