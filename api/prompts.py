"""Prompting engine for text-to-SQL generation.

Implements the quality mitigation strategy for a 7B model:
1. Full schema injection (every request sees the DDL)
2. Few-shot examples (curated question-SQL pairs)
3. Constrained output format (SQL only, no markdown)
4. Column value hints (prevents string literal guessing)
5. SQL extraction and cleanup (strips markdown, fixes formatting)
6. Retry prompt (feeds errors back to the model)
"""

import re
import sqlparse

# ---------------------------------------------------------------------------
# Schema definition — injected into every text-to-SQL prompt
# ---------------------------------------------------------------------------

TABLE_SCHEMA = """CREATE TABLE sales (
    id SERIAL PRIMARY KEY,
    date DATE NOT NULL,                    -- Transaction date (e.g., '2024-10-04')
    week_day VARCHAR(20) NOT NULL,         -- Full English day name: 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'
    hour VARCHAR(10) NOT NULL,             -- Time of sale as string (e.g., '9:40', '16:55', '14:00')
    ticket_number VARCHAR(50) NOT NULL,    -- Invoice/receipt ID (e.g., 'FCB 0003-000024735'). Multiple rows can share a ticket_number.
    waiter INTEGER NOT NULL,               -- Staff ID. Known values: 0, 51, 52, 101, 102, 103, 104, 105, 116
    product_name VARCHAR(200) NOT NULL,    -- Product name in Spanish (e.g., 'Alfajor 70 cacao x un', 'Conito choc caja x12un')
    quantity NUMERIC NOT NULL,             -- Number of units sold in this line item (usually whole numbers, occasionally fractional like 0.5)
    unitary_price NUMERIC NOT NULL,        -- Price per unit in ARS (Argentine Pesos)
    total NUMERIC NOT NULL                 -- Line item total = quantity * unitary_price (in ARS)
);

-- The table contains 24,212 rows of sales transactions from a food/confectionery business.
-- Each row is a LINE ITEM within a sale. A single ticket_number groups all items from one transaction.
-- Date range: October 2024 through November 2024 (and possibly beyond)."""

# ---------------------------------------------------------------------------
# Few-shot examples — teach the model common query patterns
# ---------------------------------------------------------------------------

FEW_SHOT_EXAMPLES = [
    {
        "question": "What is the most bought product on Fridays?",
        "sql": "SELECT product_name, SUM(quantity) AS total_quantity FROM sales WHERE week_day = 'Friday' GROUP BY product_name ORDER BY total_quantity DESC LIMIT 1;",
    },
    {
        "question": "How many transactions were made in November 2024?",
        "sql": "SELECT COUNT(DISTINCT ticket_number) AS transaction_count FROM sales WHERE date >= '2024-11-01' AND date < '2024-12-01';",
    },
    {
        "question": "What is the total revenue per day of the week?",
        "sql": "SELECT week_day, SUM(total) AS revenue FROM sales GROUP BY week_day ORDER BY revenue DESC;",
    },
    {
        "question": "Which waiter sold the most products?",
        "sql": "SELECT waiter, SUM(quantity) AS total_sold FROM sales GROUP BY waiter ORDER BY total_sold DESC LIMIT 1;",
    },
    {
        "question": "What are the top 5 most expensive products?",
        "sql": "SELECT DISTINCT product_name, unitary_price FROM sales ORDER BY unitary_price DESC LIMIT 5;",
    },
]

# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_SQL = """You are a PostgreSQL SQL expert. Given a natural language question, generate a SQL query to answer it.

DATABASE SCHEMA:
{schema}

RULES:
1. Output ONLY the SQL query. No explanations, no markdown, no code blocks, no comments.
2. Use ONLY the columns listed in the schema above.
3. The week_day column contains FULL English day names (e.g., 'Friday', NOT 'Fri').
4. For date filtering use standard DATE comparisons (e.g., date >= '2024-10-01').
5. When asked about "most bought" or "most sold", use SUM(quantity).
6. When asked about "revenue", "income", or "sales amount", use SUM(total).
7. Each row is a line item. Use COUNT(DISTINCT ticket_number) for counting transactions/tickets.
8. Always end your query with a semicolon.
9. Use LIMIT when returning "top N" results.
10. Do NOT use tables or columns that are not in the schema."""


SYSTEM_PROMPT_NL = """You are a helpful assistant that converts SQL query results into clear, human-readable answers.

RULES:
1. Be concise — answer in 1-3 sentences.
2. Include specific numbers, names, and values from the results.
3. Format large numbers with commas for readability (e.g., 1,234,567).
4. If results are empty, say no data was found.
5. Do NOT mention SQL, tables, columns, or technical details.
6. Answer in the same language as the original question (if Spanish, answer in Spanish)."""


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------


def build_text_to_sql_prompt(question: str) -> tuple[str, str]:
    """Build the system + user prompts for text-to-SQL generation.

    Returns:
        (system_prompt, user_prompt) tuple
    """
    system = SYSTEM_PROMPT_SQL.format(schema=TABLE_SCHEMA)

    # Format few-shot examples
    examples = "\n\n".join(
        f"Question: {ex['question']}\nSQL: {ex['sql']}" for ex in FEW_SHOT_EXAMPLES
    )

    user_prompt = f"""{examples}

Question: {question}
SQL:"""

    return system, user_prompt


def build_nl_translation_prompt(
    question: str, sql: str, results: list[dict]
) -> tuple[str, str]:
    """Build prompt for translating SQL results to natural language.

    Returns:
        (system_prompt, user_prompt) tuple
    """
    if not results:
        results_text = "No results found."
    else:
        # Limit results shown to the model to avoid exceeding context
        display = results[:20]
        results_text = str(display)
        if len(results) > 20:
            results_text += f"\n... and {len(results) - 20} more rows."

    user_prompt = f"""Original question: {question}

SQL query executed:
{sql}

Query results:
{results_text}

Provide a clear, natural language answer to the original question based on these results."""

    return SYSTEM_PROMPT_NL, user_prompt


def build_retry_prompt(
    question: str, failed_sql: str, error: str
) -> tuple[str, str]:
    """Build a retry prompt when generated SQL fails execution.

    Returns:
        (system_prompt, user_prompt) tuple
    """
    system = SYSTEM_PROMPT_SQL.format(schema=TABLE_SCHEMA)

    user_prompt = f"""The following SQL query was generated for the question but failed:

Question: {question}
Failed SQL: {failed_sql}
Error: {error}

Generate a corrected SQL query. Output ONLY the SQL query.
SQL:"""

    return system, user_prompt


# ---------------------------------------------------------------------------
# SQL extraction and validation
# ---------------------------------------------------------------------------


def extract_sql(raw_response: str) -> str:
    """Extract and clean a SQL query from the model's raw response.

    Handles common model output issues:
    - Markdown code blocks (```sql ... ```)
    - Leading "SQL:" prefix
    - Extra whitespace / newlines
    - Missing trailing semicolon
    """
    sql = raw_response.strip()

    # Remove markdown code fences
    sql = re.sub(r"^```(?:sql)?\s*", "", sql)
    sql = re.sub(r"\s*```$", "", sql)
    sql = sql.strip()

    # Remove leading "SQL:" prefix (case-insensitive)
    sql = re.sub(r"^(?:SQL|sql)\s*:\s*", "", sql)
    sql = sql.strip()

    # Take only the first SQL statement if multiple were generated
    parsed = sqlparse.parse(sql)
    if parsed:
        sql = str(parsed[0]).strip()

    # Ensure trailing semicolon
    if sql and not sql.endswith(";"):
        sql += ";"

    return sql


def validate_sql(sql: str) -> tuple[bool, str]:
    """Basic SQL validation before execution.

    Returns:
        (is_valid, error_message) tuple
    """
    if not sql or sql == ";":
        return False, "Empty SQL query"

    # Check it parses
    parsed = sqlparse.parse(sql)
    if not parsed:
        return False, "Could not parse SQL"

    # Block dangerous statements (extra safety on top of read-only transaction)
    first_token = parsed[0].get_type()
    if first_token in ("DROP", "DELETE", "INSERT", "UPDATE", "ALTER", "CREATE", "TRUNCATE"):
        return False, f"Blocked dangerous SQL statement type: {first_token}"

    return True, ""
