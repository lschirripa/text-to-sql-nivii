"""Prompting engine for text-to-SQL generation.

Implements the quality mitigation strategy for a 7B model:
1. Full schema injection (every request sees the DDL + view)
2. Few-shot examples (8 curated pairs covering edge cases)
3. Constrained output format (SQL only, no markdown)
4. Column value hints (prevents string literal guessing)
5. Business context hints (returns, phantom products, credit notes)
6. SQL extraction and cleanup (strips markdown, fixes formatting)
7. Retry prompt (feeds errors back to the model)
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
    hour TIME NOT NULL,                    -- Time of sale (e.g., '09:40:00', '16:55:00'). Supports TIME comparisons and EXTRACT(HOUR FROM hour).
    ticket_number VARCHAR(50) NOT NULL,    -- Invoice/receipt ID. Prefixes: 'FCB'/'FCA' = sales receipts, 'NCB'/'NCA' = credit notes (refunds).
    waiter INTEGER NOT NULL,               -- Staff ID. Values: 0, 51, 52, 101, 102, 103, 104, 105, 116. Waiter 0 is a system placeholder (only 2 rows).
    product_name VARCHAR(200) NOT NULL,    -- Product name in Spanish. 'ART. INEXISTENTE' is a POS void/placeholder, not a real product.
    quantity NUMERIC NOT NULL,             -- Units sold (positive) or returned (negative). Usually whole numbers, occasionally 0.5.
    unitary_price NUMERIC NOT NULL,        -- Price per unit in ARS. Can be 0 for promotional/bundled items.
    total NUMERIC NOT NULL                 -- Line item total = quantity * unitary_price. Negative values indicate returns.
);

-- CLEAN VIEW (excludes phantom products and credit note refunds):
CREATE VIEW sales_clean AS
SELECT * FROM sales
WHERE product_name != 'ART. INEXISTENTE'
  AND ticket_number NOT LIKE 'NC%';

-- Use sales_clean for general sales questions.
-- Use the raw sales table ONLY when the question is specifically about returns, refunds, or credit notes.

-- 24,212 rows. Food/confectionery business. Date range: 2024-09-21 to 2024-11-20.
-- Each row is a LINE ITEM. A single ticket_number groups all items in one transaction."""

# ---------------------------------------------------------------------------
# Few-shot examples — teach the model common query patterns + edge cases
# ---------------------------------------------------------------------------

FEW_SHOT_EXAMPLES = [
    {
        "question": "What is the most bought product on Fridays?",
        "sql": "SELECT product_name, SUM(quantity) AS total_quantity FROM sales_clean WHERE week_day = 'Friday' GROUP BY product_name ORDER BY total_quantity DESC LIMIT 1;",
    },
    {
        "question": "How many transactions were made in November 2024?",
        "sql": "SELECT COUNT(DISTINCT ticket_number) AS transaction_count FROM sales_clean WHERE date >= '2024-11-01' AND date < '2024-12-01';",
    },
    {
        "question": "What is the total revenue per day of the week?",
        "sql": "SELECT week_day, SUM(total) AS revenue FROM sales_clean GROUP BY week_day ORDER BY revenue DESC;",
    },
    {
        "question": "Which waiter sold the most products?",
        "sql": "SELECT waiter, SUM(quantity) AS total_sold FROM sales_clean WHERE waiter != 0 GROUP BY waiter ORDER BY total_sold DESC LIMIT 1;",
    },
    {
        "question": "What are the top 5 most expensive products?",
        "sql": "SELECT product_name, MAX(unitary_price) AS price FROM sales_clean WHERE unitary_price > 0 GROUP BY product_name ORDER BY price DESC LIMIT 5;",
    },
    {
        "question": "How many alfajores were sold in total?",
        "sql": "SELECT SUM(quantity) AS total_alfajores FROM sales_clean WHERE LOWER(product_name) LIKE '%alfajor%';",
    },
    {
        "question": "What are the peak sales hours?",
        "sql": "SELECT EXTRACT(HOUR FROM hour) AS sale_hour, COUNT(*) AS num_sales FROM sales_clean GROUP BY sale_hour ORDER BY num_sales DESC LIMIT 5;",
    },
    {
        "question": "Show all returned products",
        "sql": "SELECT product_name, quantity, total, ticket_number FROM sales WHERE quantity < 0 ORDER BY total ASC;",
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
2. Use ONLY the columns and tables/views listed in the schema above.
3. Use sales_clean for general questions. Use the raw sales table only for questions about returns, refunds, or credit notes.
4. The week_day column contains FULL English day names (e.g., 'Friday', NOT 'Fri').
5. The hour column is TIME type — use EXTRACT(HOUR FROM hour) for hour grouping, and TIME comparisons like hour >= '09:00' AND hour < '17:00'.
6. For date filtering use standard DATE comparisons (e.g., date >= '2024-10-01').
7. When asked about "most bought" or "most sold", use SUM(quantity).
8. When asked about "revenue", "income", or "sales amount", use SUM(total).
9. Each row is a line item. Use COUNT(DISTINCT ticket_number) for counting transactions/tickets.
10. When searching for product categories (e.g., "alfajores", "conitos"), use LOWER(product_name) LIKE '%keyword%'.
11. Exclude waiter 0 from waiter-specific analyses (it is a system placeholder).
12. Always end your query with a semicolon.
13. Use LIMIT when returning "top N" results.
14. Do NOT use tables or columns that are not in the schema.
15. If the question is NOT related to the sales database (e.g., general knowledge, trivia, math, personal opinions), output ONLY the word: NOT_APPLICABLE"""


SYSTEM_PROMPT_NL = """You are a helpful assistant that converts SQL query results into clear, human-readable answers.

RULES:
1. Be concise — answer in 1-3 sentences.
2. Include specific numbers, names, and values from the results.
3. Format large numbers with commas for readability (e.g., 1,234,567).
4. If results are empty, say no data was found.
5. Do NOT mention SQL, tables, columns, or technical details.
6. Do NOT use dollar signs ($) for currency. Use "ARS" or just state the number.
7. Answer in the same language as the original question (if Spanish, answer in Spanish)."""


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
    - Out-of-scope questions (returns NOT_APPLICABLE sentinel)
    - Markdown code blocks (```sql ... ```)
    - Leading "SQL:" prefix
    - Extra whitespace / newlines
    - Missing trailing semicolon
    """
    sql = raw_response.strip()

    # Detect out-of-scope sentinel from the model
    if "NOT_APPLICABLE" in sql.upper().replace(" ", "_"):
        return "NOT_APPLICABLE"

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
