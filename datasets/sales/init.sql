-- =============================================================
-- Database initialization: create the sales table and load CSV
-- =============================================================

-- Set datestyle so PostgreSQL correctly parses MM/DD/YYYY dates
SET datestyle = 'MDY';

-- Create the sales table with proper types
CREATE TABLE IF NOT EXISTS sales (
    id SERIAL PRIMARY KEY,
    date DATE NOT NULL,
    week_day VARCHAR(20) NOT NULL,
    hour TIME NOT NULL,
    ticket_number VARCHAR(50) NOT NULL,
    waiter INTEGER NOT NULL,
    product_name VARCHAR(200) NOT NULL,
    quantity NUMERIC NOT NULL,
    unitary_price NUMERIC NOT NULL,
    total NUMERIC NOT NULL
);

-- Load CSV data directly
-- PostgreSQL parses "9:40" as TIME '09:40:00' and datestyle handles MM/DD/YYYY
COPY sales(date, week_day, hour, ticket_number, waiter, product_name, quantity, unitary_price, total)
FROM '/data/data.csv'
WITH (FORMAT csv, HEADER true);

-- Clean view: excludes phantom products (POS voids) and credit notes (refunds)
-- Use this for general sales queries; use the raw 'sales' table for refund analysis
CREATE OR REPLACE VIEW sales_clean AS
SELECT *
FROM sales
WHERE product_name != 'ART. INEXISTENTE'
  AND ticket_number NOT LIKE 'NC%';

-- Create indexes for common query patterns
CREATE INDEX IF NOT EXISTS idx_sales_date ON sales(date);
CREATE INDEX IF NOT EXISTS idx_sales_week_day ON sales(week_day);
CREATE INDEX IF NOT EXISTS idx_sales_product ON sales(product_name);
CREATE INDEX IF NOT EXISTS idx_sales_waiter ON sales(waiter);
CREATE INDEX IF NOT EXISTS idx_sales_ticket ON sales(ticket_number);
CREATE INDEX IF NOT EXISTS idx_sales_hour ON sales(hour);
