-- =============================================================
-- Database initialization: employees dataset
-- =============================================================

CREATE TABLE IF NOT EXISTS employees (
    id SERIAL PRIMARY KEY,
    first_name VARCHAR(100) NOT NULL,
    last_name VARCHAR(100) NOT NULL,
    department VARCHAR(100) NOT NULL,
    position VARCHAR(100) NOT NULL,
    salary NUMERIC NOT NULL,
    hire_date DATE NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT true
);

COPY employees(first_name, last_name, department, position, salary, hire_date, is_active)
FROM '/data/data.csv'
WITH (FORMAT csv, HEADER true);

-- Indexes for common query patterns
CREATE INDEX IF NOT EXISTS idx_emp_department ON employees(department);
CREATE INDEX IF NOT EXISTS idx_emp_position ON employees(position);
CREATE INDEX IF NOT EXISTS idx_emp_hire_date ON employees(hire_date);
CREATE INDEX IF NOT EXISTS idx_emp_salary ON employees(salary);
