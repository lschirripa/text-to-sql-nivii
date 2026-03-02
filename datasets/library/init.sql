-- =============================================================
-- Database initialization: library dataset (multi-table)
-- =============================================================

CREATE TABLE IF NOT EXISTS books (
    id SERIAL PRIMARY KEY,
    title VARCHAR(300) NOT NULL,
    author VARCHAR(200) NOT NULL,
    genre VARCHAR(100) NOT NULL,
    published_year INTEGER NOT NULL,
    isbn VARCHAR(20) NOT NULL UNIQUE,
    price NUMERIC NOT NULL,
    copies_available INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS loans (
    id SERIAL PRIMARY KEY,
    book_title VARCHAR(300) NOT NULL,
    member_name VARCHAR(200) NOT NULL,
    loan_date DATE NOT NULL,
    return_date DATE,
    status VARCHAR(20) NOT NULL DEFAULT 'active'
);

COPY books(title, author, genre, published_year, isbn, price, copies_available)
FROM '/data/books.csv'
WITH (FORMAT csv, HEADER true);

COPY loans(book_title, member_name, loan_date, return_date, status)
FROM '/data/loans.csv'
WITH (FORMAT csv, HEADER true);

-- Indexes
CREATE INDEX IF NOT EXISTS idx_books_author ON books(author);
CREATE INDEX IF NOT EXISTS idx_books_genre ON books(genre);
CREATE INDEX IF NOT EXISTS idx_books_year ON books(published_year);
CREATE INDEX IF NOT EXISTS idx_loans_member ON loans(member_name);
CREATE INDEX IF NOT EXISTS idx_loans_status ON loans(status);
CREATE INDEX IF NOT EXISTS idx_loans_book ON loans(book_title);
