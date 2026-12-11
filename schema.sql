CREATE EXTENSION IF NOT EXISTS vector;

-- One row per KMC notice page
CREATE TABLE IF NOT EXISTS notices (
    id              BIGSERIAL PRIMARY KEY,
    source          TEXT NOT NULL DEFAULT 'kmc',
    slug            TEXT NOT NULL,
    url             TEXT NOT NULL UNIQUE,
    title_ne        TEXT,
    date_bs         TEXT,            -- as shown on the site, e.g. "२३ मंसिर २०८३"
    published_at    TIMESTAMPTZ,     -- from article:published_time
    office          TEXT,            -- department / ward badge text
    office_url      TEXT,
    scraped_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    detail_fetched  BOOLEAN NOT NULL DEFAULT false,
    UNIQUE (source, slug)
);

-- Files attached to a notice (mostly scanned JPG/PNG, sometimes PDF)
CREATE TABLE IF NOT EXISTS attachments (
    id          BIGSERIAL PRIMARY KEY,
    notice_id   BIGINT NOT NULL REFERENCES notices(id) ON DELETE CASCADE,
    file_url    TEXT NOT NULL,
    local_path  TEXT,
    mime        TEXT,
    text        TEXT,                -- extracted / OCR text
    text_method TEXT,                -- 'pdf-text' | 'ocr'
    ocr_conf    REAL,                -- mean tesseract confidence (0-100)
    extracted_at TIMESTAMPTZ,
    UNIQUE (notice_id, file_url)
);

-- Embedded chunks. Every chunk carries what it needs to be cited.
CREATE TABLE IF NOT EXISTS chunks (
    id            BIGSERIAL PRIMARY KEY,
    notice_id     BIGINT NOT NULL REFERENCES notices(id) ON DELETE CASCADE,
    attachment_id BIGINT REFERENCES attachments(id) ON DELETE CASCADE,
    chunk_index   INT NOT NULL,
    content       TEXT NOT NULL,
    source_url    TEXT NOT NULL,
    published_at  TIMESTAMPTZ,
    embedding     vector(1024) NOT NULL,
    UNIQUE (notice_id, attachment_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_published_at ON chunks (published_at DESC);
CREATE INDEX IF NOT EXISTS notices_published_at ON notices (published_at DESC);

-- v0.3: OCR engine + worker claims (safe to re-run: kmc-rag init-db)
ALTER TABLE attachments ADD COLUMN IF NOT EXISTS ocr_engine TEXT;
ALTER TABLE attachments ADD COLUMN IF NOT EXISTS claimed_by TEXT;
ALTER TABLE attachments ADD COLUMN IF NOT EXISTS claimed_at TIMESTAMPTZ;
CREATE INDEX IF NOT EXISTS attachments_pending ON attachments (id) WHERE extracted_at IS NULL;
