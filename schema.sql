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

-- ===================================================================== v0.4
-- Law knowledge base: "Postgres for facts, vectors for knowledge".
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- One row per law / bylaw / directive as published. Most KMC law-library items
-- are also KMC "notice" pages, so the notice row (and its attachments) is reused.
CREATE TABLE IF NOT EXISTS legal_document (
    id                BIGSERIAL PRIMARY KEY,
    notice_id         BIGINT UNIQUE REFERENCES notices(id) ON DELETE SET NULL,
    source            TEXT NOT NULL DEFAULT 'kmc-law',
    category          TEXT,            -- KMC library category (act, by-law, directives ...)
    url               TEXT NOT NULL UNIQUE,
    title_ne          TEXT NOT NULL,
    title_en          TEXT,
    base_title        TEXT,            -- title without years/amendment words, for matching versions
    doc_type          TEXT NOT NULL,   -- act, rule, regulation, bylaw, directive, procedure, criteria, policy, ordinance, budget, other
    is_amendment      BOOLEAN NOT NULL DEFAULT false,
    issuer            TEXT NOT NULL,   -- federal, province, kmc
    level_rank        INT NOT NULL,    -- lower = higher in the hierarchy (constitution 10 ... notice 90)
    year_bs           INT,
    date_bs           TEXT,            -- listing date as shown on the site
    published_at      TIMESTAMPTZ,
    status            TEXT NOT NULL DEFAULT 'unknown',  -- in_force, amended, superseded, repealed, duplicate, unknown
    status_source     TEXT,            -- auto | curated | manual
    status_note       TEXT,
    status_checked_at TIMESTAMPTZ,
    parsed_at         TIMESTAMPTZ,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS legal_document_base ON legal_document (base_title, issuer, doc_type);
CREATE INDEX IF NOT EXISTS legal_document_title_trgm ON legal_document USING gin (title_ne gin_trgm_ops);

-- Amendment / replacement graph. A KMC notice can "enforce" a directive.
CREATE TABLE IF NOT EXISTS legal_relation (
    id             BIGSERIAL PRIMARY KEY,
    from_doc       BIGINT NOT NULL REFERENCES legal_document(id) ON DELETE CASCADE,
    to_doc         BIGINT REFERENCES legal_document(id) ON DELETE CASCADE,
    to_notice      BIGINT REFERENCES notices(id) ON DELETE CASCADE,
    relation       TEXT NOT NULL,  -- amends, repeals, replaces, implements, enforced_by
    effective_date DATE,
    source         TEXT NOT NULL DEFAULT 'manual',  -- auto | manual
    note           TEXT,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (from_doc, to_doc, relation)
);

-- The citable unit: chapter / section / sub-section / schedule.
CREATE TABLE IF NOT EXISTS legal_provision (
    id             BIGSERIAL PRIMARY KEY,
    doc_id         BIGINT NOT NULL REFERENCES legal_document(id) ON DELETE CASCADE,
    parent_id      BIGINT REFERENCES legal_provision(id) ON DELETE CASCADE,
    ord            INT NOT NULL,           -- reading order within the document
    kind           TEXT NOT NULL,          -- preamble, chapter, section, subsection, schedule
    path_ne        TEXT,                   -- e.g. "दफा ५(२)" / "अनुसूची-१"
    path           TEXT,                   -- e.g. "s5(2)" / "sch1"
    heading        TEXT,
    text_ne        TEXT NOT NULL,
    is_table       BOOLEAN NOT NULL DEFAULT false,
    extract_method TEXT,                   -- pdf-text, pdf-preeti, ocr ... (shown as a confidence hint)
    effective_from DATE,
    effective_to   DATE,                   -- set when superseded
    superseded_by  BIGINT REFERENCES legal_provision(id) ON DELETE SET NULL,
    UNIQUE (doc_id, ord)
);
CREATE INDEX IF NOT EXISTS legal_provision_doc ON legal_provision (doc_id, path);

-- Structured facts pulled out of provisions (sizes, fees, deadlines ...), always with the quote.
CREATE TABLE IF NOT EXISTS legal_rule (
    id            BIGSERIAL PRIMARY KEY,
    provision_id  BIGINT NOT NULL REFERENCES legal_provision(id) ON DELETE CASCADE,
    doc_id        BIGINT NOT NULL REFERENCES legal_document(id) ON DELETE CASCADE,
    topic         TEXT NOT NULL,          -- subject: signboard, advertising, footpath, building, food, pharmacy, rent, business
    attribute     TEXT,                   -- what the number measures: height, area, distance, fine, renewal, fee, tax, deadline ...
    value_text    TEXT NOT NULL,          -- exactly as written, e.g. "३ फिट"
    value_num     NUMERIC,
    unit          TEXT,
    quote         TEXT NOT NULL,          -- sentence the value comes from (verbatim)
    source        TEXT NOT NULL DEFAULT 'regex',   -- regex | manual
    verified      BOOLEAN NOT NULL DEFAULT false,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS legal_rule_topic ON legal_rule (topic);

-- Chunks now hold notices and law provisions; plus keyword search for hybrid retrieval.
ALTER TABLE chunks ALTER COLUMN notice_id DROP NOT NULL;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS provision_id BIGINT REFERENCES legal_provision(id) ON DELETE CASCADE;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS legal_doc_id BIGINT REFERENCES legal_document(id) ON DELETE CASCADE;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS content_tsv tsvector
    GENERATED ALWAYS AS (to_tsvector('simple', content)) STORED;
CREATE INDEX IF NOT EXISTS chunks_tsv ON chunks USING gin (content_tsv);
CREATE INDEX IF NOT EXISTS chunks_trgm ON chunks USING gin (content gin_trgm_ops);
CREATE UNIQUE INDEX IF NOT EXISTS chunks_provision_uniq ON chunks (provision_id, chunk_index) WHERE provision_id IS NOT NULL;
ALTER TABLE legal_rule ADD COLUMN IF NOT EXISTS attribute TEXT;

-- v0.5: duplicates and content hashes
ALTER TABLE legal_document ADD COLUMN IF NOT EXISTS content_hash TEXT;
ALTER TABLE legal_document ADD COLUMN IF NOT EXISTS duplicate_of BIGINT REFERENCES legal_document(id) ON DELETE SET NULL;
CREATE INDEX IF NOT EXISTS legal_document_hash ON legal_document (content_hash);

-- v0.6: precedence rules move to config/precedence.yaml
-- Relations remember which rule made them and whether a person reviewed them.
ALTER TABLE legal_relation ALTER COLUMN from_doc DROP NOT NULL;   -- declared: the repealing law may not be in the DB
ALTER TABLE legal_relation ADD COLUMN IF NOT EXISTS from_title   TEXT;        -- its name, when from_doc is NULL
ALTER TABLE legal_relation ADD COLUMN IF NOT EXISTS rule         TEXT;        -- YAML rule name (series name, repeal_clause ...)
ALTER TABLE legal_relation ADD COLUMN IF NOT EXISTS confidence   REAL;        -- fuzzy matches: similarity 0-1
ALTER TABLE legal_relation ADD COLUMN IF NOT EXISTS review_state TEXT;        -- manual | auto | pending | approved | rejected
ALTER TABLE legal_relation ADD COLUMN IF NOT EXISTS reviewed_at  TIMESTAMPTZ;
CREATE INDEX IF NOT EXISTS legal_relation_to ON legal_relation (to_doc);
UPDATE legal_relation SET review_state = 'manual' WHERE source = 'manual' AND review_state IS NULL;
UPDATE legal_relation r SET relation = 'supersedes' WHERE relation = 'replaces'
  AND NOT EXISTS (SELECT 1 FROM legal_relation o WHERE o.from_doc = r.from_doc AND o.to_doc = r.to_doc
                  AND o.relation = 'supersedes');
ALTER TABLE legal_document ADD COLUMN IF NOT EXISTS status_by TEXT;           -- title of the document that caused the status

-- Manual status decisions. `law refresh` never changes or deletes these rows.
CREATE TABLE IF NOT EXISTS legal_status_override (
    doc_id     BIGINT PRIMARY KEY REFERENCES legal_document(id) ON DELETE CASCADE,
    status     TEXT NOT NULL,
    note       TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
INSERT INTO legal_status_override (doc_id, status, note)
SELECT id, status, status_note FROM legal_document WHERE status_source = 'manual'
ON CONFLICT (doc_id) DO NOTHING;
