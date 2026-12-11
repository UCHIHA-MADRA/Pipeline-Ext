CREATE TABLE IF NOT EXISTS documents (
    doc_id        UUID PRIMARY KEY,
    filename      TEXT NOT NULL,
    file_sha256   CHAR(64) UNIQUE NOT NULL,
    total_pages   INT NOT NULL,
    exam_year     INT,
    standard      TEXT,
    ingested_at   TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_documents_year_std ON documents (exam_year, standard);

CREATE TABLE IF NOT EXISTS questions (
    question_id      UUID PRIMARY KEY,
    doc_id           UUID NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    question_no      TEXT NOT NULL,          -- supports "12", "12a", "12(i)"
    question_order   INT NOT NULL,           -- monotonic integer for sorting
    body_text        TEXT NOT NULL,          -- exact English + LaTeX + [[IMG/TBL:id]] tokens
    source_pages     INT[] NOT NULL,         -- handles multi-page questions
    source_crop_url  TEXT NOT NULL,          -- stitched crop of original question for audit
    content_sha256   CHAR(64) NOT NULL,      -- tamper-detection hash
    status           TEXT NOT NULL CHECK (status IN ('pending_review', 'verified')),
    UNIQUE (doc_id, question_no)
);

CREATE TABLE IF NOT EXISTS question_assets (
    asset_id           UUID PRIMARY KEY,
    question_id        UUID NOT NULL REFERENCES questions(question_id) ON DELETE CASCADE,
    asset_type         TEXT NOT NULL CHECK (asset_type IN ('image', 'table')),
    position_index     INT NOT NULL,         -- order of appearance inside the question
    image_url          TEXT NOT NULL,        -- lossless PNG crop from 300 DPI page
    table_html         TEXT,                 -- populated for tables
    table_json         JSONB,                -- structured rows/cols for programmatic use
    anchor_line_before TEXT,                 -- exact 1st line before the asset
    anchor_line_after  TEXT,                 -- exact 1st line after the asset
    bbox               JSONB NOT NULL        -- {page, x0, y0, x1, y1}
);

CREATE TABLE IF NOT EXISTS validation_reports (
    report_id        UUID PRIMARY KEY,
    doc_id           UUID NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    question_id      UUID REFERENCES questions(question_id) ON DELETE CASCADE,
    passed           BOOLEAN NOT NULL,
    checks_json      JSONB NOT NULL,
    failure_reasons  JSONB NOT NULL DEFAULT '[]'::jsonb,
    reviewed_by      TEXT,
    reviewed_at      TIMESTAMPTZ,
    created_at       TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_questions_lookup ON questions (doc_id, question_no);
CREATE INDEX IF NOT EXISTS idx_questions_status ON questions (status, doc_id, question_order);
CREATE INDEX IF NOT EXISTS idx_assets_question  ON question_assets (question_id, position_index);
CREATE INDEX IF NOT EXISTS idx_validation_question ON validation_reports (question_id);
