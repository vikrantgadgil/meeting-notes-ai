-- Migration: Add universes table and universe_id to all entity tables

CREATE TABLE IF NOT EXISTS universes (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name        TEXT UNIQUE NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

INSERT INTO universes (name) VALUES ('NotesOps');

-- Add nullable universe_id columns
ALTER TABLE documents ADD COLUMN universe_id UUID;
ALTER TABLE chunks ADD COLUMN universe_id UUID;
ALTER TABLE chat_sessions ADD COLUMN universe_id UUID;
ALTER TABLE embedding_runs ADD COLUMN universe_id UUID;
ALTER TABLE glossary ADD COLUMN universe_id UUID;
ALTER TABLE feedback ADD COLUMN universe_id UUID;

-- Backfill existing rows with the NotesOps universe id
DO $$
DECLARE
    notesops_id UUID;
BEGIN
    SELECT id INTO notesops_id FROM universes WHERE name = 'NotesOps';

    UPDATE documents SET universe_id = notesops_id;
    UPDATE chunks SET universe_id = notesops_id;
    UPDATE chat_sessions SET universe_id = notesops_id;
    UPDATE embedding_runs SET universe_id = notesops_id;
    UPDATE glossary SET universe_id = notesops_id;
    UPDATE feedback SET universe_id = notesops_id;
END $$;

-- Add NOT NULL and foreign key constraints
ALTER TABLE documents ALTER COLUMN universe_id SET NOT NULL;
ALTER TABLE documents ADD CONSTRAINT fk_documents_universe FOREIGN KEY (universe_id) REFERENCES universes(id);

ALTER TABLE chunks ALTER COLUMN universe_id SET NOT NULL;
ALTER TABLE chunks ADD CONSTRAINT fk_chunks_universe FOREIGN KEY (universe_id) REFERENCES universes(id);

ALTER TABLE chat_sessions ALTER COLUMN universe_id SET NOT NULL;
ALTER TABLE chat_sessions ADD CONSTRAINT fk_chat_sessions_universe FOREIGN KEY (universe_id) REFERENCES universes(id);

ALTER TABLE embedding_runs ALTER COLUMN universe_id SET NOT NULL;
ALTER TABLE embedding_runs ADD CONSTRAINT fk_embedding_runs_universe FOREIGN KEY (universe_id) REFERENCES universes(id);

ALTER TABLE glossary ALTER COLUMN universe_id SET NOT NULL;
ALTER TABLE glossary ADD CONSTRAINT fk_glossary_universe FOREIGN KEY (universe_id) REFERENCES universes(id);

ALTER TABLE feedback ALTER COLUMN universe_id SET NOT NULL;
ALTER TABLE feedback ADD CONSTRAINT fk_feedback_universe FOREIGN KEY (universe_id) REFERENCES universes(id);
