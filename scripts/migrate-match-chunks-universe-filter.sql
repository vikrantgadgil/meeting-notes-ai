-- Migration: Add p_universe_id parameter to match_chunks, filtering chunks
-- by universe BEFORE similarity ranking and LIMIT (not after, as the
-- application-layer workaround in notesops did previously).
--
-- p_universe_id defaults to NULL and is applied as an optional filter
-- (`p_universe_id IS NULL OR c.universe_id = p_universe_id`) so any existing
-- caller that does not pass it keeps today's unscoped behavior -- this is a
-- purely additive change to the function signature and WHERE clause. All
-- other columns, joins, and the exclude_from_default_search filter are
-- unchanged from the current definition.

CREATE OR REPLACE FUNCTION public.match_chunks(query_embedding vector, match_count integer DEFAULT 8, p_universe_id uuid DEFAULT NULL)
 RETURNS TABLE(id bigint, chunk_text text, document_id bigint, document_title text, document_filename text, meeting_date date, project_tags text[], people_tags text[], topic_tags text[])
 LANGUAGE sql
 STABLE
AS $function$
  SELECT
    c.id,
    c.chunk_text,
    c.document_id,
    d.title AS document_title,
    d.filename AS document_filename,
    d.meeting_date,
    c.project_tags,
    c.people_tags,
    c.topic_tags
  FROM chunks c
  JOIN documents d ON d.id = c.document_id
  WHERE d.exclude_from_default_search IS NOT TRUE
    AND (p_universe_id IS NULL OR c.universe_id = p_universe_id)
  ORDER BY c.embedding <=> query_embedding
  LIMIT match_count;
$function$
