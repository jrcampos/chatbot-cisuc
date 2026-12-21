-- Full-text search in the record's own language: Portuguese records (details.language = 'pt') are
-- stemmed as Portuguese, every other record as English. search_tsv becomes a plain column kept by a
-- trigger (a generated column cannot read a per-row text search configuration); existing rows keep
-- their English vectors. Queries match both configurations (queries.py, SEARCH_LANGUAGES).

ALTER TABLE extsrc.external_record ALTER COLUMN search_tsv DROP EXPRESSION;

CREATE FUNCTION extsrc.record_search_tsv() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    cfg regconfig := CASE NEW.details->>'language' WHEN 'pt' THEN 'portuguese' ELSE 'english' END;
BEGIN
    NEW.search_tsv :=
        setweight(to_tsvector(cfg, coalesce(NEW.natural_key, '') || ' ' || coalesce(NEW.title, '')), 'A') ||
        setweight(to_tsvector(cfg, coalesce(NEW.call_title, '') || ' ' || coalesce(NEW.programme, '') || ' '
                                   || coalesce(NEW.search_extra, '')), 'B') ||
        setweight(to_tsvector(cfg, left(coalesce(NEW.description, ''), 200000)), 'C');
    RETURN NEW;
END
$$;

CREATE TRIGGER external_record_search_tsv
    BEFORE INSERT OR UPDATE OF natural_key, title, call_title, programme, search_extra, description, details
    ON extsrc.external_record FOR EACH ROW EXECUTE FUNCTION extsrc.record_search_tsv();
