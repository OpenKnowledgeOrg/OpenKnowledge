-- +goose Up
-- Sessions that were signed out here. Their cookies are refused, whatever WorkOS says.
CREATE TABLE app.ended_sessions
(
    issuer text NOT NULL,
    sid text NOT NULL,
    -- WorkOS renews a session for at most 14 days, and its last access token outlives that.
    keep_until timestamptz NOT NULL DEFAULT now() + interval '15 days',
    PRIMARY KEY (issuer, sid)
);

CREATE INDEX ended_sessions_keep_until ON app.ended_sessions (keep_until);

-- Also deletes a few old rows, so that no job has to. The app has no right to delete any itself,
-- which would let a session in again.
-- +goose StatementBegin
CREATE FUNCTION app.end_session(session_issuer text, session_id text) RETURNS void LANGUAGE sql
SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
    INSERT INTO app.ended_sessions (issuer, sid) VALUES (session_issuer, session_id)
    ON CONFLICT DO NOTHING;

    DELETE FROM app.ended_sessions WHERE (issuer, sid) IN (
        SELECT issuer, sid FROM app.ended_sessions
        WHERE keep_until < now()
        ORDER BY keep_until LIMIT 100
        FOR UPDATE SKIP LOCKED
    );
$$;
-- +goose StatementEnd

REVOKE EXECUTE ON FUNCTION app.end_session(text, text) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION app.end_session(text, text) TO app_runtime;
GRANT SELECT ON app.ended_sessions TO app_runtime;

-- +goose Down
DROP FUNCTION IF EXISTS app.end_session(text, text);
DROP TABLE IF EXISTS app.ended_sessions;
