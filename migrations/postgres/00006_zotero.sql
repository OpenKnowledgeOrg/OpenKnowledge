-- +goose Up
-- An attempt is consumed before exchanging its temporary credentials.
CREATE TABLE app.zotero_connections (
    account_id uuid PRIMARY KEY REFERENCES app.accounts (id) ON DELETE CASCADE,
    attempt uuid,
    generation uuid,
    user_id bigint,
    sealed bytea,
    lease uuid,
    busy_until timestamptz,
    retry_at timestamptz,
    CHECK ((user_id IS NULL) = (sealed IS NULL))
);

-- Deliberately independent of both saved papers and connections.
CREATE TABLE app.zotero_objects (
    account_id uuid NOT NULL REFERENCES app.accounts (id) ON DELETE CASCADE,
    user_id bigint NOT NULL,
    paper_id text NOT NULL,
    note boolean NOT NULL,
    object_key text NOT NULL CHECK (object_key ~ '^[2-9A-NP-Z]{8}$'),
    state text NOT NULL DEFAULT 'reserved' CHECK (state IN ('reserved','pending','confirmed')),
    PRIMARY KEY (account_id, user_id, paper_id, note),
    UNIQUE (account_id, user_id, object_key)
);

GRANT SELECT, INSERT (account_id, attempt), UPDATE (attempt, generation, user_id, sealed,
    lease, busy_until, retry_at), DELETE ON app.zotero_connections TO app_runtime;
GRANT SELECT, INSERT (account_id, user_id, paper_id, note, object_key), UPDATE (state)
ON app.zotero_objects TO app_runtime;

-- +goose Down
DROP TABLE IF EXISTS app.zotero_objects;
DROP TABLE IF EXISTS app.zotero_connections;
