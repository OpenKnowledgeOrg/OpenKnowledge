-- +goose Up
-- One open invite per address. An expired one is renewed in the same row.
CREATE TABLE app.invites
(
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    email app.address NOT NULL,
    -- Both are null until WorkOS created the invitation.
    workos_id text UNIQUE,
    expires_at timestamptz,
    send_number int NOT NULL DEFAULT 1,
    -- Null while the current send is not confirmed.
    sent_at timestamptz,
    accepted_at timestamptz,
    account_id uuid REFERENCES app.accounts ON DELETE CASCADE,
    withdrawn_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT now(),
    -- The database user. Nobody has the right to write it.
    created_by text NOT NULL DEFAULT session_user,
    CHECK ((accepted_at IS NULL) = (account_id IS NULL))
);

CREATE UNIQUE INDEX invites_open ON app.invites (email)
WHERE accepted_at IS NULL AND withdrawn_at IS NULL;

-- For the cascade when an account is deleted.
CREATE INDEX invites_account ON app.invites (account_id);

GRANT SELECT, UPDATE (accepted_at, account_id) ON app.invites TO app_runtime;
GRANT SELECT,
    INSERT (email, workos_id, expires_at),
    UPDATE (workos_id, expires_at, send_number, sent_at, withdrawn_at),
    DELETE
ON app.invites TO app_operator;

-- +goose Down
DROP TABLE IF EXISTS app.invites;
