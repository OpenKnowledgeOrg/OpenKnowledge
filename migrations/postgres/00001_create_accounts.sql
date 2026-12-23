-- +goose Up
-- One row per person who signed in. The WorkOS user is the key, never the address.
CREATE TABLE app.accounts
(
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    issuer text NOT NULL,
    subject text NOT NULL,
    email text NOT NULL CHECK (email = lower(btrim(email))),
    status text NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'active', 'revoked')),
    status_at timestamptz,
    -- The database user who decided, or 'invite'.
    status_by text,
    -- When the introduction was closed.
    introduced_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT now(),
    signed_in_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (issuer, subject),
    CHECK (status = 'pending' OR (status_at IS NOT NULL AND status_by IS NOT NULL))
);

CREATE INDEX accounts_pending ON app.accounts (created_at) WHERE status = 'pending';

GRANT USAGE ON SCHEMA app TO app_runtime, app_operator;

GRANT SELECT,
    INSERT (issuer, subject, email),
    UPDATE (email, status, status_at, status_by, introduced_at, signed_in_at)
ON app.accounts TO app_runtime;

GRANT SELECT, UPDATE (status, status_at, status_by), DELETE ON app.accounts TO app_operator;

-- +goose Down
DROP TABLE IF EXISTS app.accounts;
REVOKE USAGE ON SCHEMA app FROM app_runtime, app_operator;
