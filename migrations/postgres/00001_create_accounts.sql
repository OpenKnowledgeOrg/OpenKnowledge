-- +goose Up
-- One row per WorkOS user who signed in. WorkOS decides who that can be and keeps their address.
CREATE TABLE app.accounts
(
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    issuer text NOT NULL,
    subject text NOT NULL,
    -- When the introduction was closed.
    introduced_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT now(),
    signed_in_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (issuer, subject)
);

GRANT USAGE ON SCHEMA app TO app_runtime;

GRANT SELECT, INSERT (issuer, subject), UPDATE (introduced_at, signed_in_at)
ON app.accounts TO app_runtime;

-- +goose Down
DROP TABLE IF EXISTS app.accounts;
REVOKE USAGE ON SCHEMA app FROM app_runtime;
