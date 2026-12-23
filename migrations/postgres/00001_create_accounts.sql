-- +goose Up
-- An address in the one form that is stored and compared. "C" lowers only A to Z. Other rules
-- turn some foreign letters into plain ones, so that one person's address matches another's.
CREATE DOMAIN app.address AS text COLLATE "C"
CHECK (value = lower(btrim(value) COLLATE "C") AND value !~ '[\u0001-\u001f\u007f-\u009f]');

-- One row per person who signed in. The WorkOS user is the key, never the address.
CREATE TABLE app.accounts
(
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    issuer text NOT NULL,
    subject text NOT NULL,
    email app.address NOT NULL,
    -- An address that is not verified can belong to somebody else.
    email_verified boolean NOT NULL,
    status text NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'active', 'revoked')),
    -- Both are kept by the trigger below.
    status_at timestamptz,
    status_by text,
    -- When the introduction was closed.
    introduced_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT now(),
    signed_in_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (issuer, subject),
    CHECK (status = 'pending' OR (status_at IS NOT NULL AND status_by IS NOT NULL))
);

CREATE INDEX accounts_pending ON app.accounts (created_at) WHERE status = 'pending';

-- Names the database user who decided, whatever the statement says. Only 'invite' is accepted
-- instead, from the app, which alone may write the column.
-- +goose StatementBegin
CREATE FUNCTION app.sign_decision() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    NEW.status_at := now();
    IF NEW.status_by IS NOT DISTINCT FROM OLD.status_by
        OR NEW.status_by IS DISTINCT FROM 'invite' THEN
        NEW.status_by := session_user;
    END IF;
    RETURN NEW;
END
$$;
-- +goose StatementEnd

CREATE TRIGGER sign_decision BEFORE UPDATE OF status, status_at, status_by ON app.accounts
FOR EACH ROW EXECUTE FUNCTION app.sign_decision();

GRANT USAGE ON SCHEMA app TO app_runtime, app_operator;

GRANT SELECT,
    INSERT (issuer, subject, email, email_verified),
    UPDATE (email, email_verified, status, status_by, introduced_at, signed_in_at)
ON app.accounts TO app_runtime;

GRANT SELECT, UPDATE (status), DELETE ON app.accounts TO app_operator;

-- +goose Down
DROP TABLE IF EXISTS app.accounts;
DROP FUNCTION IF EXISTS app.sign_decision();
DROP DOMAIN IF EXISTS app.address;
REVOKE USAGE ON SCHEMA app FROM app_runtime, app_operator;
