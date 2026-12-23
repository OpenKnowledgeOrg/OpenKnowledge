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

GRANT SELECT,
    INSERT (email, workos_id, expires_at),
    UPDATE (workos_id, expires_at, send_number, sent_at, withdrawn_at),
    DELETE
ON app.invites TO app_operator;

-- The only way for the app to activate an account, so that no bug there can undo a revocation.
-- Tells whether it did.
-- +goose StatementBegin
CREATE FUNCTION app.accept_invite(account uuid) RETURNS boolean LANGUAGE plpgsql
SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE
    address app.address;
BEGIN
    -- Locked, so that a decision about the account waits or came first.
    SELECT email INTO address FROM app.accounts
    WHERE id = account AND status = 'pending' AND email_verified
    FOR UPDATE;

    UPDATE app.invites SET accepted_at = now(), account_id = account
    WHERE email = address AND expires_at > now()
        AND accepted_at IS NULL AND withdrawn_at IS NULL;
    IF NOT FOUND THEN
        RETURN false;
    END IF;

    UPDATE app.accounts SET status = 'active', status_by = 'invite' WHERE id = account;
    RETURN true;
END
$$;
-- +goose StatementEnd

REVOKE EXECUTE ON FUNCTION app.accept_invite(uuid) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION app.accept_invite(uuid) TO app_runtime;

-- +goose Down
DROP FUNCTION IF EXISTS app.accept_invite(uuid);
DROP TABLE IF EXISTS app.invites;
