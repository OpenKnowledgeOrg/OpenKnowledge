-- +goose Up
-- For removing people by hand: deletes accounts and reads only what it needs to find them.
GRANT USAGE ON SCHEMA app TO app_operator;
GRANT SELECT (subject), DELETE ON app.accounts TO app_operator;

-- +goose Down
REVOKE SELECT (subject), DELETE ON app.accounts FROM app_operator;
REVOKE USAGE ON SCHEMA app FROM app_operator;
