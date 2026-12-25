-- +goose Up
-- What people send with the feedback form: feedback-kit's schema.sql, unchanged. The app deletes
-- entries after 365 days, a few with each new one.
CREATE TABLE feedback.entries
(
    id uuid PRIMARY KEY,
    created_at timestamptz NOT NULL DEFAULT now(),
    app text NOT NULL CHECK (app ~ '^[a-z0-9][a-z0-9_-]{0,63}$'),
    kind text NOT NULL CHECK (kind ~ '^[a-z0-9][a-z0-9_-]{0,31}$'),
    message text NOT NULL CHECK (char_length(message) BETWEEN 1 AND 4000),
    -- Path only, without query or fragment. Empty if the page was not sent.
    page text NOT NULL DEFAULT '' CHECK (char_length(page) <= 500),
    -- Label to text, exactly as the form showed it: fields from the app and details the person ticked.
    context jsonb NOT NULL DEFAULT '{}' CHECK (jsonb_typeof(context) = 'object'),
    -- Only if the person wants an answer.
    email text CHECK (char_length(email) <= 254),
    status text NOT NULL DEFAULT 'new' CHECK (status IN ('new', 'read', 'done'))
);

CREATE INDEX entries_created_at ON feedback.entries (created_at);
CREATE INDEX entries_app_created_at ON feedback.entries (app, created_at DESC);

-- The app adds entries and deletes expired ones. It cannot read what people wrote.
GRANT USAGE ON SCHEMA feedback TO feedback_writer;
GRANT INSERT (id, app, kind, message, page, context, email), SELECT (created_at), DELETE
    ON feedback.entries TO feedback_writer;

-- Whoever reads feedback lists entries, sets their status and deletes them, also on request.
GRANT USAGE ON SCHEMA feedback TO feedback_reader;
GRANT SELECT, UPDATE (status), DELETE ON feedback.entries TO feedback_reader;

-- +goose Down
DROP TABLE IF EXISTS feedback.entries;
REVOKE USAGE ON SCHEMA feedback FROM feedback_writer, feedback_reader;
