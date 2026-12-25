-- +goose Up
-- One library per account. Everything in it goes with the account.
CREATE TABLE app.saved_papers
(
    account_id uuid NOT NULL REFERENCES app.accounts (id) ON DELETE CASCADE,
    paper_id text NOT NULL CHECK (paper_id ~ '^(0|[1-9][0-9]{0,19})$'),
    -- What a reference needs, copied from search when the paper was saved.
    citation jsonb NOT NULL,
    note text NOT NULL DEFAULT '' CHECK (char_length(note) <= 20000),
    saved_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (account_id, paper_id)
);

CREATE INDEX saved_papers_newest ON app.saved_papers (account_id, saved_at DESC, paper_id);

-- The client chooses the IDs of folders and saved searches, so that it can repeat a creation
-- whose answer got lost. They are unique within one account, which never learns of the others.
CREATE TABLE app.library_folders
(
    account_id uuid NOT NULL REFERENCES app.accounts (id) ON DELETE CASCADE,
    id uuid NOT NULL,
    name text NOT NULL CHECK (char_length(name) BETWEEN 1 AND 100),
    colour text NOT NULL CHECK (colour ~ '^[a-z]{1,16}$'),
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (account_id, id)
);

-- A paper can be in several folders or none, and only in folders of its own account.
CREATE TABLE app.folder_papers
(
    account_id uuid NOT NULL,
    folder_id uuid NOT NULL,
    paper_id text NOT NULL,
    PRIMARY KEY (account_id, folder_id, paper_id),
    FOREIGN KEY (account_id, folder_id) REFERENCES app.library_folders (account_id, id)
    ON DELETE CASCADE,
    FOREIGN KEY (account_id, paper_id) REFERENCES app.saved_papers (account_id, paper_id)
    ON DELETE CASCADE
);

CREATE INDEX folder_papers_paper ON app.folder_papers (account_id, paper_id);

CREATE TABLE app.saved_searches
(
    account_id uuid NOT NULL REFERENCES app.accounts (id) ON DELETE CASCADE,
    id uuid NOT NULL,
    name text NOT NULL CHECK (char_length(name) BETWEEN 1 AND 100),
    request jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (account_id, id)
);

-- Each account names its folders differently, compared trimmed and ignoring case.
CREATE UNIQUE INDEX library_folders_name ON app.library_folders (account_id, lower(btrim(name)));

GRANT SELECT, INSERT (account_id, paper_id, citation), UPDATE (note), DELETE
ON app.saved_papers TO app_runtime;
GRANT SELECT, INSERT (account_id, id, name, colour), UPDATE (name, colour), DELETE
ON app.library_folders TO app_runtime;
GRANT SELECT, INSERT, DELETE ON app.folder_papers TO app_runtime;
GRANT SELECT, INSERT (account_id, id, name, request), DELETE ON app.saved_searches TO app_runtime;

-- +goose Down
DROP TABLE IF EXISTS app.saved_searches;
DROP TABLE IF EXISTS app.folder_papers;
DROP TABLE IF EXISTS app.library_folders;
DROP TABLE IF EXISTS app.saved_papers;
