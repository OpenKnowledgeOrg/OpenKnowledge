-- Local rehearsal only. Apply once in a fresh graph schema.
CREATE TABLE graph.jobs (
    job_id uuid PRIMARY KEY,
    owner_id uuid NOT NULL,
    expires_at timestamptz NOT NULL,
    input_json text NOT NULL,
    input_sha256 text NOT NULL CHECK (
        input_sha256 = encode(sha256(convert_to(input_json, 'UTF8')), 'hex')
    ),
    state text NOT NULL DEFAULT 'queued'
        CHECK (state IN ('queued', 'running', 'succeeded', 'cancelled', 'expired', 'failed')),
    attempts smallint NOT NULL DEFAULT 0 CHECK (attempts BETWEEN 0 AND 3),
    attempt_id uuid,
    lease_until timestamptz,
    result_json text,
    CHECK ((state = 'running') = (attempt_id IS NOT NULL)),
    CHECK ((state = 'running') = (lease_until IS NOT NULL)),
    CHECK ((state = 'succeeded') = (result_json IS NOT NULL))
);
