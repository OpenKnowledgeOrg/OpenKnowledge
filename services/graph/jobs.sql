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
    -- A queued row starts with pending delivery. A reservation never spends a compute attempt.
    dispatch_generation bigint NOT NULL DEFAULT 1 CHECK (dispatch_generation > 0),
    reservation_id uuid,
    dispatch_acked boolean NOT NULL DEFAULT false,
    dispatch_due timestamptz NOT NULL DEFAULT statement_timestamp(),
    attempts smallint NOT NULL DEFAULT 0 CHECK (attempts BETWEEN 0 AND 3),
    attempt_id uuid,
    lease_until timestamptz,
    result_json text,
    CHECK ((state = 'running') = (attempt_id IS NOT NULL)),
    CHECK ((state = 'running') = (lease_until IS NOT NULL)),
    CHECK ((state = 'succeeded') = (result_json IS NOT NULL))
);

CREATE INDEX pending_dispatch ON graph.jobs (dispatch_due, job_id)
    WHERE state = 'queued' AND NOT dispatch_acked;

CREATE FUNCTION graph.reject_input_update() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'Graph job inputs are immutable' USING ERRCODE = 'check_violation';
END;
$$;

CREATE TRIGGER immutable_submission
    BEFORE UPDATE OF job_id, owner_id, expires_at, input_json, input_sha256 ON graph.jobs
    FOR EACH ROW EXECUTE FUNCTION graph.reject_input_update();
