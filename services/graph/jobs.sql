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
    dispatch_generation bigint NOT NULL DEFAULT 1 CHECK (dispatch_generation BETWEEN 1 AND 3),
    reservation_id uuid,
    -- Bound by the first reservation, before any send. Later queue settings never adopt it.
    destination text CHECK (
        destination ~ '^[a-z][a-z0-9-]{4,28}[a-z0-9]/[1-9][0-9]{0,19}/[a-z]+-[a-z]+[0-9]+/ok-graph$'
    ),
    dispatch_acked boolean NOT NULL DEFAULT false,
    dispatch_due timestamptz NOT NULL DEFAULT statement_timestamp(),
    attempts smallint NOT NULL DEFAULT 0 CHECK (attempts BETWEEN 0 AND 3),
    attempt_id uuid,
    lease_until timestamptz,
    result_json text,
    CHECK ((state = 'running') = (attempt_id IS NOT NULL)),
    CHECK ((state = 'running') = (lease_until IS NOT NULL)),
    CHECK ((state = 'succeeded') = (result_json IS NOT NULL)),
    CHECK (destination IS NOT NULL OR (reservation_id IS NULL AND NOT dispatch_acked))
);

CREATE INDEX pending_dispatch ON graph.jobs (dispatch_due, job_id)
    WHERE state = 'queued' AND NOT dispatch_acked;

CREATE FUNCTION graph.reject_job_update() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'Graph job inputs, retry history and completed results are immutable'
        USING ERRCODE = 'check_violation';
END;
$$;

CREATE TRIGGER immutable_submission
    BEFORE UPDATE OF job_id, owner_id, expires_at, input_json, input_sha256 ON graph.jobs
    FOR EACH ROW EXECUTE FUNCTION graph.reject_job_update();

-- Cancellation clears a lease, but only a worker can increment the attempt counter.
CREATE TRIGGER guard_job_transition BEFORE UPDATE ON graph.jobs
    FOR EACH ROW WHEN (
        OLD.state NOT IN ('queued', 'running')
        OR NEW.dispatch_generation < OLD.dispatch_generation
        OR NEW.destination IS DISTINCT FROM coalesce(OLD.destination, NEW.destination)
        OR NEW.attempts < OLD.attempts
        OR (NEW.state = 'running' AND (
            NEW.lease_until > least(NEW.expires_at, statement_timestamp() + interval '30s')
            OR (NEW.attempt_id IS DISTINCT FROM OLD.attempt_id AND (
                NEW.attempts <> OLD.attempts + 1 OR OLD.lease_until > statement_timestamp()))
            OR (NEW.attempt_id = OLD.attempt_id AND NEW.lease_until > OLD.lease_until)))
        OR (NEW.state = 'queued' AND OLD.lease_until > statement_timestamp())
        OR (NEW.state = 'succeeded' AND (
            OLD.state <> 'running' OR OLD.lease_until <= statement_timestamp()
            OR OLD.expires_at <= statement_timestamp()))
    ) EXECUTE FUNCTION graph.reject_job_update();
