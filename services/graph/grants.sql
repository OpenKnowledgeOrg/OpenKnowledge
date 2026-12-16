-- Local rehearsal only. Apply as graph_owner right after jobs.sql.
-- Provisioning creates the NOLOGIN roles and grants each to one runtime principal.
-- Column lists follow the statements in postgres.py. Extend them with the statement.
REVOKE ALL ON SCHEMA graph FROM PUBLIC;
REVOKE ALL ON TABLE graph.jobs FROM PUBLIC;
REVOKE ALL ON FUNCTION graph.reject_job_update() FROM PUBLIC;
ALTER DEFAULT PRIVILEGES FOR ROLE graph_owner REVOKE EXECUTE ON FUNCTIONS FROM PUBLIC;
GRANT USAGE ON SCHEMA graph TO graph_app, graph_worker, graph_dispatch;

-- Cancellation clears the live lease. No attempt counter, result or dispatch access.
GRANT INSERT (job_id, owner_id, expires_at, input_json, input_sha256),
      SELECT (job_id, owner_id, expires_at, state),
      UPDATE (state, attempt_id, lease_until)
    ON graph.jobs TO graph_app;

-- Claim and publish. No owner or dispatch columns.
GRANT SELECT (job_id, expires_at, input_json, input_sha256, state, attempts, attempt_id,
              lease_until),
      UPDATE (state, attempts, attempt_id, lease_until, result_json)
    ON graph.jobs TO graph_worker;

-- Send and recover. No owner, input or result columns.
GRANT SELECT (job_id, expires_at, state, attempts, lease_until, dispatch_generation,
              reservation_id, dispatch_acked, dispatch_due),
      UPDATE (state, attempt_id, lease_until, dispatch_generation, reservation_id,
              dispatch_acked, dispatch_due)
    ON graph.jobs TO graph_dispatch;
