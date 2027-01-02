"""Tests for Cloud Batch vector loading job specs."""

from openknowledge_adapters.batch import VectorBatchConfig, vector_job_id, vector_spec
from openknowledge_core.vectors import VectorLoadJob


def test_vector_batch_spec_uses_linux_amd64_pipelines_and_private_vpc() -> None:
    cfg = VectorBatchConfig(
        project="example-project",
        region="europe-west4",
        zone="europe-west4-a",
        service_account="openknowledge-vector-load@example-project.iam.gserviceaccount.com",
        network="projects/example-project/global/networks/openknowledge",
        subnetwork="projects/example-project/regions/europe-west4/subnetworks/openknowledge-europe-west4",
        image_repository="europe-west4-docker.pkg.dev/example-project/openknowledge/pipelines",
        qdrant_api_key_secret="projects/example-project/secrets/qdrant-api-key/versions/1",
        qdrant_ca_cert_secret="projects/example-project/secrets/qdrant-ca/versions/2",
        parallelism=4,
    )
    job = VectorLoadJob(
        collection="papers-vec-v1-granite-r2-v1-raw-abc123def456",
        generation_id="abc123def456",
        embedding_run="granite-r2-v1",
        curated_bucket="example-project-curated",
        artifacts_prefix="vectors/generations",
        shards=(0, 1, 2, 5),
        image_digest="sha256:" + "a" * 64,
        qdrant_url="https://qdrant.example:8443",
    )
    job_id = vector_job_id(job)
    assert len(job_id) <= 63 and job_id.startswith("vec-abc123def456-")

    spec = vector_spec(cfg, job)
    group = spec["taskGroups"][0]
    assert group["taskCount"] == "4"
    assert group["parallelism"] == "4"
    runnable = group["taskSpec"]["runnables"][0]["container"]
    assert runnable["commands"][:3] == ["okp", "vector", "load-shard"]
    assert "--artifacts-prefix" in runnable["commands"]
    env = group["taskSpec"]["environment"]
    assert env["variables"]["OKP_SHARDS"] == "0-2,5"
    assert env["variables"]["OKP_QDRANT_URL"] == "https://qdrant.example:8443"
    assert env["secretVariables"] == {
        "QDRANT_API_KEY": cfg.qdrant_api_key_secret,
        "OKP_QDRANT_CA_CERT": cfg.qdrant_ca_cert_secret,
    }
    assert spec["allocationPolicy"]["location"] == {"allowedLocations": ["zones/europe-west4-a"]}
    nic = spec["allocationPolicy"]["network"]["networkInterfaces"][0]
    assert nic["noExternalIpAddress"] is True
    assert group["taskSpec"]["lifecyclePolicies"][0]["actionCondition"]["exitCodes"] == [50001]
