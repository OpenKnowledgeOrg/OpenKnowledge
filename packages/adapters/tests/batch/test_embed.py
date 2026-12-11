from uuid import UUID

from openknowledge_adapters.batch.embed import EmbedBatchConfig, embed_job_id, embed_spec
from openknowledge_core.embedding_runs import EmbedJob, expand

CONFIG = EmbedBatchConfig(
    project="p",
    region="europe-west4",
    service_account="openknowledge-embed@p.iam.gserviceaccount.com",
    network="projects/p/global/networks/n",
    subnetwork="projects/p/regions/europe-west4/subnetworks/s",
    image_repository="europe-west4-docker.pkg.dev/p/r/pipelines-gpu",
)
JOB = EmbedJob(
    run="granite-r2-v1",
    bucket="curated",
    shards=(15, 255, 256, 257),
    image_digest="sha256:" + "a" * 64,
    phase="pilot",
    operation_id=UUID(int=7),
)


def test_one_spot_l4_task_per_shard_retried_only_after_preemption() -> None:
    spec = embed_spec(CONFIG, JOB)
    group = spec["taskGroups"][0]
    task = group["taskSpec"]
    assert (group["taskCount"], group["parallelism"]) == ("4", "1")
    assert expand(task["environment"]["variables"]["OKP_SHARDS"]) == JOB.shards
    assert task["environment"]["variables"]["OKP_IMAGE_DIGEST"] == JOB.image_digest
    assert task["maxRunDuration"] == "2700s"
    assert task["maxRetryCount"] == 2
    assert task["lifecyclePolicies"] == [
        {"action": "RETRY_TASK", "actionCondition": {"exitCodes": [50001]}}
    ]
    container = task["runnables"][0]["container"]
    assert container["imageUri"] == f"{CONFIG.image_repository}@{JOB.image_digest}"
    assert container["commands"][:2] == ["embeddings", "embed-shard"]
    assert "options" not in container
    instance = spec["allocationPolicy"]["instances"][0]
    assert instance["installGpuDrivers"] is True
    assert instance["policy"]["machineType"] == "g2-standard-4"
    assert instance["policy"]["provisioningModel"] == "SPOT"
    nic = spec["allocationPolicy"]["network"]["networkInterfaces"][0]
    assert nic["noExternalIpAddress"] is True
    assert spec["allocationPolicy"]["labels"] == {"okp-run": "granite-r2-v1", "okp-phase": "pilot"}
    assert spec["labels"]["okp-run"] == "granite-r2-v1"
    assert spec["labels"]["source"] == "embedding-run"


def test_job_id_is_short_lowercase_and_stable() -> None:
    name = embed_job_id(JOB)
    assert name == embed_job_id(JOB)
    assert len(name) <= 63 and name == name.lower()
    assert name.startswith("emb-granite-r2-v1-")
