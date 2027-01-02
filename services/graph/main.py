"""Private graph worker: Cloud Tasks main-path dispatch and interactive graph exploration."""

import asyncio
import logging
import subprocess
import sys
from collections.abc import AsyncGenerator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Annotated, Literal, Protocol, Self

import httpx
from fastapi import FastAPI, Request, Response
from pydantic import UUID4, BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from openknowledge_contracts.graph import GraphExploreRequest
from services.graph.clickhouse import (
    ClickHouseClient,
    ClickHouseConfig,
    ClickHouseError,
    ClickHouseSubgraphLoader,
    build_tls,
)
from services.graph.explore import GraphExplorePipeline, OKScorerAdapter
from services.graph.main_path import Digest, GraphInput, MainPath
from services.graph.naming import CachedClusterNamer, ClusterSummarizer
from services.graph.similarity import COSINE_REFERENCES, PaperVectorLookup, SeedSimilarityScorer
from services.graph.summarizers import (
    DEFAULT_QWEN_MODEL,
    DEFAULT_VERTEX_MODEL,
    DEFAULT_VERTEX_REGION,
    OpenAICompatibleSummarizer,
    VertexGeminiSummarizer,
    validate_vertex_model_location,
)
from services.http import (
    Origin,
    Problem,
    RateLimited,
    Token,
    api,
    connected,
    matches,
    read_json,
    run_blocking,
)
from services.service_auth import GOOGLE_KEYS, require_google_caller
from services.signing import SigningKeys

logger = logging.getLogger("openknowledge.graph")

DEADLINE = 10.0
# Fits ClickHouse loading, optional stages (up to 8 s) and optional LLM naming (up to 5 s).
EXPLORE_DEADLINE = 25.0
# Time kept inside EXPLORE_DEADLINE for response assembly and JSON serialization.
RESPONSE_RESERVE = 2.0
# Bounds total prepared graphs held in memory and optional concurrent naming finishes.
MAX_INFLIGHT_EXPLORES = 8
MAX_NAMING_SLOTS = 6
MAX_EXPLORE_BODY = 16 * 1024
# Internal header set only by the authenticated app proxy after checking its per-visitor budget.
GENERATE_LABELS_HEADER = "X-OK-Generate-Labels"

# Isolated mode ignores PYTHON* variables, the user site and the working directory.
# -B restores the image's PYTHONDONTWRITEBYTECODE.
CHILD = (
    sys.executable,
    "-I",
    "-B",
    "-c",
    "import sys; sys.path.insert(0, sys.argv[1]); "
    "from services.graph.main_path import serve; serve()",
    str(Path(__file__).resolve().parents[2]),
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(hide_input_in_errors=True)
    k_service: str | None = None
    # Cloud Tasks main-path dispatch (/v1/tasks/graph).
    ok_graph_audience: Origin | None = None
    ok_graph_caller_ids: frozenset[Annotated[str, Field(pattern=r"^[0-9]{1,32}$")]] = frozenset()
    # Interactive exploration (/v1/explore), separate credentials from task dispatch.
    ok_explore_auth: Literal["bearer", "cloud_run"] = "bearer"
    ok_explore_token: Token | None = None
    ok_explore_audience: Origin | None = None
    ok_explore_caller_ids: frozenset[Annotated[str, Field(pattern=r"^[0-9]{1,32}$")]] = frozenset()
    # Optional read-only ClickHouse connection for the default exploration loader.
    clickhouse_url: Origin | None = None
    clickhouse_database: str = Field(default="default", min_length=1)
    clickhouse_user: str | None = None
    clickhouse_password: SecretStr | None = None
    clickhouse_ca_pem: SecretStr | None = None
    # Embedding run whose vectors rate relevance in the OK-Score. Off without one.
    ok_graph_vector_run: str | None = None
    # Optional LLM cluster naming provider (off by default: pure deterministic c-TF-IDF).
    ok_naming_provider: Literal["none", "vertex_gemini", "openai_compat"] = "none"
    ok_naming_vertex_project: str | None = None
    ok_naming_vertex_region: str = DEFAULT_VERTEX_REGION
    ok_naming_model: str | None = None
    ok_naming_base_url: Origin | None = None
    ok_naming_api_key: SecretStr | None = None

    @model_validator(mode="after")
    def check_identity(self) -> Self:
        audience = self.ok_graph_audience
        if audience is not None or self.ok_graph_caller_ids:
            if (
                not audience
                or audience.scheme != "https"
                or audience.port != 443
                or not (audience.host or "").endswith(".run.app")
                or not self.ok_graph_caller_ids
            ):
                raise ValueError(
                    "set OK_GRAPH_AUDIENCE to the run.app origin and OK_GRAPH_CALLER_IDS"
                )
        explore_configured = any(
            (self.ok_explore_token, self.ok_explore_audience, self.ok_explore_caller_ids)
        )
        if (
            self.k_service is not None
            and explore_configured
            and self.ok_explore_auth != "cloud_run"
        ):
            raise ValueError("Cloud Run exploration requires OK_EXPLORE_AUTH=cloud_run")
        if self.ok_explore_auth == "cloud_run":
            exp_aud = self.ok_explore_audience
            if (
                self.ok_explore_token is not None
                or not exp_aud
                or exp_aud.scheme != "https"
                or exp_aud.port != 443
                or not (exp_aud.host or "").endswith(".run.app")
                or not self.ok_explore_caller_ids
            ):
                raise ValueError(
                    "Cloud Run exploration requires OK_EXPLORE_AUDIENCE, OK_EXPLORE_CALLER_IDS "
                    "and no shared token"
                )
        elif self.ok_explore_audience or self.ok_explore_caller_ids:
            raise ValueError("Cloud Run exploration settings require OK_EXPLORE_AUTH=cloud_run")
        elif self.ok_explore_token is not None:
            if not 32 <= len(self.ok_explore_token.get_secret_value()) <= 8192:
                raise ValueError("OK_EXPLORE_TOKEN must contain 32 to 8192 characters")
        if self.ok_graph_caller_ids & self.ok_explore_caller_ids:
            raise ValueError("OK_GRAPH_CALLER_IDS and OK_EXPLORE_CALLER_IDS must be disjoint")
        if self.clickhouse_url is not None:
            if not (self.clickhouse_user and self.clickhouse_password):
                raise ValueError("CLICKHOUSE_URL requires CLICKHOUSE_USER and CLICKHOUSE_PASSWORD")
            build_tls(
                self.clickhouse_ca_pem.get_secret_value() if self.clickhouse_ca_pem else None,
                url_scheme=self.clickhouse_url.scheme,
            )
        elif self.clickhouse_ca_pem is not None:
            raise ValueError("CLICKHOUSE_CA_PEM requires CLICKHOUSE_URL")
        if run := self.ok_graph_vector_run:
            if run not in COSINE_REFERENCES:
                raise ValueError(
                    f"OK_GRAPH_VECTOR_RUN must be one of {', '.join(COSINE_REFERENCES)}"
                )
            if self.clickhouse_url is None:
                raise ValueError("OK_GRAPH_VECTOR_RUN requires CLICKHOUSE_URL")
        if self.ok_naming_provider == "vertex_gemini":
            if not (self.ok_naming_vertex_project and self.ok_naming_vertex_project.strip()):
                raise ValueError("vertex_gemini requires OK_NAMING_VERTEX_PROJECT")
            validate_vertex_model_location(
                self.ok_naming_model or DEFAULT_VERTEX_MODEL,
                self.ok_naming_vertex_region,
            )
        elif self.ok_naming_provider == "openai_compat":
            if self.ok_naming_base_url is None:
                raise ValueError("openai_compat requires OK_NAMING_BASE_URL")
        return self


class Task(BaseModel, extra="forbid", strict=True):
    job_id: UUID4


class Attempt(BaseModel, extra="forbid", strict=True, frozen=True):
    attempt_id: UUID4
    input_sha256: Digest
    graph: GraphInput


class Repository(Protocol):
    async def claim(self, job_id: UUID4) -> Attempt | Literal["unknown", "busy", "terminal"]:
        """Atomically lease queued or abandoned work with a fresh ID and a bounded retry count.

        Return the hash frozen at submission and the corresponding verified manifest's graph.
        Completed, failed, cancelled and expired jobs are terminal.
        """
        ...

    async def publish(self, job_id: UUID4, attempt_id: UUID4, result: MainPath) -> bool:
        """Commit result and success atomically only for the current, live, uncancelled lease."""
        ...


async def compute_in_child(graph: GraphInput) -> MainPath:
    """Kill timed-out work and reap it before releasing the only worker slot."""
    data = graph.model_dump_json().encode()
    # Own the child before the first await. On cancellation kill it before joining
    # the pipe reader, then close the pipes even if the executor never started.
    with (
        subprocess.Popen(  # noqa: ASYNC220
            CHILD,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env={},
        ) as process,
        ThreadPoolExecutor(max_workers=1) as reader,
    ):
        try:
            loop = asyncio.get_running_loop()
            output, _ = await loop.run_in_executor(reader, process.communicate, data)
        except BaseException:
            process.kill()
            raise
    if process.returncode != 0:
        raise RuntimeError(f"graph computation exited with {process.returncode}")
    return MainPath.model_validate_json(output)


async def _run(repository: Repository, job_id: UUID4) -> None:
    attempt = await repository.claim(job_id)
    if attempt == "unknown":
        raise Problem(404, "not_found")
    if attempt == "busy":
        raise Problem(503, "job_busy")
    if attempt == "terminal":
        return
    if attempt.graph.fingerprint() != attempt.input_sha256:
        raise Problem(503, "input_mismatch")
    result = await compute_in_child(attempt.graph)
    if not await repository.publish(job_id, attempt.attempt_id, result):
        raise Problem(503, "lease_lost")


def _bearer(request: Request) -> str:
    headers = request.headers.getlist("authorization")
    scheme, _, token = (headers[0] if len(headers) == 1 else "").partition(" ")
    if scheme.lower() != "bearer" or not token or len(token) > 8192:
        raise Problem(403, "access_denied")
    return token


async def _require_explore_caller(config: Settings, keys: SigningKeys, request: Request) -> None:
    if config.ok_explore_auth == "cloud_run":
        await require_google_caller(
            request, keys, config.ok_explore_audience, config.ok_explore_caller_ids
        )
    elif not matches(config.ok_explore_token, _bearer(request)):
        raise Problem(403, "access_denied")


def _build_namer(config: Settings, http_client: httpx.AsyncClient) -> CachedClusterNamer:
    summarizer: ClusterSummarizer | None = None
    if config.ok_naming_provider == "vertex_gemini":
        summarizer = VertexGeminiSummarizer(
            project=config.ok_naming_vertex_project or "",
            region=config.ok_naming_vertex_region,
            model=config.ok_naming_model or DEFAULT_VERTEX_MODEL,
            http_client=http_client,
        )
    elif config.ok_naming_provider == "openai_compat":
        assert config.ok_naming_base_url is not None
        summarizer = OpenAICompatibleSummarizer(
            base_url=config.ok_naming_base_url,
            model=config.ok_naming_model or DEFAULT_QWEN_MODEL,
            api_key=config.ok_naming_api_key,
            http_client=http_client,
        )
    return CachedClusterNamer(summarizer=summarizer)


def _label_flags(header_value: str | None) -> tuple[bool, bool]:
    """Parse X-OK-Generate-Labels into (generate_labels, use_label_cache)."""
    if header_value == "1":
        return True, True
    if header_value == "cache":
        return False, True
    return False, False


def create_app(
    *,
    repository: Repository | None = None,
    pipeline: GraphExplorePipeline | None = None,
) -> FastAPI:
    config = Settings()
    keys = SigningKeys(GOOGLE_KEYS)
    slot = asyncio.Lock()
    explore_slot = asyncio.Lock()
    # Caps total in-flight explorations before preparation so prepared graphs cannot pile up.
    inflight_slots = asyncio.Semaphore(MAX_INFLIGHT_EXPLORES)
    # Caps optional LLM naming outside explore_slot; requests without labels/provider never wait.
    naming_slots = asyncio.Semaphore(MAX_NAMING_SLOTS)

    ch_http: httpx.AsyncClient | None = None
    naming_http: httpx.AsyncClient | None = None
    active_pipeline = pipeline
    if active_pipeline is None and config.clickhouse_url is not None:
        tls = build_tls(
            config.clickhouse_ca_pem.get_secret_value() if config.clickhouse_ca_pem else None,
            url_scheme=config.clickhouse_url.scheme,
        )
        ch_http = httpx.AsyncClient(
            trust_env=False,
            verify=tls or True,
            # Per-query deadlines use asyncio.timeout; disable HTTPX's 5 s read default.
            timeout=httpx.Timeout(None, connect=5.0),
        )
        ch_client = ClickHouseClient(
            ClickHouseConfig(
                url=str(config.clickhouse_url),
                user=config.clickhouse_user or "",
                password=(
                    config.clickhouse_password.get_secret_value()
                    if config.clickhouse_password
                    else ""
                ),
                database=config.clickhouse_database,
            ),
            ch_http,
        )
        naming_http = httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(None, connect=5.0))
        run = config.ok_graph_vector_run
        active_pipeline = GraphExplorePipeline(
            ClickHouseSubgraphLoader(ch_client),
            vectors=PaperVectorLookup(ch_client, run) if run else None,
            scorer=SeedSimilarityScorer(COSINE_REFERENCES[run]) if run else OKScorerAdapter(),
            namer=_build_namer(config, naming_http),
        )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[None]:
        try:
            yield
        finally:
            if ch_http is not None:
                await ch_http.aclose()
            if naming_http is not None:
                await naming_http.aclose()

    app = api("ok-graph", lifespan)

    @app.post("/v1/tasks/graph", status_code=204)
    async def dispatch(request: Request) -> Response:
        await require_google_caller(
            request, keys, config.ok_graph_audience, config.ok_graph_caller_ids
        )
        if repository is None:
            raise Problem(503, "graph_unavailable")
        if slot.locked():
            raise RateLimited()
        try:
            async with asyncio.timeout(DEADLINE), slot:
                if request.query_params:
                    raise Problem(400, "invalid_parameter")
                task = await read_json(request, Task, limit=128)
                await _run(repository, task.job_id)
        except TimeoutError:
            raise Problem(504, "upstream_timeout") from None
        return Response(status_code=204)

    @app.post("/v1/explore")
    async def explore(request: Request) -> Response:
        await _require_explore_caller(config, keys, request)
        if request.query_params:
            raise Problem(400, "invalid_parameter")
        if active_pipeline is None:
            raise Problem(503, "graph_unavailable")
        if explore_slot.locked() or inflight_slots.locked():
            raise RateLimited(5)
        body = await read_json(request, GraphExploreRequest, limit=MAX_EXPLORE_BODY)
        if explore_slot.locked() or inflight_slots.locked():
            raise RateLimited(5)
        generate_labels, use_label_cache = _label_flags(request.headers.get(GENERATE_LABELS_HEADER))
        needs_naming = (
            body.include_labels
            and active_pipeline.has_llm_namer
            and (generate_labels or use_label_cache)
        )
        deadline = perf_counter() + EXPLORE_DEADLINE
        try:
            async with inflight_slots, connected(request), asyncio.timeout(EXPLORE_DEADLINE):
                if explore_slot.locked():
                    raise RateLimited(5)
                # Hold explore_slot only for ClickHouse loading, clustering, scoring, and CPU
                # layout/keyphrase prep. Shielded run_blocking() keeps the slot held until any
                # cancelled CPU thread exits, while optional LLM naming runs outside explore_slot.
                async with explore_slot:
                    prepared = await active_pipeline.prepare(body, rich_naming=needs_naming)
                remaining = deadline - perf_counter() - RESPONSE_RESERVE
                if needs_naming and generate_labels and remaining > 0 and not naming_slots.locked():
                    async with naming_slots:
                        result = await active_pipeline.finish(
                            prepared, generate_labels=True, naming_budget=remaining
                        )
                else:
                    # Cache reads need no generation slot, even under saturation.
                    result = await active_pipeline.finish(
                        prepared,
                        use_label_cache=needs_naming and use_label_cache,
                        naming_budget=max(0.0, remaining),
                    )
                # ok-app relays these bytes unchanged, so every response field is public.
                payload = await run_blocking(result.model_dump_json)
        except TimeoutError:
            raise Problem(504, "upstream_timeout") from None
        except ClickHouseError as error:
            if error.code and error.code.isdecimal():
                logger.warning("ClickHouse error code %s", error.code)
            if error.status == 504:
                raise Problem(504, "upstream_timeout") from None
            raise Problem(503, "upstream_unavailable") from None
        except ValueError:
            raise Problem(503, "upstream_unavailable") from None
        return Response(content=payload, media_type="application/json")

    return app
