"""Memory, disk, pilot-scaling, and europe-west4 GCP credit cost sizing for 242.16M x 768d.

All GCP rates are europe-west4 on-demand estimates (730 h/month, checked 2027-01-01).
LanceDB latency and monthly compute figures are explicitly marked as unmeasured hypotheses
until verified in the 5-10M pilot.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, NonNegativeFloat, PositiveFloat, PositiveInt

FULL_CORPUS_PAPERS = 242_155_097
DIM = 768
HOURS_PER_MONTH = 730.0
GIB_TO_GB = 1.073741824

# Verified europe-west4 on-demand GCP rates (USD, 730 h/mo).
PRICE_C4A_HIGHMEM_4_LSSD_HR = 0.2974  # 4 ARM vCPU, 32 GiB RAM, 375 GiB Local NVMe
PRICE_C4A_HIGHMEM_4_HR = 0.2487  # 4 ARM vCPU, 32 GiB RAM, no Local SSD
PRICE_C4A_HIGHMEM_8_LSSD_HR = 0.5948  # 8 ARM vCPU, 64 GiB RAM, 750 GiB Local NVMe
PRICE_C4A_HIGHMEM_16_LSSD_HR = 1.1896  # 16 ARM vCPU, 128 GiB RAM, 1,500 GiB Local NVMe
PRICE_E2_HIGHMEM_4_HR = 0.1990  # 4 x86 vCPU, 32 GiB RAM
PRICE_E2_HIGHMEM_8_HR = 0.3980  # 8 x86 vCPU, 64 GiB RAM
PRICE_PD_SSD_GIB_MO = 0.187
PRICE_HYPERDISK_BALANCED_GIB_MO = 0.080
PRICE_HYPERDISK_EXTRA_IOPS_HR = 0.000006849  # Above 3,000 baseline IOPS
PRICE_HYPERDISK_EXTRA_MBPS_HR = 0.000054795  # Above 140 MB/s baseline throughput
PRICE_GCS_STANDARD_GB_MO = 0.020

# Per-point component sizes (bytes) for 768d vectors (from Vector Storage Plan section 8).
BYTES_CODE_1BIT = 108.0
BYTES_CODE_1_5BIT = 152.0
BYTES_CODE_2BIT = 200.0
BYTES_ORIG_TURBO8 = 772.0
BYTES_ORIG_TURBO4 = 388.0
BYTES_ORIG_FP16 = 1536.0
BYTES_ID_TRACKER = 52.0
BYTES_HNSW_M16 = 148.0
BYTES_PAYLOAD_INDEX = 92.0
BYTES_LIST_MAPS_GB = 2.0  # In-RAM dictionary maps for keyword list fields (fields, archetypes)
FIXED_OS_AND_RUNTIME_GB = 4.0  # Qdrant process + OS + sidecar query encoder overhead

type EvidenceStatus = Literal["verified_math", "unmeasured_hypothesis"]
type CodeBits = Literal["bits1", "bits1_5", "bits2", "ivf_rq_2bit", "ivf_rq_4bit"]
type Tier = Literal["pinned", "cached", "cold", "object_store"]


class ArchitectureSizing(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    engine: Literal["qdrant", "lancedb"]
    machine_type: str
    disk_spec: str
    ram_gib: PositiveFloat
    disk_gb: PositiveFloat
    code_bits: CodeBits
    codes_tier: Tier
    original_format: Literal["turbo8", "turbo4", "float16", "int8_gcs"]
    pinned_gb: NonNegativeFloat
    page_cache_gb: float
    id_tracker_gb: NonNegativeFloat
    index_disk_gb: NonNegativeFloat
    index_with_merge_headroom_gb: NonNegativeFloat
    fits_ram_without_code_eviction: bool
    fits_disk_with_merges: bool
    fits_full_local_snapshot: bool
    monthly_compute_usd: NonNegativeFloat
    monthly_storage_usd: NonNegativeFloat
    monthly_total_usd: NonNegativeFloat
    monthly_total_max_usd: NonNegativeFloat | None = None
    status: EvidenceStatus
    notes: str


class PilotContainerPlan(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    target_name: str
    pilot_papers: PositiveInt
    full_papers: PositiveInt
    scale_ratio: PositiveFloat
    target_ram_gib: PositiveFloat
    proportional_ram_gib: PositiveFloat
    recommended_container_ram_gib: PositiveFloat
    estimated_index_disk_gb: NonNegativeFloat
    estimated_peak_disk_with_merges_gb: NonNegativeFloat
    estimated_raw_shards_gb: NonNegativeFloat
    fits_host_free_disk: bool
    host_free_disk_gb: PositiveFloat


def _gb(papers: int, bytes_per_point: float) -> float:
    return (papers * bytes_per_point) / 1e9


def _qdrant_sizing(
    *,
    name: str,
    machine_type: str,
    disk_spec: str,
    ram_gib: float,
    disk_gib: float,
    code_bits: Literal["bits1", "bits1_5", "bits2"],
    codes_tier: Literal["pinned", "cached"],
    original_format: Literal["turbo8", "turbo4", "float16"],
    monthly_compute_usd: float,
    monthly_storage_usd: float,
    notes: str,
) -> ArchitectureSizing:
    code_bpp = {
        "bits1": BYTES_CODE_1BIT,
        "bits1_5": BYTES_CODE_1_5BIT,
        "bits2": BYTES_CODE_2BIT,
    }[code_bits]
    orig_bpp = {
        "turbo8": BYTES_ORIG_TURBO8,
        "turbo4": BYTES_ORIG_TURBO4,
        "float16": BYTES_ORIG_FP16,
    }[original_format]

    codes_gb = _gb(FULL_CORPUS_PAPERS, code_bpp)
    orig_gb = _gb(FULL_CORPUS_PAPERS, orig_bpp)
    id_tracker_gb = _gb(FULL_CORPUS_PAPERS, BYTES_ID_TRACKER)
    hnsw_gb = _gb(FULL_CORPUS_PAPERS, BYTES_HNSW_M16)
    payload_gb = _gb(FULL_CORPUS_PAPERS, BYTES_PAYLOAD_INDEX)

    ram_gb = ram_gib * GIB_TO_GB
    disk_gb = disk_gib * GIB_TO_GB

    pinned_codes = codes_gb if codes_tier == "pinned" else 0.0
    pinned_gb = pinned_codes + BYTES_LIST_MAPS_GB + FIXED_OS_AND_RUNTIME_GB
    page_cache_gb = ram_gb - pinned_gb

    index_disk_gb = codes_gb + orig_gb + id_tracker_gb + hnsw_gb + payload_gb
    merge_disk_gb = index_disk_gb * 1.20
    snapshot_disk_gb = index_disk_gb * 2.0

    total_usd = monthly_compute_usd + monthly_storage_usd
    return ArchitectureSizing(
        name=name,
        engine="qdrant",
        machine_type=machine_type,
        disk_spec=disk_spec,
        ram_gib=ram_gib,
        disk_gb=round(disk_gb, 1),
        code_bits=code_bits,
        codes_tier=codes_tier,
        original_format=original_format,
        pinned_gb=round(pinned_gb, 1),
        page_cache_gb=round(page_cache_gb, 1),
        id_tracker_gb=round(id_tracker_gb, 1),
        index_disk_gb=round(index_disk_gb, 1),
        index_with_merge_headroom_gb=round(merge_disk_gb, 1),
        fits_ram_without_code_eviction=(codes_tier == "pinned" and page_cache_gb >= 2.0),
        fits_disk_with_merges=(merge_disk_gb <= disk_gb),
        fits_full_local_snapshot=(snapshot_disk_gb <= disk_gb),
        monthly_compute_usd=round(monthly_compute_usd, 1),
        monthly_storage_usd=round(monthly_storage_usd, 1),
        monthly_total_usd=round(total_usd, 1),
        status="verified_math",
        notes=notes,
    )


def all_architecture_sizings() -> list[ArchitectureSizing]:
    """Compare 32 GiB Qdrant, 64 GiB Qdrant, 128 GiB Qdrant, and LanceDB IVF_RQ for 242.16M."""
    gcs_snapshot_321gb = 321.0 * PRICE_GCS_STANDARD_GB_MO
    gcs_snapshot_228gb = 228.0 * PRICE_GCS_STANDARD_GB_MO
    boot_20g = 20.0 * PRICE_HYPERDISK_BALANCED_GIB_MO

    hyperdisk_500_base = 500.0 * PRICE_HYPERDISK_BALANCED_GIB_MO
    hyperdisk_500_15k_iops = (
        hyperdisk_500_base
        + (15_000 - 3_000) * PRICE_HYPERDISK_EXTRA_IOPS_HR * HOURS_PER_MONTH
        + (350 - 140) * PRICE_HYPERDISK_EXTRA_MBPS_HR * HOURS_PER_MONTH
    )

    c4a_4_lssd_mo = PRICE_C4A_HIGHMEM_4_LSSD_HR * HOURS_PER_MONTH
    c4a_4_mo = PRICE_C4A_HIGHMEM_4_HR * HOURS_PER_MONTH
    e2_4_mo = PRICE_E2_HIGHMEM_4_HR * HOURS_PER_MONTH
    e2_8_mo = PRICE_E2_HIGHMEM_8_HR * HOURS_PER_MONTH
    c4a_8_lssd_mo = PRICE_C4A_HIGHMEM_8_LSSD_HR * HOURS_PER_MONTH
    c4a_16_lssd_mo = PRICE_C4A_HIGHMEM_16_LSSD_HR * HOURS_PER_MONTH

    return [
        _qdrant_sizing(
            name="qdrant_32g_c4a_lssd_1bit_turbo8",
            machine_type="c4a-highmem-4-lssd",
            disk_spec="375 GiB Local NVMe (ephemeral) + GCS snapshot",
            ram_gib=32.0,
            disk_gib=375.0,
            code_bits="bits1",
            codes_tier="pinned",
            original_format="turbo8",
            monthly_compute_usd=c4a_4_lssd_mo,
            monthly_storage_usd=boot_20g + gcs_snapshot_321gb,
            notes=(
                "1-bit codes pinned (~26.2 GB) leave ~2.2 GB page cache after fixed overhead; "
                "375 GiB NVMe fits turbo8 index + merges (~385 GB vs 403 GB) with no full local "
                "snapshot (must snapshot shard-by-shard to GCS). Watch 1-bit Granite recall."
            ),
        ),
        _qdrant_sizing(
            name="qdrant_32g_c4a_lssd_1_5bit_evictable_turbo4",
            machine_type="c4a-highmem-4-lssd",
            disk_spec="375 GiB Local NVMe (ephemeral) + GCS snapshot",
            ram_gib=32.0,
            disk_gib=375.0,
            code_bits="bits1_5",
            codes_tier="cached",
            original_format="turbo4",
            monthly_compute_usd=c4a_4_lssd_mo,
            monthly_storage_usd=boot_20g + gcs_snapshot_228gb,
            notes=(
                "Evictable 1.5-bit codes (cached tier) + turbo4 originals cut index to ~228 GB, "
                "fitting 375 GiB NVMe with generous merge headroom. Cold/filtered p95 expected "
                "300 ms-1 s+ due to NVMe paging of codes and HNSW; verify turbo4 recall on Granite."
            ),
        ),
        _qdrant_sizing(
            name="qdrant_32g_e2_pdssd_500g_1_5bit_evictable",
            machine_type="e2-highmem-4",
            disk_spec="500 GiB pd-ssd (persistent, ~15k IOPS)",
            ram_gib=32.0,
            disk_gib=500.0,
            code_bits="bits1_5",
            codes_tier="cached",
            original_format="turbo8",
            monthly_compute_usd=e2_4_mo,
            monthly_storage_usd=500.0 * PRICE_PD_SSD_GIB_MO + gcs_snapshot_321gb,
            notes=(
                "Persistent x86 VM matching existing Infra images; 500 GiB pd-ssd fits ~321 GB "
                "turbo8 index + merges (~385 GB) but leaves no room for a full local snapshot "
                "alongside it. Evictable 1.5-bit codes + cold HNSW expect slower cold/filtered p95."
            ),
        ),
        _qdrant_sizing(
            name="qdrant_32g_c4a_hyperdisk_500g_1_5bit_evictable",
            machine_type="c4a-highmem-4",
            disk_spec="500 GiB hyperdisk-balanced (15k IOPS, 350 MB/s)",
            ram_gib=32.0,
            disk_gib=500.0,
            code_bits="bits1_5",
            codes_tier="cached",
            original_format="turbo8",
            monthly_compute_usd=c4a_4_mo,
            monthly_storage_usd=boot_20g + hyperdisk_500_15k_iops + gcs_snapshot_321gb,
            notes=(
                "Persistent ARM alternative to -lssd (~$222/mo at 3k baseline IOPS, ~$290/mo at "
                "15k IOPS); survives VM stop/start without 30-60 min snapshot restore."
            ),
        ),
        _qdrant_sizing(
            name="qdrant_64g_e2_pdssd_500g_1_5bit_turbo8",
            machine_type="e2-highmem-8",
            disk_spec="500 GiB pd-ssd (persistent, ~15k IOPS) + GCS snapshot",
            ram_gib=64.0,
            disk_gib=500.0,
            code_bits="bits1_5",
            codes_tier="pinned",
            original_format="turbo8",
            monthly_compute_usd=e2_8_mo,
            monthly_storage_usd=500.0 * PRICE_PD_SSD_GIB_MO + gcs_snapshot_321gb,
            notes=(
                "Persistent amd64 VM matching existing Infra pipelines digest (~$390/mo); 1.5-bit "
                "codes pinned (~36.8 GB) leave ~26 GB page cache, and VM can be resized down to "
                "e2-highmem-4 (32 GiB, ~$245/mo) without rebuilding the disk."
            ),
        ),
        _qdrant_sizing(
            name="qdrant_64g_c4a_lssd_1_5bit_turbo8",
            machine_type="c4a-highmem-8-lssd",
            disk_spec="750 GiB Local NVMe (ephemeral) + GCS snapshot",
            ram_gib=64.0,
            disk_gib=750.0,
            code_bits="bits1_5",
            codes_tier="pinned",
            original_format="turbo8",
            monthly_compute_usd=c4a_8_lssd_mo,
            monthly_storage_usd=boot_20g + gcs_snapshot_321gb,
            notes=(
                "Baseline Qdrant target: 1.5-bit codes pinned (~36.8 GB) leave ~26 GB page cache "
                "(~12.6 GB cached ID tracker + ~13 GB hot HNSW/payloads). 750 GiB NVMe fits "
                "turbo8 index, merges, and one full local snapshot (~642 GB of 805 GB)."
            ),
        ),
        _qdrant_sizing(
            name="qdrant_128g_c4a_lssd_2bit_turbo8",
            machine_type="c4a-highmem-16-lssd",
            disk_spec="1,500 GiB Local NVMe (ephemeral) + GCS snapshot",
            ram_gib=128.0,
            disk_gib=1500.0,
            code_bits="bits2",
            codes_tier="pinned",
            original_format="turbo8",
            monthly_compute_usd=c4a_16_lssd_mo,
            monthly_storage_usd=boot_20g + gcs_snapshot_321gb,
            notes="Fallback only if 32 GiB and 64 GiB fail latency or recall gates at full scale.",
        ),
        ArchitectureSizing(
            name="lancedb_ivf_rq_2bit_gcs",
            engine="lancedb",
            machine_type="Cloud Run / tiny NVMe cache node",
            disk_spec="GCS Standard + small local NVMe/RAM cache",
            ram_gib=8.0,
            disk_gb=300.0,
            code_bits="ivf_rq_2bit",
            codes_tier="object_store",
            original_format="int8_gcs",
            pinned_gb=0.5,  # IVF centroids (~0.2 GB) + runtime
            page_cache_gb=7.5,
            id_tracker_gb=0.0,
            index_disk_gb=round(_gb(FULL_CORPUS_PAPERS, 200.0 + 772.0 + 60.0), 1),
            index_with_merge_headroom_gb=round(_gb(FULL_CORPUS_PAPERS, 200.0 + 772.0 + 60.0), 1),
            fits_ram_without_code_eviction=True,
            fits_disk_with_merges=True,
            fits_full_local_snapshot=True,
            monthly_compute_usd=10.0,
            monthly_storage_usd=round(_gb(FULL_CORPUS_PAPERS, 260.0) * PRICE_GCS_STANDARD_GB_MO, 1),
            monthly_total_usd=15.0,
            monthly_total_max_usd=55.0,
            status="unmeasured_hypothesis",
            notes=(
                "Hypothesis only ($15-$55/mo on Cloud Run; ~$70-$150/mo with dedicated NVMe cache "
                "VM). Unmeasured at 10M+ with real Granite anisotropy and selective metadata "
                "filters; test in 5-10M pilot before trusting latency or cost claims."
            ),
        ),
        ArchitectureSizing(
            name="lancedb_ivf_rq_4bit_gcs",
            engine="lancedb",
            machine_type="Cloud Run / tiny NVMe cache node",
            disk_spec="GCS Standard + small local NVMe/RAM cache",
            ram_gib=8.0,
            disk_gb=380.0,
            code_bits="ivf_rq_4bit",
            codes_tier="object_store",
            original_format="int8_gcs",
            pinned_gb=0.5,
            page_cache_gb=7.5,
            id_tracker_gb=0.0,
            index_disk_gb=round(_gb(FULL_CORPUS_PAPERS, 392.0 + 772.0 + 60.0), 1),
            index_with_merge_headroom_gb=round(_gb(FULL_CORPUS_PAPERS, 392.0 + 772.0 + 60.0), 1),
            fits_ram_without_code_eviction=True,
            fits_disk_with_merges=True,
            fits_full_local_snapshot=True,
            monthly_compute_usd=15.0,
            monthly_storage_usd=round(_gb(FULL_CORPUS_PAPERS, 452.0) * PRICE_GCS_STANDARD_GB_MO, 1),
            monthly_total_usd=25.0,
            monthly_total_max_usd=65.0,
            status="unmeasured_hypothesis",
            notes=(
                "4-bit Extended RaBitQ hypothesis: higher recall without refine step, ~2x code "
                "bytes vs 2-bit. Must measure cold GCS partition reads and selective filter p95."
            ),
        ),
    ]


def compute_pilot_plan(
    *,
    target_name: str,
    target_ram_gib: float,
    pilot_papers: int = 10_000_000,
    host_free_disk_gb: float = 20.0,
    fixed_container_overhead_gib: float = 0.25,
    bytes_per_point_index: float = 1326.0,
    stream_shards: bool = True,
) -> PilotContainerPlan:
    """Scale a full 242.16M RAM target down to a 5-10M pilot container cgroup limit."""
    ratio = pilot_papers / FULL_CORPUS_PAPERS
    proportional_ram = target_ram_gib * ratio
    # Fixed process baseline (Qdrant/LanceDB binary + HTTP/gRPC stack) does not scale down to zero.
    recommended_ram = proportional_ram + fixed_container_overhead_gib
    index_gb = (pilot_papers * bytes_per_point_index) / 1e9
    peak_disk_gb = index_gb * 1.25  # Merge + per-shard snapshot scratch headroom
    # 100k papers/shard, ~170 MB compressed ok-emb-v1 parquet per shard if kept on disk.
    raw_shards_gb = 0.35 if stream_shards else (pilot_papers / 100_000.0) * 0.170
    # Leave >= 25% of free space (and >= 5 GB) untouched so the host root filesystem never fills.
    usable_disk_gb = max(0.0, min(host_free_disk_gb * 0.75, host_free_disk_gb - 5.0))
    fits_disk = (peak_disk_gb + raw_shards_gb) <= usable_disk_gb
    return PilotContainerPlan(
        target_name=target_name,
        pilot_papers=pilot_papers,
        full_papers=FULL_CORPUS_PAPERS,
        scale_ratio=round(ratio, 5),
        target_ram_gib=target_ram_gib,
        proportional_ram_gib=round(proportional_ram, 2),
        recommended_container_ram_gib=round(recommended_ram, 2),
        estimated_index_disk_gb=round(index_gb, 2),
        estimated_peak_disk_with_merges_gb=round(peak_disk_gb, 2),
        estimated_raw_shards_gb=round(raw_shards_gb, 2),
        fits_host_free_disk=fits_disk,
        host_free_disk_gb=host_free_disk_gb,
    )


def format_sizing_table(sizings: list[ArchitectureSizing]) -> str:
    lines = [
        f"{'architecture':44} {'RAM':>5} {'pin':>5} {'cache':>6} {'idxGB':>6} "
        f"{'snap?':>5} {'$/mo':>10}  status"
    ]
    for s in sizings:
        cost = (
            f"${s.monthly_total_usd:.0f}-${s.monthly_total_max_usd:.0f}"
            if s.monthly_total_max_usd is not None
            else f"${s.monthly_total_usd:.0f}"
        )
        snap = "yes" if s.fits_full_local_snapshot else "shard"
        lines.append(
            f"{s.name:44} {s.ram_gib:4.0f}G {s.pinned_gb:4.1f}G {s.page_cache_gb:5.1f}G "
            f"{s.index_disk_gb:5.0f}G {snap:>5} {cost:>10}  {s.status}"
        )
    return "\n".join(lines)
