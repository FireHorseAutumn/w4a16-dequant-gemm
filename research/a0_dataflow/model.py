from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Any


def _positive(name: str, value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class GemmShape:
    m: int
    n: int
    k: int

    def __post_init__(self) -> None:
        for name, value in (("m", self.m), ("n", self.n), ("k", self.k)):
            _positive(name, value)

    @property
    def macs(self) -> int:
        return self.m * self.n * self.k

    def as_dict(self) -> dict[str, int]:
        return {"m": self.m, "n": self.n, "k": self.k}


@dataclass(frozen=True)
class AttentionShape:
    h: int
    s: int
    d: int

    def __post_init__(self) -> None:
        for name, value in (("h", self.h), ("s", self.s), ("d", self.d)):
            _positive(name, value)

    @property
    def macs(self) -> int:
        return 2 * self.h * self.s * self.d

    def as_dict(self) -> dict[str, int]:
        return {"h": self.h, "s": self.s, "d": self.d}


@dataclass(frozen=True)
class PackedFormat:
    name: str
    group_size: int
    scale_bytes: int
    element_encoding: str
    scale_encoding: str
    asymmetric_zero_points: bool = False

    def __post_init__(self) -> None:
        _positive("group_size", self.group_size)
        _positive("scale_bytes", self.scale_bytes)
        if self.group_size % 8:
            raise ValueError("group_size must be a multiple of eight")


W4A16 = PackedFormat("W4A16", 128, 2, "4-bit affine codes", "FP16")
MXFP4 = PackedFormat("MXFP4", 32, 1, "E2M1 codes", "E8M0")


@dataclass(frozen=True)
class Traffic:
    hbm_read_bytes: int
    hbm_write_bytes: int
    local_read_bytes: int = 0
    local_write_bytes: int = 0

    def __post_init__(self) -> None:
        for name, value in self.as_dict().items():
            if value < 0:
                raise ValueError(f"{name} cannot be negative")

    @property
    def hbm_total_bytes(self) -> int:
        return self.hbm_read_bytes + self.hbm_write_bytes

    @property
    def local_total_bytes(self) -> int:
        return self.local_read_bytes + self.local_write_bytes

    def as_dict(self) -> dict[str, int]:
        return {
            "hbm_read_bytes": self.hbm_read_bytes,
            "hbm_write_bytes": self.hbm_write_bytes,
            "hbm_total_bytes": self.hbm_total_bytes,
            "local_read_bytes": self.local_read_bytes,
            "local_write_bytes": self.local_write_bytes,
            "local_total_bytes": self.local_total_bytes,
        }


@dataclass(frozen=True)
class LatencyModel:
    hbm_bytes_per_ns: float = 1000.0
    local_bytes_per_ns: float = 4000.0
    macs_per_partition_ns: float = 2000.0
    dequant_elements_per_ns: float = 2000.0
    stage_latency_ns: float = 2000.0
    broadcast_latency_ns: float = 500.0
    sram_bytes_per_partition: int = 512 * 1024

    def __post_init__(self) -> None:
        for name in (
            "hbm_bytes_per_ns",
            "local_bytes_per_ns",
            "macs_per_partition_ns",
            "dequant_elements_per_ns",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("stage_latency_ns", "broadcast_latency_ns"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} cannot be negative")
        _positive("sram_bytes_per_partition", self.sram_bytes_per_partition)

    def as_dict(self) -> dict[str, float | int]:
        return {
            "hbm_bytes_per_ns": self.hbm_bytes_per_ns,
            "local_bytes_per_ns": self.local_bytes_per_ns,
            "macs_per_partition_ns": self.macs_per_partition_ns,
            "dequant_elements_per_ns": self.dequant_elements_per_ns,
            "stage_latency_ns": self.stage_latency_ns,
            "broadcast_latency_ns": self.broadcast_latency_ns,
            "sram_bytes_per_partition": self.sram_bytes_per_partition,
        }


def packed_weight_components(
    shape: GemmShape,
    fmt: PackedFormat,
    *,
    asymmetric: bool = False,
) -> dict[str, int]:
    codes = shape.n * ceil(shape.k / 8) * 4
    scales = shape.n * ceil(shape.k / fmt.group_size) * fmt.scale_bytes
    zero_points = scales if asymmetric else 0
    return {
        "codes_bytes": codes,
        "scales_bytes": scales,
        "zero_points_bytes": zero_points,
        "total_bytes": codes + scales + zero_points,
    }


def _format_dict(fmt: PackedFormat, asymmetric: bool) -> dict[str, Any]:
    return {
        "name": fmt.name,
        "element_encoding": fmt.element_encoding,
        "scale_encoding": fmt.scale_encoding,
        "group_size": fmt.group_size,
        "asymmetric_zero_points": asymmetric,
    }


def _stage_ns(
    traffic_bytes_hbm: int,
    traffic_bytes_local: int,
    work_items: int,
    model: LatencyModel,
    *,
    dequant: bool = False,
) -> float:
    work_rate = model.dequant_elements_per_ns if dequant else model.macs_per_partition_ns
    return max(
        traffic_bytes_hbm / model.hbm_bytes_per_ns,
        traffic_bytes_local / model.local_bytes_per_ns,
        work_items / work_rate,
    )


def two_pass_gemm(shape: GemmShape, fmt: PackedFormat, model: LatencyModel, *, asymmetric: bool = False) -> dict[str, Any]:
    packed = packed_weight_components(shape, fmt, asymmetric=asymmetric)
    x_bytes = 2 * shape.m * shape.k
    w16_bytes = 2 * shape.n * shape.k
    y_bytes = 2 * shape.m * shape.n
    traffic = Traffic(
        hbm_read_bytes=packed["total_bytes"] + w16_bytes + x_bytes,
        hbm_write_bytes=w16_bytes + y_bytes,
    )
    dequant_ns = model.stage_latency_ns + _stage_ns(
        packed["total_bytes"] + w16_bytes,
        0,
        shape.n * shape.k,
        model,
        dequant=True,
    )
    gemm_ns = model.stage_latency_ns + _stage_ns(w16_bytes + x_bytes + y_bytes, 0, shape.macs, model)
    return {
        "dataflow": "two_pass",
        "shape": shape.as_dict(),
        "format": _format_dict(fmt, asymmetric),
        "packed_weights": packed,
        "traffic": traffic.as_dict(),
        "scratch_bytes": w16_bytes,
        "dependency_latency_ns": dequant_ns + gemm_ns,
        "stages": {"dequant_ns": dequant_ns, "gemm_ns": gemm_ns},
        "latency_model_valid": True,
    }


def fused_gemm(shape: GemmShape, fmt: PackedFormat, model: LatencyModel, *, asymmetric: bool = False) -> dict[str, Any]:
    packed = packed_weight_components(shape, fmt, asymmetric=asymmetric)
    x_bytes = 2 * shape.m * shape.k
    y_bytes = 2 * shape.m * shape.n
    traffic = Traffic(
        hbm_read_bytes=packed["total_bytes"] + x_bytes,
        hbm_write_bytes=y_bytes,
    )
    latency_ns = model.stage_latency_ns + _stage_ns(traffic.hbm_total_bytes, 0, shape.macs, model)
    return {
        "dataflow": "fused",
        "shape": shape.as_dict(),
        "format": _format_dict(fmt, asymmetric),
        "packed_weights": packed,
        "traffic": traffic.as_dict(),
        "scratch_bytes": 0,
        "dependency_latency_ns": latency_ns,
        "stages": {"fused_ns": latency_ns},
        "latency_model_valid": True,
    }


def partitioned_gemm(
    shape: GemmShape,
    fmt: PackedFormat,
    partitions: int,
    model: LatencyModel,
    *,
    broadcast_activations: bool = True,
    asymmetric: bool = False,
) -> dict[str, Any]:
    _positive("partitions", partitions)
    columns = [min(ceil(shape.n / partitions), shape.n - start) for start in range(0, shape.n, ceil(shape.n / partitions))]
    while len(columns) < partitions:
        columns.append(0)
    max_columns = max(columns)
    x_bytes = 2 * shape.m * shape.k
    packed_shards = []
    for width in columns:
        if width:
            packed_shards.append(packed_weight_components(GemmShape(shape.m, width, shape.k), fmt, asymmetric=asymmetric))
        else:
            packed_shards.append({"total_bytes": 0})
    packed_total = sum(shard["total_bytes"] for shard in packed_shards)
    output_shards = [2 * shape.m * width for width in columns]
    hbm_activation_bytes = x_bytes if broadcast_activations else partitions * x_bytes
    traffic = Traffic(
        hbm_read_bytes=packed_total + hbm_activation_bytes,
        hbm_write_bytes=2 * shape.m * shape.n,
        local_read_bytes=partitions * x_bytes + packed_total + 2 * shape.m * shape.n,
        local_write_bytes=partitions * x_bytes + packed_total + 2 * shape.m * shape.n,
    )
    scratch_shards = [x_bytes + shard["total_bytes"] + output for shard, output in zip(packed_shards, output_shards)]
    max_scratch = max(scratch_shards)
    fits_local = max_scratch <= model.sram_bytes_per_partition
    hbm_total = traffic.hbm_read_bytes + traffic.hbm_write_bytes
    local_total = traffic.local_read_bytes + traffic.local_write_bytes
    stage_ns = _stage_ns(hbm_total, local_total, shape.m * max_columns * shape.k, model)
    latency_ns = model.stage_latency_ns + model.broadcast_latency_ns + stage_ns if fits_local else None
    padded_columns = ceil(shape.n / partitions) * partitions
    return {
        "dataflow": "partitioned_tensor_array",
        "shape": shape.as_dict(),
        "format": _format_dict(fmt, asymmetric),
        "partitions": partitions,
        "columns_per_partition": columns,
        "active_partition_fraction": len([width for width in columns if width]) / partitions,
        "padded_occupancy": shape.n / padded_columns,
        "broadcast_activations": broadcast_activations,
        "packed_weights": {
            "total_bytes": packed_total,
            "max_shard_bytes": max(shard["total_bytes"] for shard in packed_shards),
        },
        "traffic": traffic.as_dict(),
        "scratch_bytes_per_partition_max": max_scratch,
        "sram_bytes_per_partition": model.sram_bytes_per_partition,
        "latency_model_valid": fits_local,
        "dependency_latency_ns": latency_ns,
        "stages": {"partitioned_ns": latency_ns},
    }


def cache_components(
    shape: AttentionShape,
    cache_format: str,
    *,
    group_size: int = 128,
    asymmetric: bool = False,
) -> dict[str, int | str]:
    _positive("group_size", group_size)
    if group_size % 8:
        raise ValueError("group_size must be a multiple of eight")
    if cache_format == "FP16":
        codes = 2 * shape.h * shape.s * shape.d
        scales = 0
        encoding = "FP16 K and V"
    elif cache_format == "W4A16":
        codes = shape.h * shape.s * ceil(shape.d / 8) * 4
        scales = shape.h * shape.s * ceil(shape.d / group_size) * 2
        encoding = "4-bit affine K and V with FP16 scales"
    elif cache_format == "FP8_E4M3":
        codes = shape.h * shape.s * shape.d
        scales = shape.h * shape.s * ceil(shape.d / group_size) * 2
        encoding = "E4M3 K and V with FP16 scales"
    else:
        raise ValueError(f"unsupported cache format: {cache_format}")
    zero_points = scales if asymmetric and cache_format == "W4A16" else 0
    return {
        "name": cache_format,
        "encoding": encoding,
        "group_size": group_size if cache_format != "FP16" else 0,
        "asymmetric_zero_points": asymmetric and cache_format == "W4A16",
        "codes_bytes": 2 * codes,
        "scales_bytes": 2 * scales,
        "zero_points_bytes": 2 * zero_points,
        "total_bytes": 2 * (codes + scales + zero_points),
    }


def split_attention_scratch_bytes(shape: AttentionShape, tile_size: int = 256) -> int:
    _positive("tile_size", tile_size)
    tiles = ceil(shape.s / tile_size)
    return shape.h * tiles * (shape.d + 2) * 4


def attention_dataflow(
    shape: AttentionShape,
    cache_format: str,
    model: LatencyModel,
    *,
    split: bool,
    tile_size: int = 256,
    group_size: int = 128,
    asymmetric: bool = False,
) -> dict[str, Any]:
    cache = cache_components(shape, cache_format, group_size=group_size, asymmetric=asymmetric)
    query_output_bytes = 2 * shape.h * shape.d
    scratch = split_attention_scratch_bytes(shape, tile_size) if split else 0
    local_scratch = 0 if split else 4 * shape.h * shape.s + query_output_bytes
    traffic = Traffic(
        hbm_read_bytes=int(cache["total_bytes"]) + query_output_bytes + scratch,
        hbm_write_bytes=query_output_bytes + scratch,
        local_read_bytes=local_scratch,
        local_write_bytes=local_scratch,
    )
    fits_local = local_scratch <= model.sram_bytes_per_partition
    work = shape.macs
    if split:
        phase1_ns = model.stage_latency_ns + _stage_ns(
            int(cache["total_bytes"]) + query_output_bytes + scratch,
            0,
            work,
            model,
        )
        tiles = ceil(shape.s / tile_size)
        phase2_ns = model.stage_latency_ns + _stage_ns(scratch + query_output_bytes, 0, shape.h * tiles * shape.d, model)
        latency_ns = phase1_ns + phase2_ns
        stages = {"phase1_ns": phase1_ns, "phase2_ns": phase2_ns}
    else:
        latency_ns = model.stage_latency_ns + _stage_ns(
            traffic.hbm_read_bytes + traffic.hbm_write_bytes,
            traffic.local_read_bytes + traffic.local_write_bytes,
            work,
            model,
        ) if fits_local else None
        stages = {"monolithic_ns": latency_ns}
    return {
        "dataflow": "split_attention" if split else "monolithic_attention",
        "shape": shape.as_dict(),
        "cache_format": cache,
        "tile_size": tile_size if split else 0,
        "traffic": traffic.as_dict(),
        "scratch_bytes": scratch if split else local_scratch,
        "scratch_level": "HBM partials" if split else "local scores and query",
        "latency_model_valid": fits_local,
        "dependency_latency_ns": latency_ns,
        "stages": stages,
    }


def check_fused_elimination(shape: GemmShape, two_pass: dict[str, Any], fused: dict[str, Any]) -> None:
    two_pass_total = two_pass["traffic"]["hbm_read_bytes"] + two_pass["traffic"]["hbm_write_bytes"]
    fused_total = fused["traffic"]["hbm_read_bytes"] + fused["traffic"]["hbm_write_bytes"]
    expected = 4 * shape.n * shape.k
    observed = two_pass_total - fused_total
    if observed != expected:
        raise ValueError(f"weight round trip mismatch: observed {observed}, expected {expected}")


def check_attention_scratch(shape: AttentionShape, report: dict[str, Any], tile_size: int = 256) -> None:
    expected = split_attention_scratch_bytes(shape, tile_size)
    if report["scratch_bytes"] != expected:
        raise ValueError(f"attention scratch mismatch: observed {report['scratch_bytes']}, expected {expected}")
