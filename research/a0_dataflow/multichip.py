from __future__ import annotations

import json
from dataclasses import dataclass
from math import ceil
from typing import Any, Callable, Sequence


SCHEMA_VERSION = 1
ACCUMULATOR_BITS = 512
ACCUMULATOR_BYTES = ACCUMULATOR_BITS // 8


def _integer(name: str, value: int, minimum: int = 0) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def encode_message(message: dict[str, Any]) -> bytes:
    return (json.dumps(message, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def decode_message(payload: bytes) -> dict[str, Any]:
    message = json.loads(payload.decode("utf-8"))
    if not isinstance(message, dict):
        raise ValueError("wire message must be a JSON object")
    return message


def _decode_fp16(bits: int) -> tuple[int, int]:
    _integer("FP16 bits", bits)
    if bits > 0xFFFF:
        raise ValueError("FP16 bits must fit in 16 bits")
    sign = -1 if bits & 0x8000 else 1
    exponent = (bits >> 10) & 0x1F
    fraction = bits & 0x03FF
    if exponent == 0x1F:
        raise ValueError("the functional device accepts only finite FP16 inputs")
    if exponent == 0:
        return sign * fraction, -24
    return sign * (1024 + fraction), exponent - 25


def _decode_mxfp4(code: int, scale: int) -> tuple[int, int]:
    _integer("MXFP4 code", code)
    _integer("MXFP4 scale", scale)
    if code > 0x0F:
        raise ValueError("MXFP4 code must fit in four bits")
    if scale == 0xFF:
        raise ValueError("MXFP4 scale 0xFF is NaN and is not a device input")
    if scale > 0xFF:
        raise ValueError("MXFP4 scale must fit in eight bits")
    magnitude = code & 0x07
    mantissas = (0, 1, 1, 3, 1, 3, 1, 3)
    exponent_offsets = (0, -1, 0, -1, 1, 0, 2, 1)
    coefficient = mantissas[magnitude]
    if code & 0x08:
        coefficient = -coefficient
    return coefficient, scale - 127 + exponent_offsets[magnitude]


def _validate_accumulator(coefficient: int, exponent: int) -> None:
    _integer("accumulator exponent", exponent, -(1 << 31))
    if exponent >= 1 << 31:
        raise ValueError("accumulator exponent exceeds signed 32-bit range")
    if not -(1 << (ACCUMULATOR_BITS - 1)) <= coefficient < 1 << (ACCUMULATOR_BITS - 1):
        raise ValueError("signed 512-bit accumulator overflow")


def canonical_accumulator(coefficient: int, exponent: int) -> Accumulator:
    _validate_accumulator(coefficient, exponent)
    if coefficient == 0:
        return Accumulator(0, 0)
    trailing = (abs(coefficient) & -abs(coefficient)).bit_length() - 1
    coefficient >>= trailing
    exponent += trailing
    _validate_accumulator(coefficient, exponent)
    return Accumulator(coefficient, exponent)


@dataclass(frozen=True)
class Accumulator:
    coefficient: int
    exponent: int

    def __post_init__(self) -> None:
        _validate_accumulator(self.coefficient, self.exponent)

    def as_dict(self) -> dict[str, Any]:
        return {
            "coefficient_hex": self.coefficient.to_bytes(ACCUMULATOR_BYTES, "little", signed=True).hex(),
            "exponent": self.exponent,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Accumulator:
        raw = bytes.fromhex(value["coefficient_hex"])
        if len(raw) != ACCUMULATOR_BYTES:
            raise ValueError("accumulator coefficient must contain exactly 64 bytes")
        coefficient = int.from_bytes(raw, "little", signed=True)
        return canonical_accumulator(coefficient, value["exponent"])


@dataclass(frozen=True)
class FP16Activations:
    m: int
    k: int
    words: tuple[int, ...]

    def __post_init__(self) -> None:
        _integer("m", self.m, 1)
        _integer("k", self.k, 1)
        object.__setattr__(self, "words", tuple(self.words))
        if len(self.words) != self.m * self.k:
            raise ValueError("activation word count does not match m*k")
        for word in self.words:
            _decode_fp16(word)

    def slice_columns(self, start: int, stop: int) -> FP16Activations:
        if not 0 <= start < stop <= self.k:
            raise ValueError("invalid activation column range")
        width = stop - start
        words = []
        for row in range(self.m):
            offset = row * self.k
            words.extend(self.words[offset + start:offset + stop])
        return FP16Activations(self.m, width, tuple(words))

    def as_wire(self) -> dict[str, Any]:
        payload = b"".join(word.to_bytes(2, "little") for word in self.words)
        return {"m": self.m, "k": self.k, "words_hex": payload.hex()}

    @classmethod
    def from_wire(cls, value: dict[str, Any]) -> FP16Activations:
        payload = bytes.fromhex(value["words_hex"])
        if len(payload) % 2:
            raise ValueError("activation payload must contain whole FP16 words")
        words = tuple(int.from_bytes(payload[index:index + 2], "little") for index in range(0, len(payload), 2))
        return cls(value["m"], value["k"], words)


@dataclass(frozen=True)
class PackedMXFP4:
    n: int
    k: int
    words: tuple[int, ...]
    scales: tuple[int, ...]

    def __post_init__(self) -> None:
        _integer("n", self.n, 1)
        _integer("k", self.k, 1)
        object.__setattr__(self, "words", tuple(self.words))
        object.__setattr__(self, "scales", tuple(self.scales))
        if len(self.words) != self.n * ceil(self.k / 8):
            raise ValueError("MXFP4 word count does not match n*ceil(k/8)")
        if len(self.scales) != self.n * ceil(self.k / 32):
            raise ValueError("MXFP4 scale count does not match n*ceil(k/32)")
        for word in self.words:
            _integer("packed MXFP4 word", word)
            if word > 0xFFFFFFFF:
                raise ValueError("packed MXFP4 words must fit in 32 bits")
        for scale in self.scales:
            _decode_mxfp4(0, scale)

    def slice_columns(self, start: int, stop: int) -> PackedMXFP4:
        if not 0 <= start < stop <= self.k:
            raise ValueError("invalid MXFP4 column range")
        if start % 32 or (stop != self.k and stop % 32):
            raise ValueError("MXFP4 partitions must align to 32-element blocks")
        width = stop - start
        old_words_per_row = ceil(self.k / 8)
        new_words_per_row = ceil(width / 8)
        old_scales_per_row = ceil(self.k / 32)
        new_scales_per_row = ceil(width / 32)
        words = []
        scales = []
        for row in range(self.n):
            word_offset = row * old_words_per_row
            scale_offset = row * old_scales_per_row
            words.extend(self.words[word_offset + start // 8:word_offset + start // 8 + new_words_per_row])
            scales.extend(self.scales[scale_offset + start // 32:scale_offset + start // 32 + new_scales_per_row])
        return PackedMXFP4(self.n, width, tuple(words), tuple(scales))

    def as_wire(self) -> dict[str, Any]:
        words = b"".join(word.to_bytes(4, "little") for word in self.words)
        scales = bytes(self.scales)
        return {
            "n": self.n,
            "k": self.k,
            "words_hex": words.hex(),
            "scales_hex": scales.hex(),
        }

    @classmethod
    def from_wire(cls, value: dict[str, Any]) -> PackedMXFP4:
        word_payload = bytes.fromhex(value["words_hex"])
        if len(word_payload) % 4:
            raise ValueError("MXFP4 payload must contain whole 32-bit words")
        words = tuple(int.from_bytes(word_payload[index:index + 4], "little") for index in range(0, len(word_payload), 4))
        return cls(value["n"], value["k"], words, tuple(bytes.fromhex(value["scales_hex"])))


def pack_mxfp4(n: int, k: int, codes: Sequence[int], scales: Sequence[int]) -> PackedMXFP4:
    _integer("n", n, 1)
    _integer("k", k, 1)
    if len(codes) != n * k:
        raise ValueError("MXFP4 code count does not match n*k")
    for code in codes:
        _decode_mxfp4(code, 127)
    words = []
    for row in range(n):
        for word_index in range(ceil(k / 8)):
            word = 0
            for lane in range(8):
                column = word_index * 8 + lane
                if column < k:
                    word |= codes[row * k + column] << (4 * lane)
            words.append(word)
    return PackedMXFP4(n, k, tuple(words), tuple(scales))


@dataclass(frozen=True)
class InterconnectModel:
    link_bytes_per_cycle: int = 32
    link_latency_cycles: int = 16
    reduction_base_cycles: int = 8
    reduction_cycles_per_output: int = 2

    def __post_init__(self) -> None:
        _integer("link_bytes_per_cycle", self.link_bytes_per_cycle, 1)
        _integer("link_latency_cycles", self.link_latency_cycles)
        _integer("reduction_base_cycles", self.reduction_base_cycles)
        _integer("reduction_cycles_per_output", self.reduction_cycles_per_output)

    def transfer_cycles(self, payload_bytes: int) -> int:
        _integer("payload_bytes", payload_bytes, 1)
        return self.link_latency_cycles + ceil(payload_bytes / self.link_bytes_per_cycle)

    def as_dict(self) -> dict[str, int]:
        return {
            "link_bytes_per_cycle": self.link_bytes_per_cycle,
            "link_latency_cycles": self.link_latency_cycles,
            "reduction_base_cycles": self.reduction_base_cycles,
            "reduction_cycles_per_output": self.reduction_cycles_per_output,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> InterconnectModel:
        return cls(**value)


@dataclass(frozen=True)
class ArithmeticModel:
    mxfp4_decodes_per_cycle: int = 4
    fp16_activations_per_cycle: int = 4
    dot_product_terms_per_cycle: int = 2
    exact_reduction_terms_per_cycle: int = 1
    pipeline_arithmetic: bool = True
    overlap_transport: bool = True

    def __post_init__(self) -> None:
        _integer("mxfp4_decodes_per_cycle", self.mxfp4_decodes_per_cycle, 1)
        _integer("fp16_activations_per_cycle", self.fp16_activations_per_cycle, 1)
        _integer("dot_product_terms_per_cycle", self.dot_product_terms_per_cycle, 1)
        _integer("exact_reduction_terms_per_cycle", self.exact_reduction_terms_per_cycle, 1)
        if not isinstance(self.pipeline_arithmetic, bool) or not isinstance(self.overlap_transport, bool):
            raise ValueError("arithmetic overlap options must be Boolean")

    def throughput_cycles(self, work_items: int, rate: int) -> int:
        _integer("work_items", work_items)
        return ceil(work_items / rate)

    def as_dict(self) -> dict[str, int | bool]:
        return {
            "mxfp4_decodes_per_cycle": self.mxfp4_decodes_per_cycle,
            "fp16_activations_per_cycle": self.fp16_activations_per_cycle,
            "dot_product_terms_per_cycle": self.dot_product_terms_per_cycle,
            "exact_reduction_terms_per_cycle": self.exact_reduction_terms_per_cycle,
            "pipeline_arithmetic": self.pipeline_arithmetic,
            "overlap_transport": self.overlap_transport,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> ArithmeticModel:
        return cls(**value)


@dataclass(frozen=True)
class DeviceResponse:
    device_id: int
    m: int
    n: int
    k_start: int
    k_stop: int
    partials: tuple[Accumulator, ...]
    execution: tuple[dict[str, Any], ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "op": "mxfp4_gemm_partial",
            "device_id": self.device_id,
            "m": self.m,
            "n": self.n,
            "k_start": self.k_start,
            "k_stop": self.k_stop,
            "partials": [partial.as_dict() for partial in self.partials],
        }


@dataclass(frozen=True)
class FunctionalDevice:
    device_id: int

    def __post_init__(self) -> None:
        _integer("device_id", self.device_id)

    def execute(self, request: dict[str, Any]) -> DeviceResponse:
        if request.get("schema_version") != SCHEMA_VERSION or request.get("op") != "mxfp4_gemm_partial":
            raise ValueError("unsupported device request")
        if request.get("device_id") != self.device_id:
            raise ValueError("device request routed to the wrong device")
        activations = FP16Activations.from_wire(request["activations"])
        weights = PackedMXFP4.from_wire(request["weights"])
        m = request["m"]
        n = request["n"]
        k_start = request["k_start"]
        k_stop = request["k_stop"]
        _integer("m", m, 1)
        _integer("n", n, 1)
        _integer("k_start", k_start)
        _integer("k_stop", k_stop, 1)
        if activations.m != m or weights.n != n:
            raise ValueError("device request shape mismatch")
        if activations.k != weights.k or activations.k != k_stop - k_start:
            raise ValueError("device request K range mismatch")
        k = activations.k
        words_per_row = ceil(k / 8)
        scales_per_row = ceil(k / 32)
        partials = []
        execution = []
        for row in range(m):
            for column in range(n):
                terms = []
                for local_column in range(k):
                    activation = _decode_fp16(activations.words[row * k + local_column])
                    word = weights.words[column * words_per_row + local_column // 8]
                    code = (word >> (4 * (local_column % 8))) & 0x0F
                    scale = weights.scales[column * scales_per_row + local_column // 32]
                    weight = _decode_mxfp4(code, scale)
                    if activation[0] and weight[0]:
                        terms.append((activation[0] * weight[0], activation[1] + weight[1]))
                if terms:
                    exponent = min(term[1] for term in terms)
                    coefficient = sum(value << (term_exponent - exponent) for value, term_exponent in terms)
                    partial = canonical_accumulator(coefficient, exponent)
                else:
                    partial = Accumulator(0, 0)
                partials.append(partial)
                execution.append({
                    "event": "exact_dot",
                    "device_id": self.device_id,
                    "output_row": row,
                    "output_column": column,
                    "k_start": k_start,
                    "k_stop": k_stop,
                    "nonzero_terms": len(terms),
                    "partial": partial.as_dict(),
                })
        return DeviceResponse(self.device_id, m, n, k_start, k_stop, tuple(partials), tuple(execution))


def partition_ranges(k: int, device_count: int) -> tuple[tuple[int, int], ...]:
    _integer("k", k, 1)
    _integer("device_count", device_count, 1)
    blocks = ceil(k / 32)
    if device_count > blocks:
        raise ValueError("device_count cannot exceed MXFP4 block count")
    blocks_per_device, extra = divmod(blocks, device_count)
    ranges = []
    start = 0
    for device_id in range(device_count):
        stop = min(start + 32 * (blocks_per_device + int(device_id < extra)), k)
        ranges.append((start, stop))
        start = stop
    return tuple(ranges)


def make_partial_request(
    device_id: int,
    m: int,
    n: int,
    k_start: int,
    k_stop: int,
    activations: FP16Activations,
    weights: PackedMXFP4,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "op": "mxfp4_gemm_partial",
        "device_id": device_id,
        "m": m,
        "n": n,
        "k_start": k_start,
        "k_stop": k_stop,
        "activations": activations.as_wire(),
        "weights": weights.as_wire(),
    }


def collective_reduce(
    responses: Sequence[DeviceResponse],
    *,
    m: int,
    n: int,
    k: int,
    device_count: int,
) -> tuple[Accumulator, ...]:
    expected_ids = list(range(device_count))
    if [response.device_id for response in responses] != expected_ids:
        raise ValueError("synchronization mismatch: missing, duplicate, or reordered device response")
    ranges = [(response.k_start, response.k_stop) for response in responses]
    if ranges != list(partition_ranges(k, device_count)):
        raise ValueError("partition coverage mismatch: K ranges must be ordered, aligned, and contiguous")
    outputs = []
    for response in responses:
        if response.m != m or response.n != n or len(response.partials) != m * n:
            raise ValueError("synchronization mismatch: response shape does not match the collective")
    for output_index in range(m * n):
        partials = [response.partials[output_index] for response in responses]
        nonzero = [partial for partial in partials if partial.coefficient]
        if not nonzero:
            outputs.append(Accumulator(0, 0))
            continue
        exponent = min(partial.exponent for partial in nonzero)
        coefficient = sum(partial.coefficient << (partial.exponent - exponent) for partial in nonzero)
        outputs.append(canonical_accumulator(coefficient, exponent))
    return tuple(outputs)


def check_oracle(
    activations: FP16Activations,
    weights: PackedMXFP4,
    outputs: Sequence[Accumulator],
    oracle: Callable[[FP16Activations, PackedMXFP4], Sequence[dict[str, Any]]],
) -> None:
    expected = tuple(Accumulator.from_dict(value) for value in oracle(activations, weights))
    if len(expected) != len(outputs):
        raise ValueError("oracle mismatch: output count differs")
    for index, (observed, wanted) in enumerate(zip(outputs, expected)):
        if observed != wanted:
            raise ValueError(f"oracle mismatch at output {index}")


@dataclass(frozen=True)
class ArithmeticSchedule:
    model: ArithmeticModel
    devices: tuple[dict[str, Any], ...]
    collective_control: dict[str, Any]
    collective_arithmetic: dict[str, Any]
    schedule_trace: tuple[dict[str, Any], ...]
    transport_control_cycles: int

    def as_dict(self) -> dict[str, Any]:
        operation_totals: dict[str, int] = {}
        for device in self.devices:
            for name, value in device["operations"].items():
                operation_totals[name] = operation_totals.get(name, 0) + value
        compute_cycles = max(device["arithmetic_cycles"] for device in self.devices) + self.collective_arithmetic["cycles"]
        return {
            "scope": "Declared-rate arithmetic and dependency cycles only; these are not hardware timings",
            "model": self.model.as_dict(),
            "overlap_semantics": (
                "Requests share one serialized link. With overlap_transport, all requests are sent in ascending device order, "
                "each device computes after its request, and ordered responses use the link when both the device and link are ready. "
                "Decode, FP16 handling, and dot issue are pipelined when pipeline_arithmetic is true; local exact reduction follows "
                "the dot stream. Collective control and exact collective arithmetic start after the final ordered response."
            ),
            "operation_totals": operation_totals,
            "devices": list(self.devices),
            "collective_control": self.collective_control,
            "collective_arithmetic": self.collective_arithmetic,
            "schedule_trace": list(self.schedule_trace),
            "compute_critical_path_cycles": compute_cycles,
            "transport_control_cycles": self.transport_control_cycles,
            "dominant_resource": "compute" if compute_cycles > self.transport_control_cycles else "transport_and_control",
            "schedule_cycles": self.schedule_trace[-1]["end_cycle"],
        }


@dataclass(frozen=True)
class SimulationResult:
    m: int
    n: int
    k: int
    device_count: int
    outputs: tuple[Accumulator, ...]
    partitions: tuple[tuple[int, int], ...]
    interconnect: InterconnectModel
    link_trace: tuple[dict[str, Any], ...]
    execution_trace: tuple[dict[str, Any], ...]
    reduction_event: dict[str, Any]
    arithmetic_schedule: ArithmeticSchedule

    def as_dict(self) -> dict[str, Any]:
        request_bytes = sum(event["bytes"] for event in self.link_trace if event["phase"] == "request")
        response_bytes = sum(event["bytes"] for event in self.link_trace if event["phase"] == "response")
        transfer_cycles = sum(event["cycles"] for event in self.link_trace)
        return {
            "schema_version": SCHEMA_VERSION,
            "op": "mxfp4_gemm_result",
            "shape": {"m": self.m, "n": self.n, "k": self.k},
            "device_count": self.device_count,
            "outputs": [output.as_dict() for output in self.outputs],
            "partitions": [
                {"device_id": index, "k_start": start, "k_stop": stop}
                for index, (start, stop) in enumerate(self.partitions)
            ],
            "outputs_are_canonical": all(output == canonical_accumulator(output.coefficient, output.exponent) for output in self.outputs),
            "interconnect": {
                **self.interconnect.as_dict(),
                "request_bytes": request_bytes,
                "response_bytes": response_bytes,
                "total_bytes": request_bytes + response_bytes,
                "transfer_cycles": transfer_cycles,
                "reduction_cycles": self.reduction_event["cycles"],
                "schedule_cycles": self.reduction_event["end_cycle"],
                "scope": "Serialized host-link transfers and exact collective control only; arithmetic execution time is excluded",
            },
            "arithmetic": self.arithmetic_schedule.as_dict(),
            "link_trace": list(self.link_trace),
            "execution_trace": list(self.execution_trace),
            "collective": {
                "contract": "Reduce in ascending device_id, align canonical signed 512-bit coefficients to the minimum exponent, sum exactly, and canonicalize",
                "event": self.reduction_event,
            },
        }


def _local_reduction_operations(response: DeviceResponse) -> int:
    return len(response.execution) + sum(
        max(event["nonzero_terms"] - 1, 0) for event in response.execution
    )


def _collective_reduction_operations(responses: Sequence[DeviceResponse]) -> int:
    if not responses:
        raise ValueError("collective arithmetic requires at least one response")
    operations = 0
    for output_index in range(responses[0].m * responses[0].n):
        nonzero = sum(bool(response.partials[output_index].coefficient) for response in responses)
        operations += 1 + max(nonzero - 1, 0)
    return operations


def _build_arithmetic_schedule(
    responses: Sequence[DeviceResponse],
    link_trace: Sequence[dict[str, Any]],
    reduction_event: dict[str, Any],
    model: ArithmeticModel,
) -> ArithmeticSchedule:
    devices = []
    arithmetic_events = []
    for response in responses:
        terms = response.m * response.n * (response.k_stop - response.k_start)
        local_reduction = _local_reduction_operations(response)
        decode_cycles = model.throughput_cycles(terms, model.mxfp4_decodes_per_cycle)
        activation_cycles = model.throughput_cycles(terms, model.fp16_activations_per_cycle)
        dot_cycles = model.throughput_cycles(terms, model.dot_product_terms_per_cycle)
        frontend_cycles = (
            max(decode_cycles, activation_cycles, dot_cycles)
            if model.pipeline_arithmetic
            else decode_cycles + activation_cycles + dot_cycles
        )
        reduction_cycles = model.throughput_cycles(local_reduction, model.exact_reduction_terms_per_cycle)
        arithmetic_cycles = frontend_cycles + reduction_cycles
        devices.append({
            "device_id": response.device_id,
            "operations": {
                "mxfp4_decodes": terms,
                "fp16_activation_handling": terms,
                "dot_product_terms": terms,
                "local_exact_reduction_terms": local_reduction,
            },
            "decode_cycles": decode_cycles,
            "activation_cycles": activation_cycles,
            "dot_cycles": dot_cycles,
            "frontend_cycles": frontend_cycles,
            "local_reduction_cycles": reduction_cycles,
            "arithmetic_cycles": arithmetic_cycles,
        })
        arithmetic_events.append({
            "phase": "device_arithmetic",
            "device_id": response.device_id,
            "cycles": arithmetic_cycles,
        })

    requests = {event["device_id"]: event for event in link_trace if event["phase"] == "request"}
    responses_by_id = {event["device_id"]: event for event in link_trace if event["phase"] == "response"}
    schedule_events = []
    cycle = 0
    arithmetic_ends = {}
    if model.overlap_transport:
        for device, arithmetic_event in zip(devices, arithmetic_events):
            device_id = device["device_id"]
            source = requests[device_id]
            request = {
                "phase": "request",
                "device_id": device_id,
                "start_cycle": cycle,
                "bytes": source["bytes"],
                "cycles": source["cycles"],
                "end_cycle": cycle + source["cycles"],
            }
            schedule_events.append(request)
            cycle = request["end_cycle"]
            arithmetic_event["start_cycle"] = cycle
            arithmetic_event["end_cycle"] = cycle + arithmetic_event["cycles"]
            arithmetic_ends[device_id] = arithmetic_event["end_cycle"]
            schedule_events.append(arithmetic_event)
            device["start_cycle"] = arithmetic_event["start_cycle"]
            device["end_cycle"] = arithmetic_event["end_cycle"]
        for device in devices:
            device_id = device["device_id"]
            source = responses_by_id[device_id]
            start = max(cycle, arithmetic_ends[device_id])
            response_event = {
                "phase": "response",
                "device_id": device_id,
                "start_cycle": start,
                "bytes": source["bytes"],
                "cycles": source["cycles"],
                "end_cycle": start + source["cycles"],
            }
            schedule_events.append(response_event)
            cycle = response_event["end_cycle"]
    else:
        for device, arithmetic_event in zip(devices, arithmetic_events):
            device_id = device["device_id"]
            source = requests[device_id]
            request = {
                "phase": "request",
                "device_id": device_id,
                "start_cycle": cycle,
                "bytes": source["bytes"],
                "cycles": source["cycles"],
                "end_cycle": cycle + source["cycles"],
            }
            schedule_events.append(request)
            arithmetic_event["start_cycle"] = request["end_cycle"]
            arithmetic_event["end_cycle"] = arithmetic_event["start_cycle"] + arithmetic_event["cycles"]
            schedule_events.append(arithmetic_event)
            device["start_cycle"] = arithmetic_event["start_cycle"]
            device["end_cycle"] = arithmetic_event["end_cycle"]
            source = responses_by_id[device_id]
            response_event = {
                "phase": "response",
                "device_id": device_id,
                "start_cycle": arithmetic_event["end_cycle"],
                "bytes": source["bytes"],
                "cycles": source["cycles"],
                "end_cycle": arithmetic_event["end_cycle"] + source["cycles"],
            }
            schedule_events.append(response_event)
            cycle = response_event["end_cycle"]

    control = {
        "phase": "collective_control",
        "start_cycle": cycle,
        "cycles": reduction_event["cycles"],
        "end_cycle": cycle + reduction_event["cycles"],
    }
    collective_operations = _collective_reduction_operations(responses)
    collective_cycles = model.throughput_cycles(
        collective_operations, model.exact_reduction_terms_per_cycle
    )
    collective = {
        "phase": "collective_arithmetic",
        "start_cycle": control["end_cycle"],
        "operations": collective_operations,
        "cycles": collective_cycles,
        "end_cycle": control["end_cycle"] + collective_cycles,
    }
    schedule_events.extend((control, collective))
    phase_order = {
        "request": 0,
        "device_arithmetic": 1,
        "response": 2,
        "collective_control": 3,
        "collective_arithmetic": 4,
    }
    schedule_events.sort(key=lambda event: (
        event["start_cycle"],
        phase_order[event["phase"]],
        event.get("device_id", -1),
    ))
    for sequence, event in enumerate(schedule_events):
        event["sequence"] = sequence
    return ArithmeticSchedule(
        model,
        tuple(devices),
        control,
        collective,
        tuple(schedule_events),
        reduction_event["end_cycle"],
    )


def run_gemm(
    activations: FP16Activations,
    weights: PackedMXFP4,
    *,
    device_count: int = 1,
    interconnect: InterconnectModel | None = None,
    arithmetic: ArithmeticModel | None = None,
    oracle: Callable[[FP16Activations, PackedMXFP4], Sequence[dict[str, Any]]] | None = None,
) -> SimulationResult:
    if activations.k != weights.k:
        raise ValueError("activation and weight K dimensions must match")
    interconnect = interconnect or InterconnectModel()
    arithmetic = arithmetic or ArithmeticModel()
    ranges = partition_ranges(weights.k, device_count)
    responses = []
    link_events = []
    cycle = 0
    for device_id, (k_start, k_stop) in enumerate(ranges):
        request = make_partial_request(
            device_id,
            activations.m,
            weights.n,
            k_start,
            k_stop,
            activations.slice_columns(k_start, k_stop),
            weights.slice_columns(k_start, k_stop),
        )
        request_bytes = len(encode_message(request))
        request_cycles = interconnect.transfer_cycles(request_bytes)
        link_events.append({
            "sequence": len(link_events),
            "phase": "request",
            "device_id": device_id,
            "start_cycle": cycle,
            "bytes": request_bytes,
            "cycles": request_cycles,
            "end_cycle": cycle + request_cycles,
        })
        cycle += request_cycles
        response = FunctionalDevice(device_id).execute(request)
        responses.append(response)
        response_bytes = len(encode_message(response.as_dict()))
        response_cycles = interconnect.transfer_cycles(response_bytes)
        link_events.append({
            "sequence": len(link_events),
            "phase": "response",
            "device_id": device_id,
            "start_cycle": cycle,
            "bytes": response_bytes,
            "cycles": response_cycles,
            "end_cycle": cycle + response_cycles,
        })
        cycle += response_cycles
    outputs = collective_reduce(
        responses,
        m=activations.m,
        n=weights.n,
        k=weights.k,
        device_count=device_count,
    )
    if oracle is not None:
        check_oracle(activations, weights, outputs, oracle)
    reduction_cycles = interconnect.reduction_base_cycles + device_count * activations.m * weights.n * interconnect.reduction_cycles_per_output
    reduction_event = {
        "sequence": len(link_events),
        "phase": "collective",
        "start_cycle": cycle,
        "cycles": reduction_cycles,
        "end_cycle": cycle + reduction_cycles,
        "output_count": activations.m * weights.n,
        "device_count": device_count,
    }
    arithmetic_schedule = _build_arithmetic_schedule(
        responses, link_events, reduction_event, arithmetic
    )
    return SimulationResult(
        activations.m,
        weights.n,
        weights.k,
        device_count,
        outputs,
        ranges,
        interconnect,
        tuple(link_events),
        tuple(event for response in responses for event in response.execution),
        reduction_event,
        arithmetic_schedule,
    )


def make_host_request(
    activations: FP16Activations,
    weights: PackedMXFP4,
    *,
    device_count: int,
    interconnect: InterconnectModel | None = None,
    arithmetic: ArithmeticModel | None = None,
    verify_oracle: bool = False,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "op": "mxfp4_gemm",
        "device_count": device_count,
        "activations": activations.as_wire(),
        "weights": weights.as_wire(),
        "interconnect": (interconnect or InterconnectModel()).as_dict(),
        "arithmetic": (arithmetic or ArithmeticModel()).as_dict(),
        "verify_oracle": verify_oracle,
    }


def run_from_wire(request: dict[str, Any]) -> dict[str, Any]:
    if request.get("schema_version") != SCHEMA_VERSION or request.get("op") != "mxfp4_gemm":
        raise ValueError("unsupported host request")
    verify_oracle = request.get("verify_oracle", False)
    if not isinstance(verify_oracle, bool):
        raise ValueError("verify_oracle must be a Boolean")
    oracle = None
    if verify_oracle:
        from multichip_oracle import oracle_gemm
        oracle = oracle_gemm
    result = run_gemm(
        FP16Activations.from_wire(request["activations"]),
        PackedMXFP4.from_wire(request["weights"]),
        device_count=request["device_count"],
        interconnect=InterconnectModel.from_dict(request["interconnect"]),
        arithmetic=ArithmeticModel.from_dict(request.get("arithmetic", {})),
        oracle=oracle,
    )
    return result.as_dict()
