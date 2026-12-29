from __future__ import annotations

import struct
from dataclasses import dataclass
from math import ceil, factorial, sqrt
from typing import Any, Callable, Sequence

from multichip import (
    SCHEMA_VERSION,
    Accumulator,
    FP16Activations,
    InterconnectModel,
    _decode_fp16,
    _integer,
    canonical_accumulator,
    encode_message,
)


SCORE_FRACTIONAL_BITS = 24
EXP_FRACTIONAL_BITS = 48
LN2_FRACTIONAL_BITS = 32
LN2_FIXED = 2977044472
EXP_DEGREE = 10
MAX_ABS_SCORE = 16


def _round_rational(numerator: int, denominator: int) -> int:
    if denominator <= 0:
        raise ValueError("rounding denominator must be positive")
    if numerator == 0:
        return 0
    sign = -1 if numerator < 0 else 1
    quotient, remainder = divmod(abs(numerator), denominator)
    twice = 2 * remainder
    if twice > denominator or (twice == denominator and quotient & 1):
        quotient += 1
    return sign * quotient


def _round_scaled(numerator: int, denominator: int, exponent: int) -> int:
    if exponent >= 0:
        numerator <<= exponent
    else:
        denominator <<= -exponent
    return _round_rational(numerator, denominator)


def _compare_power(numerator: int, denominator: int, exponent: int, power: int) -> int:
    if exponent >= power:
        left = numerator << (exponent - power)
        right = denominator
    else:
        left = numerator
        right = denominator << (power - exponent)
    return (left > right) - (left < right)


def _rational_to_fp16(numerator: int, denominator: int, exponent: int = 0) -> int:
    if denominator <= 0:
        raise ValueError("FP16 conversion denominator must be positive")
    if numerator == 0:
        return 0
    sign = 0x8000 if numerator < 0 else 0
    numerator = abs(numerator)
    magnitude = numerator.bit_length() - denominator.bit_length() + exponent
    if _compare_power(numerator, denominator, exponent, magnitude) < 0:
        magnitude -= 1
    while _compare_power(numerator, denominator, exponent, magnitude + 1) >= 0:
        magnitude += 1
    if magnitude < -14:
        significand = _round_scaled(numerator, denominator, exponent + 24)
        if significand > 1024:
            raise ValueError("FP16 subnormal conversion escaped its binade")
        return sign | significand
    if magnitude > 15:
        raise ValueError("FP16 overflow")
    significand = _round_scaled(numerator, denominator, exponent - magnitude + 10)
    if significand == 2048:
        magnitude += 1
        significand = 1024
    if magnitude > 15 or not 1024 <= significand <= 2047:
        raise ValueError("FP16 overflow")
    return sign | ((magnitude + 15) << 10) | (significand - 1024)


def _sum_exact(values: Sequence[Accumulator]) -> Accumulator:
    nonzero = [value for value in values if value.coefficient]
    if not nonzero:
        return Accumulator(0, 0)
    exponent = min(value.exponent for value in nonzero)
    coefficient = sum(value.coefficient << (value.exponent - exponent) for value in nonzero)
    return canonical_accumulator(coefficient, exponent)


def _product(left: Accumulator, right: Accumulator) -> Accumulator:
    if not left.coefficient or not right.coefficient:
        return Accumulator(0, 0)
    return canonical_accumulator(left.coefficient * right.coefficient, left.exponent + right.exponent)


def _from_fp16(bits: int) -> Accumulator:
    coefficient, exponent = _decode_fp16(bits)
    return canonical_accumulator(coefficient, exponent)


def _to_fp16(value: Accumulator) -> int:
    return _rational_to_fp16(value.coefficient, 1, value.exponent)


def _rounded_product(left: Accumulator, right: Accumulator) -> Accumulator:
    return _from_fp16(_to_fp16(_product(left, right)))


def _decode_e4m3(code: int) -> Accumulator:
    _integer("FP8 E4M3 code", code)
    if code > 0xFF:
        raise ValueError("FP8 E4M3 code must fit in eight bits")
    exponent = (code >> 3) & 0x0F
    fraction = code & 0x07
    if exponent == 0x0F and fraction == 0x07:
        raise ValueError("FP8 E4M3 NaN encodings are not functional attention inputs")
    if exponent == 0:
        coefficient, binary_exponent = fraction, -9
    else:
        coefficient, binary_exponent = 8 + fraction, exponent - 10
    if code & 0x80:
        coefficient = -coefficient
    return canonical_accumulator(coefficient, binary_exponent)


def _pack_words(words: Sequence[int], width: int) -> str:
    return b"".join(word.to_bytes(width, "little") for word in words).hex()


def _unpack_words(payload: str, width: int) -> tuple[int, ...]:
    raw = bytes.fromhex(payload)
    if len(raw) % width:
        raise ValueError("packed attention payload does not contain whole words")
    return tuple(int.from_bytes(raw[index:index + width], "little") for index in range(0, len(raw), width))


@dataclass(frozen=True)
class AttentionCache:
    cache_format: str
    h: int
    s: int
    d: int
    group_size: int
    k_words: tuple[int, ...]
    v_words: tuple[int, ...]
    k_scales: tuple[int, ...] = ()
    v_scales: tuple[int, ...] = ()
    k_zeros: tuple[int, ...] = ()
    v_zeros: tuple[int, ...] = ()
    symmetric: bool = True

    def __post_init__(self) -> None:
        for name, value in (("h", self.h), ("s", self.s), ("d", self.d)):
            _integer(name, value, 1)
        for name in ("k_words", "v_words", "k_scales", "v_scales", "k_zeros", "v_zeros"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        rows = self.h * self.s
        groups = ceil(self.d / self.group_size) if self.group_size else 0
        if self.cache_format == "FP16":
            if self.group_size != 0 or not self.symmetric:
                raise ValueError("FP16 attention cache has no group or symmetry metadata")
            word_count, word_width = rows * self.d, 2
            scale_count = zero_count = 0
        elif self.cache_format == "W4A16":
            self._validate_group_size()
            word_count, word_width = rows * ceil(self.d / 8), 4
            scale_count = rows * groups
            zero_count = 0 if self.symmetric else rows * ceil(groups / 8)
        elif self.cache_format == "FP8_E4M3":
            self._validate_group_size()
            if not self.symmetric:
                raise ValueError("FP8 E4M3 attention cache has no zero-point mode")
            word_count, word_width = rows * self.d, 1
            scale_count = rows * groups
            zero_count = 0
        else:
            raise ValueError(f"unsupported attention cache format: {self.cache_format}")
        if len(self.k_words) != word_count or len(self.v_words) != word_count:
            raise ValueError("attention cache code count does not match its shape")
        if len(self.k_scales) != scale_count or len(self.v_scales) != scale_count:
            raise ValueError("attention cache scale count does not match its shape")
        if len(self.k_zeros) != zero_count or len(self.v_zeros) != zero_count:
            raise ValueError("attention cache zero-point count does not match its shape")
        limit = (1 << (8 * word_width)) - 1
        for word in (*self.k_words, *self.v_words):
            _integer("attention cache code word", word)
            if word > limit:
                raise ValueError("attention cache code word exceeds its format width")
        for scale in (*self.k_scales, *self.v_scales):
            _from_fp16(scale)
        for word in (*self.k_zeros, *self.v_zeros):
            _integer("attention zero-point word", word)
            if word > 0xFFFFFFFF:
                raise ValueError("attention zero-point words must fit in 32 bits")
        if self.cache_format == "FP16":
            for word in (*self.k_words, *self.v_words):
                _from_fp16(word)
        elif self.cache_format == "FP8_E4M3":
            for code in (*self.k_words, *self.v_words):
                _decode_e4m3(code)

    def _validate_group_size(self) -> None:
        _integer("attention cache group_size", self.group_size, 8)
        if self.group_size % 8:
            raise ValueError("attention cache group_size must be a multiple of eight")

    @property
    def groups(self) -> int:
        return ceil(self.d / self.group_size) if self.group_size else 0

    def _strides(self) -> tuple[int, int, int]:
        if self.cache_format == "FP16":
            return self.d, 0, 0
        if self.cache_format == "W4A16":
            return ceil(self.d / 8), self.groups, 0 if self.symmetric else ceil(self.groups / 8)
        return self.d, self.groups, 0

    def slice_positions(self, start: int, stop: int) -> AttentionCache:
        if not 0 <= start < stop <= self.s:
            raise ValueError("invalid attention position range")
        code_stride, scale_stride, zero_stride = self._strides()

        def slice_rows(source: Sequence[int], stride: int) -> tuple[int, ...]:
            if not stride:
                return ()
            result = []
            for head in range(self.h):
                first = head * self.s + start
                last = head * self.s + stop
                for row in range(first, last):
                    result.extend(source[row * stride:(row + 1) * stride])
            return tuple(result)

        return AttentionCache(
            self.cache_format,
            self.h,
            stop - start,
            self.d,
            self.group_size,
            slice_rows(self.k_words, code_stride),
            slice_rows(self.v_words, code_stride),
            slice_rows(self.k_scales, scale_stride),
            slice_rows(self.v_scales, scale_stride),
            slice_rows(self.k_zeros, zero_stride),
            slice_rows(self.v_zeros, zero_stride),
            self.symmetric,
        )

    def decode(self, side: str, head: int, position: int, dimension: int) -> Accumulator:
        if side not in ("K", "V"):
            raise ValueError("attention cache side must be K or V")
        if not 0 <= head < self.h or not 0 <= position < self.s or not 0 <= dimension < self.d:
            raise ValueError("attention cache decode index is out of range")
        row = head * self.s + position
        words = self.k_words if side == "K" else self.v_words
        scales = self.k_scales if side == "K" else self.v_scales
        zeros = self.k_zeros if side == "K" else self.v_zeros
        if self.cache_format == "FP16":
            return _from_fp16(words[row * self.d + dimension])
        scale = _from_fp16(scales[row * self.groups + dimension // self.group_size])
        if self.cache_format == "FP8_E4M3":
            code = words[row * self.d + dimension]
            return _rounded_product(scale, _decode_e4m3(code))
        word = words[row * ceil(self.d / 8) + dimension // 8]
        code = (word >> (4 * (dimension % 8))) & 0x0F
        if self.symmetric:
            zero = 8
        else:
            zero_word = zeros[row * ceil(self.groups / 8) + (dimension // self.group_size) // 8]
            zero = (zero_word >> (4 * ((dimension // self.group_size) % 8))) & 0x0F
        return _rounded_product(scale, canonical_accumulator(code - zero, 0))

    def as_wire(self) -> dict[str, Any]:
        width = 2 if self.cache_format == "FP16" else 1 if self.cache_format == "FP8_E4M3" else 4
        return {
            "cache_format": self.cache_format,
            "h": self.h,
            "s": self.s,
            "d": self.d,
            "group_size": self.group_size,
            "symmetric": self.symmetric,
            "k_words_hex": _pack_words(self.k_words, width),
            "v_words_hex": _pack_words(self.v_words, width),
            "k_scales_hex": _pack_words(self.k_scales, 2),
            "v_scales_hex": _pack_words(self.v_scales, 2),
            "k_zeros_hex": _pack_words(self.k_zeros, 4),
            "v_zeros_hex": _pack_words(self.v_zeros, 4),
        }

    @classmethod
    def from_wire(cls, value: dict[str, Any]) -> AttentionCache:
        cache_format = value["cache_format"]
        width = 2 if cache_format == "FP16" else 1 if cache_format == "FP8_E4M3" else 4
        return cls(
            cache_format,
            value["h"],
            value["s"],
            value["d"],
            value["group_size"],
            _unpack_words(value["k_words_hex"], width),
            _unpack_words(value["v_words_hex"], width),
            _unpack_words(value["k_scales_hex"], 2),
            _unpack_words(value["v_scales_hex"], 2),
            _unpack_words(value["k_zeros_hex"], 4),
            _unpack_words(value["v_zeros_hex"], 4),
            value["symmetric"],
        )


def fp16_cache(h: int, s: int, d: int, k_words: Sequence[int], v_words: Sequence[int]) -> AttentionCache:
    return AttentionCache("FP16", h, s, d, 0, tuple(k_words), tuple(v_words))


def pack_quantized_cache(
    cache_format: str,
    h: int,
    s: int,
    d: int,
    group_size: int,
    k_codes: Sequence[int],
    v_codes: Sequence[int],
    k_scales: Sequence[int],
    v_scales: Sequence[int],
    *,
    symmetric: bool = True,
    k_zero_points: Sequence[int] = (),
    v_zero_points: Sequence[int] = (),
) -> AttentionCache:
    if cache_format not in ("W4A16", "FP8_E4M3"):
        raise ValueError("pack_quantized_cache accepts W4A16 or FP8_E4M3")
    rows = h * s
    groups = ceil(d / group_size)
    if len(k_codes) != rows * d or len(v_codes) != rows * d:
        raise ValueError("quantized attention code count does not match h*s*d")
    if len(k_scales) != rows * groups or len(v_scales) != rows * groups:
        raise ValueError("quantized attention scale count does not match h*s*ceil(d/group_size)")
    if cache_format == "FP8_E4M3":
        if not symmetric or k_zero_points or v_zero_points:
            raise ValueError("FP8 E4M3 does not accept zero points")
        return AttentionCache(
            cache_format, h, s, d, group_size, tuple(k_codes), tuple(v_codes),
            tuple(k_scales), tuple(v_scales),
        )
    words = [[], []]
    for side, codes in enumerate((k_codes, v_codes)):
        for row in range(rows):
            for word_index in range(ceil(d / 8)):
                word = 0
                for lane in range(8):
                    dimension = word_index * 8 + lane
                    if dimension < d:
                        code = codes[row * d + dimension]
                        _integer("W4A16 code", code)
                        if code > 15:
                            raise ValueError("W4A16 codes must fit in four bits")
                        word |= code << (4 * lane)
                words[side].append(word)
    zeros = [[], []]
    if not symmetric:
        for side, points in enumerate((k_zero_points, v_zero_points)):
            if len(points) != rows * groups:
                raise ValueError("asymmetric W4A16 zero-point count does not match its shape")
            for row in range(rows):
                for word_index in range(ceil(groups / 8)):
                    word = 0
                    for lane in range(8):
                        group = word_index * 8 + lane
                        if group < groups:
                            point = points[row * groups + group]
                            _integer("W4A16 zero point", point)
                            if point > 15:
                                raise ValueError("W4A16 zero points must fit in four bits")
                            word |= point << (4 * lane)
                    zeros[side].append(word)
    elif k_zero_points or v_zero_points:
        raise ValueError("symmetric W4A16 carries no zero points")
    return AttentionCache(
        cache_format, h, s, d, group_size, tuple(words[0]), tuple(words[1]),
        tuple(k_scales), tuple(v_scales), tuple(zeros[0]), tuple(zeros[1]), symmetric,
    )


def score_scale_bits(d: int) -> int:
    _integer("attention head dimension", d, 1)
    return struct.unpack("<H", struct.pack("<e", 1.0 / sqrt(d)))[0]


EXP_COEFFICIENTS = tuple(
    _round_rational(1 << EXP_FRACTIONAL_BITS, factorial(index))
    for index in range(EXP_DEGREE + 1)
)


def _quantize_score(score: Accumulator) -> int:
    return _round_scaled(score.coefficient, 1, score.exponent + SCORE_FRACTIONAL_BITS)


def _softmax_weight(quantized_score: int) -> Accumulator:
    if abs(quantized_score) > MAX_ABS_SCORE << SCORE_FRACTIONAL_BITS:
        raise ValueError("quantized attention score exceeds the declared [-16, 16] range")
    score_q = quantized_score << (EXP_FRACTIONAL_BITS - SCORE_FRACTIONAL_BITS)
    ln2_q = LN2_FIXED << (EXP_FRACTIONAL_BITS - LN2_FRACTIONAL_BITS)
    power = _round_rational(score_q, ln2_q)
    remainder = score_q - power * ln2_q
    polynomial = EXP_COEFFICIENTS[EXP_DEGREE]
    for index in range(EXP_DEGREE - 1, -1, -1):
        product = _round_rational(polynomial * remainder, 1 << EXP_FRACTIONAL_BITS)
        polynomial = EXP_COEFFICIENTS[index] + product
    if polynomial <= 0:
        raise ValueError("declared exponential approximation produced a nonpositive weight")
    return canonical_accumulator(polynomial, power - EXP_FRACTIONAL_BITS)


@dataclass(frozen=True)
class AttentionPartial:
    head: int
    denominator: Accumulator
    numerator: tuple[Accumulator, ...]
    quantized_score_min: int
    quantized_score_max: int
    softmax_reference: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "head": self.head,
            "softmax_reference": self.softmax_reference,
            "quantized_score_min": self.quantized_score_min,
            "quantized_score_max": self.quantized_score_max,
            "denominator": self.denominator.as_dict(),
            "numerator": [value.as_dict() for value in self.numerator],
            "layout": "[softmax_reference=0, denominator, numerator[D]]",
        }


@dataclass(frozen=True)
class AttentionDeviceResponse:
    device_id: int
    h: int
    d: int
    position_start: int
    position_stop: int
    partials: tuple[AttentionPartial, ...]
    execution: tuple[dict[str, Any], ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "op": "a0_split_attention_partial",
            "device_id": self.device_id,
            "h": self.h,
            "d": self.d,
            "position_start": self.position_start,
            "position_stop": self.position_stop,
            "partials": [partial.as_dict() for partial in self.partials],
        }


@dataclass(frozen=True)
class FunctionalAttentionDevice:
    device_id: int

    def __post_init__(self) -> None:
        _integer("device_id", self.device_id)

    def execute(self, request: dict[str, Any]) -> AttentionDeviceResponse:
        if request.get("schema_version") != SCHEMA_VERSION or request.get("op") != "a0_split_attention_partial":
            raise ValueError("unsupported attention device request")
        if request.get("device_id") != self.device_id:
            raise ValueError("attention request routed to the wrong device")
        query = FP16Activations.from_wire(request["query"])
        cache = AttentionCache.from_wire(request["cache"])
        h, d = request["h"], request["d"]
        start, stop = request["position_start"], request["position_stop"]
        _integer("h", h, 1)
        _integer("d", d, 1)
        _integer("position_start", start)
        _integer("position_stop", stop, 1)
        if query.m != h or query.k != d or cache.h != h or cache.d != d:
            raise ValueError("attention query or cache shape mismatch")
        if cache.s != stop - start:
            raise ValueError("attention cache position range mismatch")
        scale = _from_fp16(score_scale_bits(d))
        partials = []
        execution = []
        for head in range(h):
            denominator_terms = []
            numerator_terms = [[] for _ in range(d)]
            nonzero_values = [0] * d
            quantized_scores = []
            for local_position in range(cache.s):
                dot_terms = []
                for dimension in range(d):
                    activation = _from_fp16(query.words[head * d + dimension])
                    key = cache.decode("K", head, local_position, dimension)
                    dot_terms.append(_product(activation, key))
                score = _product(_sum_exact(dot_terms), scale)
                quantized = _quantize_score(score)
                quantized_scores.append(quantized)
                weight = _softmax_weight(quantized)
                denominator_terms.append(weight)
                for dimension in range(d):
                    value = cache.decode("V", head, local_position, dimension)
                    term = _product(weight, value)
                    if term.coefficient:
                        nonzero_values[dimension] += 1
                    numerator_terms[dimension].append(term)
            denominator = _sum_exact(denominator_terms)
            numerator = tuple(_sum_exact(terms) for terms in numerator_terms)
            local_reduction = cache.s + sum(
                1 + max(count - 1, 0) for count in nonzero_values
            )
            partial = AttentionPartial(
                head,
                denominator,
                numerator,
                min(quantized_scores),
                max(quantized_scores),
            )
            partials.append(partial)
            execution.append({
                "event": "attention_softmax_partial",
                "device_id": self.device_id,
                "head": head,
                "position_start": start,
                "position_stop": stop,
                "quantized_score_min": partial.quantized_score_min,
                "quantized_score_max": partial.quantized_score_max,
                "nonzero_value_terms": sum(nonzero_values),
                "local_exact_reduction_terms": local_reduction,
                "partial": partial.as_dict(),
            })
        return AttentionDeviceResponse(
            self.device_id, h, d, start, stop, tuple(partials), tuple(execution)
        )


def attention_partition_ranges(s: int, device_count: int) -> tuple[tuple[int, int], ...]:
    _integer("s", s, 1)
    _integer("device_count", device_count, 1)
    if device_count > s:
        raise ValueError("attention device_count cannot exceed position count")
    quotient, remainder = divmod(s, device_count)
    ranges = []
    start = 0
    for device_id in range(device_count):
        stop = start + quotient + int(device_id < remainder)
        ranges.append((start, stop))
        start = stop
    return tuple(ranges)


def make_attention_partial_request(
    device_id: int,
    query: FP16Activations,
    cache: AttentionCache,
    position_start: int,
    position_stop: int,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "op": "a0_split_attention_partial",
        "device_id": device_id,
        "h": cache.h,
        "d": cache.d,
        "position_start": position_start,
        "position_stop": position_stop,
        "query": query.as_wire(),
        "cache": cache.as_wire(),
    }


def _collective_attention_operations(responses: Sequence[AttentionDeviceResponse]) -> int:
    operations = 0
    for head in range(responses[0].h):
        partials = [response.partials[head] for response in responses]
        operations += 1 + max(sum(bool(p.denominator.coefficient) for p in partials) - 1, 0)
        for dimension in range(responses[0].d):
            nonzero = sum(bool(p.numerator[dimension].coefficient) for p in partials)
            operations += 1 + max(nonzero - 1, 0)
    return operations


def merge_attention(
    responses: Sequence[AttentionDeviceResponse],
    *,
    h: int,
    s: int,
    d: int,
    device_count: int,
) -> tuple[int, ...]:
    if [response.device_id for response in responses] != list(range(device_count)):
        raise ValueError("attention synchronization mismatch: missing, duplicate, or reordered response")
    ranges = [(response.position_start, response.position_stop) for response in responses]
    if ranges != list(attention_partition_ranges(s, device_count)):
        raise ValueError("attention partition coverage mismatch")
    for response in responses:
        if response.h != h or response.d != d or len(response.partials) != h:
            raise ValueError("attention synchronization mismatch: response shape")
        if [partial.head for partial in response.partials] != list(range(h)):
            raise ValueError("attention synchronization mismatch: head order")
        for partial in response.partials:
            if partial.softmax_reference != 0:
                raise ValueError("attention softmax state mismatch: reference must be zero")
            if partial.denominator.coefficient <= 0:
                raise ValueError("attention softmax state mismatch: denominator must be positive")
            if partial.denominator != canonical_accumulator(partial.denominator.coefficient, partial.denominator.exponent):
                raise ValueError("attention softmax state mismatch: noncanonical denominator")
            if len(partial.numerator) != d:
                raise ValueError("attention synchronization mismatch: numerator shape")
    outputs = []
    for head in range(h):
        partials = [response.partials[head] for response in responses]
        denominator = _sum_exact([partial.denominator for partial in partials])
        if denominator.coefficient <= 0:
            raise ValueError("attention softmax denominator is not positive")
        for dimension in range(d):
            numerator = _sum_exact([partial.numerator[dimension] for partial in partials])
            outputs.append(_rational_to_fp16(
                numerator.coefficient,
                denominator.coefficient,
                numerator.exponent - denominator.exponent,
            ))
    return tuple(outputs)


def check_attention_oracle(
    query: FP16Activations,
    cache: AttentionCache,
    outputs: Sequence[int],
    oracle: Callable[[FP16Activations, AttentionCache], Sequence[int]],
) -> None:
    expected = tuple(oracle(query, cache))
    if len(expected) != len(outputs):
        raise ValueError("attention oracle mismatch: output count")
    for index, (observed, wanted) in enumerate(zip(outputs, expected)):
        if observed != wanted:
            raise ValueError(f"attention oracle mismatch at output {index}: {observed:#06x} != {wanted:#06x}")


@dataclass(frozen=True)
class AttentionArithmeticModel:
    cache_decodes_per_cycle: int = 4
    fp16_queries_per_cycle: int = 4
    dot_terms_per_cycle: int = 2
    softmax_terms_per_cycle: int = 2
    weighted_value_terms_per_cycle: int = 2
    exact_reduction_terms_per_cycle: int = 1
    overlap_transport: bool = True

    def __post_init__(self) -> None:
        for name in (
            "cache_decodes_per_cycle", "fp16_queries_per_cycle", "dot_terms_per_cycle",
            "softmax_terms_per_cycle", "weighted_value_terms_per_cycle", "exact_reduction_terms_per_cycle",
        ):
            _integer(name, getattr(self, name), 1)
        if not isinstance(self.overlap_transport, bool):
            raise ValueError("attention overlap_transport must be Boolean")

    def cycles(self, operations: int, rate: int) -> int:
        _integer("attention arithmetic operations", operations)
        return ceil(operations / rate)

    def as_dict(self) -> dict[str, int | bool]:
        return {
            "cache_decodes_per_cycle": self.cache_decodes_per_cycle,
            "fp16_queries_per_cycle": self.fp16_queries_per_cycle,
            "dot_terms_per_cycle": self.dot_terms_per_cycle,
            "softmax_terms_per_cycle": self.softmax_terms_per_cycle,
            "weighted_value_terms_per_cycle": self.weighted_value_terms_per_cycle,
            "exact_reduction_terms_per_cycle": self.exact_reduction_terms_per_cycle,
            "overlap_transport": self.overlap_transport,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> AttentionArithmeticModel:
        return cls(**value)


def _build_attention_schedule(
    responses: Sequence[AttentionDeviceResponse],
    link_trace: Sequence[dict[str, Any]],
    control_cycles: int,
    transport_control_cycles: int,
    model: AttentionArithmeticModel,
) -> dict[str, Any]:
    devices = []
    events = []
    for response in responses:
        positions = response.position_stop - response.position_start
        score_terms = response.h * positions * response.d
        softmax_terms = response.h * positions
        local_reduction = sum(event["local_exact_reduction_terms"] for event in response.execution)
        score_front = max(
            model.cycles(score_terms, model.cache_decodes_per_cycle),
            model.cycles(score_terms, model.fp16_queries_per_cycle),
            model.cycles(score_terms, model.dot_terms_per_cycle),
        )
        softmax = model.cycles(softmax_terms, model.softmax_terms_per_cycle)
        value_front = max(
            model.cycles(score_terms, model.cache_decodes_per_cycle),
            model.cycles(score_terms, model.weighted_value_terms_per_cycle),
        )
        reduction = model.cycles(local_reduction, model.exact_reduction_terms_per_cycle)
        cycles = score_front + softmax + value_front + reduction
        devices.append({
            "device_id": response.device_id,
            "operations": {
                "k_cache_decodes": score_terms,
                "fp16_query_handling": score_terms,
                "score_dot_terms": score_terms,
                "softmax_terms": softmax_terms,
                "v_cache_decodes": score_terms,
                "weighted_value_terms": score_terms,
                "local_exact_reduction_terms": local_reduction,
            },
            "score_frontend_cycles": score_front,
            "softmax_cycles": softmax,
            "value_frontend_cycles": value_front,
            "local_reduction_cycles": reduction,
            "arithmetic_cycles": cycles,
        })
    requests = {event["device_id"]: event for event in link_trace if event["phase"] == "request"}
    replies = {event["device_id"]: event for event in link_trace if event["phase"] == "response"}
    cycle = 0
    ready = {}
    if model.overlap_transport:
        for device in devices:
            device_id = device["device_id"]
            source = requests[device_id]
            events.append({"phase": "request", "device_id": device_id, "start_cycle": cycle,
                           "cycles": source["cycles"], "end_cycle": cycle + source["cycles"], "bytes": source["bytes"]})
            cycle += source["cycles"]
            start = cycle
            end = start + device["arithmetic_cycles"]
            ready[device_id] = end
            device["start_cycle"], device["end_cycle"] = start, end
            events.append({"phase": "device_arithmetic", "device_id": device_id,
                           "start_cycle": start, "cycles": device["arithmetic_cycles"], "end_cycle": end})
        for device in devices:
            device_id = device["device_id"]
            source = replies[device_id]
            start = max(cycle, ready[device_id])
            end = start + source["cycles"]
            events.append({"phase": "response", "device_id": device_id, "start_cycle": start,
                           "cycles": source["cycles"], "end_cycle": end, "bytes": source["bytes"]})
            cycle = end
    else:
        for device in devices:
            device_id = device["device_id"]
            source = requests[device_id]
            events.append({"phase": "request", "device_id": device_id, "start_cycle": cycle,
                           "cycles": source["cycles"], "end_cycle": cycle + source["cycles"], "bytes": source["bytes"]})
            cycle += source["cycles"]
            start = cycle
            end = start + device["arithmetic_cycles"]
            device["start_cycle"], device["end_cycle"] = start, end
            events.append({"phase": "device_arithmetic", "device_id": device_id,
                           "start_cycle": start, "cycles": device["arithmetic_cycles"], "end_cycle": end})
            source = replies[device_id]
            start = end
            end = start + source["cycles"]
            events.append({"phase": "response", "device_id": device_id, "start_cycle": start,
                           "cycles": source["cycles"], "end_cycle": end, "bytes": source["bytes"]})
            cycle = end
    control = {"phase": "collective_control", "start_cycle": cycle,
               "cycles": control_cycles, "end_cycle": cycle + control_cycles}
    operations = _collective_attention_operations(responses)
    collective_cycles = model.cycles(operations, model.exact_reduction_terms_per_cycle)
    collective = {"phase": "collective_arithmetic", "start_cycle": control["end_cycle"],
                  "operations": operations, "cycles": collective_cycles,
                  "end_cycle": control["end_cycle"] + collective_cycles}
    events.extend((control, collective))
    phase_order = {"request": 0, "device_arithmetic": 1, "response": 2,
                   "collective_control": 3, "collective_arithmetic": 4}
    events.sort(key=lambda event: (event["start_cycle"], phase_order[event["phase"]], event.get("device_id", -1)))
    for sequence, event in enumerate(events):
        event["sequence"] = sequence
    totals = {}
    for device in devices:
        for name, value in device["operations"].items():
            totals[name] = totals.get(name, 0) + value
    return {
        "scope": "Declared-rate attention arithmetic and dependency cycles only; not hardware timings",
        "model": model.as_dict(),
        "overlap_semantics": "Score decode, query handling, and dot issue pipeline by maximum throughput. Softmax follows scores. V decode and weighted-value issue pipeline next, followed by local exact reduction. With transport overlap, all requests serialize first, devices compute independently, and ordered responses share the link. Collective control and exact merge arithmetic follow the final response.",
        "operation_totals": totals,
        "devices": devices,
        "collective_control": control,
        "collective_arithmetic": collective,
        "schedule_trace": events,
        "transport_control_cycles": transport_control_cycles,
        "compute_critical_path_cycles": max(device["arithmetic_cycles"] for device in devices) + collective_cycles,
        "schedule_cycles": collective["end_cycle"],
    }


@dataclass(frozen=True)
class AttentionResult:
    h: int
    s: int
    d: int
    cache_format: str
    device_count: int
    outputs: tuple[int, ...]
    partitions: tuple[tuple[int, int], ...]
    interconnect: InterconnectModel
    link_trace: tuple[dict[str, Any], ...]
    execution_trace: tuple[dict[str, Any], ...]
    reduction_event: dict[str, Any]
    arithmetic: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        request_bytes = sum(event["bytes"] for event in self.link_trace if event["phase"] == "request")
        response_bytes = sum(event["bytes"] for event in self.link_trace if event["phase"] == "response")
        return {
            "schema_version": SCHEMA_VERSION,
            "op": "a0_split_attention_result",
            "shape": {"h": self.h, "s": self.s, "d": self.d},
            "cache_format": self.cache_format,
            "device_count": self.device_count,
            "outputs": list(self.outputs),
            "outputs_hex": _pack_words(self.outputs, 2),
            "partitions": [
                {"device_id": index, "position_start": start, "position_stop": stop}
                for index, (start, stop) in enumerate(self.partitions)
            ],
            "numeric_contract": {
                "score_scale": "FP16 round-to-nearest-even of 1/sqrt(D)",
                "score_quantization": "Signed Q24 with round-to-nearest-even; accepted quantized scores are in [-16, 16]",
                "softmax": "Fixed-reference unnormalized softmax. Exp uses Q48 range reduction at rounded LN2 and a degree-10 Taylor polynomial with Q48 rounding after each Horner multiply.",
                "partials": "Each head/device partial is [softmax_reference=0, exact denominator, exact numerator[D]]. Merge in ascending device order and divide once.",
                "outputs": "Correctly rounded finite FP16, ties-to-even. Overflow and non-finite inputs are rejected.",
            },
            "interconnect": {
                **self.interconnect.as_dict(),
                "request_bytes": request_bytes,
                "response_bytes": response_bytes,
                "total_bytes": request_bytes + response_bytes,
                "transfer_cycles": sum(event["cycles"] for event in self.link_trace),
                "reduction_cycles": self.reduction_event["cycles"],
                "schedule_cycles": self.reduction_event["end_cycle"],
                "scope": "Serialized host-link transfers and collective control only; arithmetic execution is in the arithmetic schedule",
            },
            "arithmetic": self.arithmetic,
            "link_trace": list(self.link_trace),
            "execution_trace": list(self.execution_trace),
            "collective": {
                "contract": "Require ordered contiguous position shards and ascending heads. Sum exact fixed-reference denominators and numerators in ascending device order, then round the quotient once to FP16.",
                "event": self.reduction_event,
            },
        }


def run_attention(
    query: FP16Activations,
    cache: AttentionCache,
    *,
    device_count: int = 1,
    interconnect: InterconnectModel | None = None,
    arithmetic: AttentionArithmeticModel | None = None,
    oracle: Callable[[FP16Activations, AttentionCache], Sequence[int]] | None = None,
) -> AttentionResult:
    if query.m != cache.h or query.k != cache.d:
        raise ValueError("attention query and cache shapes must match")
    interconnect = interconnect or InterconnectModel()
    arithmetic = arithmetic or AttentionArithmeticModel()
    ranges = attention_partition_ranges(cache.s, device_count)
    responses = []
    links = []
    cycle = 0
    for device_id, (start, stop) in enumerate(ranges):
        request = make_attention_partial_request(
            device_id, query, cache.slice_positions(start, stop), start, stop
        )
        request_bytes = len(encode_message(request))
        request_cycles = interconnect.transfer_cycles(request_bytes)
        links.append({"sequence": len(links), "phase": "request", "device_id": device_id,
                      "start_cycle": cycle, "bytes": request_bytes, "cycles": request_cycles,
                      "end_cycle": cycle + request_cycles})
        cycle += request_cycles
        response = FunctionalAttentionDevice(device_id).execute(request)
        responses.append(response)
        response_bytes = len(encode_message(response.as_dict()))
        response_cycles = interconnect.transfer_cycles(response_bytes)
        links.append({"sequence": len(links), "phase": "response", "device_id": device_id,
                      "start_cycle": cycle, "bytes": response_bytes, "cycles": response_cycles,
                      "end_cycle": cycle + response_cycles})
        cycle += response_cycles
    outputs = merge_attention(
        responses, h=cache.h, s=cache.s, d=cache.d, device_count=device_count
    )
    if oracle is not None:
        check_attention_oracle(query, cache, outputs, oracle)
    merge_units = cache.h * (cache.d + 1)
    control_cycles = (
        interconnect.reduction_base_cycles
        + device_count * merge_units * interconnect.reduction_cycles_per_output
    )
    reduction = {"sequence": len(links), "phase": "collective", "start_cycle": cycle,
                 "cycles": control_cycles, "end_cycle": cycle + control_cycles,
                 "merge_units": merge_units, "device_count": device_count}
    schedule = _build_attention_schedule(
        responses, links, control_cycles, reduction["end_cycle"], arithmetic
    )
    return AttentionResult(
        cache.h, cache.s, cache.d, cache.cache_format, device_count, outputs, ranges,
        interconnect, tuple(links),
        tuple(event for response in responses for event in response.execution),
        reduction, schedule,
    )


def make_attention_host_request(
    query: FP16Activations,
    cache: AttentionCache,
    *,
    device_count: int,
    interconnect: InterconnectModel | None = None,
    arithmetic: AttentionArithmeticModel | None = None,
    verify_oracle: bool = False,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "op": "a0_split_attention",
        "device_count": device_count,
        "query": query.as_wire(),
        "cache": cache.as_wire(),
        "interconnect": (interconnect or InterconnectModel()).as_dict(),
        "arithmetic": (arithmetic or AttentionArithmeticModel()).as_dict(),
        "verify_oracle": verify_oracle,
    }


def run_attention_from_wire(request: dict[str, Any]) -> dict[str, Any]:
    if request.get("schema_version") != SCHEMA_VERSION or request.get("op") != "a0_split_attention":
        raise ValueError("unsupported attention host request")
    verify = request.get("verify_oracle", False)
    if not isinstance(verify, bool):
        raise ValueError("attention verify_oracle must be Boolean")
    oracle = None
    if verify:
        from attention_oracle import oracle_attention
        oracle = oracle_attention
    result = run_attention(
        FP16Activations.from_wire(request["query"]),
        AttentionCache.from_wire(request["cache"]),
        device_count=request["device_count"],
        interconnect=InterconnectModel.from_dict(request["interconnect"]),
        arithmetic=AttentionArithmeticModel.from_dict(request.get("arithmetic", {})),
        oracle=oracle,
    )
    return result.as_dict()
