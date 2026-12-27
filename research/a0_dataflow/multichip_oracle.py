from __future__ import annotations

import math
import struct
from fractions import Fraction
from typing import Any


_ELEMENTS = (
    Fraction(0),
    Fraction(1, 2),
    Fraction(1),
    Fraction(3, 2),
    Fraction(2),
    Fraction(3),
    Fraction(4),
    Fraction(6),
)


def _activation(bits: int) -> Fraction:
    value = struct.unpack("<e", struct.pack("<H", bits))[0]
    if not math.isfinite(value):
        raise ValueError("the oracle accepts only finite FP16 inputs")
    return Fraction.from_float(value)


def _weight(code: int, scale: int) -> Fraction:
    if scale == 0xFF:
        raise ValueError("MXFP4 scale 0xFF is NaN and is not an oracle input")
    value = _ELEMENTS[code & 0x07]
    if code & 0x08:
        value = -value
    return value * Fraction(2) ** (scale - 127)


def oracle_gemm_values(activations: Any, weights: Any) -> tuple[Fraction, ...]:
    if activations.k != weights.k:
        raise ValueError("activation and weight K dimensions must match")
    outputs = []
    k = weights.k
    words_per_row = (k + 7) // 8
    scales_per_row = (k + 31) // 32
    for row in range(activations.m):
        for column in range(weights.n):
            value = Fraction(0)
            for position in range(k):
                word = weights.words[column * words_per_row + position // 8]
                code = (word >> (4 * (position % 8))) & 0x0F
                scale = weights.scales[column * scales_per_row + position // 32]
                value += _activation(activations.words[row * k + position]) * _weight(code, scale)
            outputs.append(value)
    return tuple(outputs)


def _encode_exact(value: Fraction) -> dict[str, Any]:
    if not value:
        return {"coefficient_hex": bytes(64).hex(), "exponent": 0}
    numerator = value.numerator
    denominator = value.denominator
    if denominator & (denominator - 1):
        raise ValueError("oracle result is not dyadic")
    exponent = 1 - denominator.bit_length()
    if not -(1 << 511) <= numerator < 1 << 511:
        raise ValueError("signed 512-bit accumulator overflow")
    while numerator % 2 == 0:
        numerator //= 2
        exponent += 1
    if not -(1 << 511) <= numerator < 1 << 511 or not -(1 << 31) <= exponent < 1 << 31:
        raise ValueError("canonical accumulator is outside the output contract")
    return {
        "coefficient_hex": numerator.to_bytes(64, "little", signed=True).hex(),
        "exponent": exponent,
    }


def oracle_gemm(activations: Any, weights: Any) -> tuple[dict[str, Any], ...]:
    return tuple(_encode_exact(value) for value in oracle_gemm_values(activations, weights))
