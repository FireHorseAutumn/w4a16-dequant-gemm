from __future__ import annotations

import math
import struct
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
from math import factorial
from typing import Any


def _rne(value: Fraction) -> int:
    sign = -1 if value < 0 else 1
    value = abs(value)
    quotient, remainder = divmod(value.numerator, value.denominator)
    twice = 2 * remainder
    if twice > value.denominator or (twice == value.denominator and quotient & 1):
        quotient += 1
    return sign * quotient


def _fp16_value(bits: int) -> Fraction:
    value = struct.unpack("<e", struct.pack("<H", bits))[0]
    if not math.isfinite(value):
        raise ValueError("attention oracle accepts only finite FP16 values")
    return Fraction.from_float(value)


def _fp16_bits(value: Fraction) -> int:
    if not value:
        return 0
    sign = 0x8000 if value < 0 else 0
    value = abs(value)
    exponent = 0
    normalized = value
    while normalized >= 2:
        normalized /= 2
        exponent += 1
    while normalized < 1:
        normalized *= 2
        exponent -= 1
    if exponent < -14:
        significand = _rne(value * (1 << 24))
        return sign | significand
    if exponent > 15:
        raise ValueError("FP16 overflow")
    significand = _rne(normalized * 1024)
    if significand == 2048:
        exponent += 1
        significand = 1024
    if exponent > 15:
        raise ValueError("FP16 overflow")
    return sign | ((exponent + 15) << 10) | (significand - 1024)


def _rounded_fp16(value: Fraction) -> Fraction:
    return _fp16_value(_fp16_bits(value))


def _e4m3(code: int) -> Fraction:
    exponent = (code >> 3) & 0x0F
    fraction = code & 7
    if exponent == 15 and fraction == 7:
        raise ValueError("FP8 E4M3 NaN encodings are not oracle inputs")
    if exponent == 0:
        value = Fraction(fraction, 1 << 9)
    else:
        value = Fraction(8 + fraction) * Fraction(2) ** (exponent - 10)
    return -value if code & 0x80 else value


def _cache_value(cache: Any, side: str, head: int, position: int, dimension: int) -> Fraction:
    row = head * cache.s + position
    words = cache.k_words if side == "K" else cache.v_words
    if cache.cache_format == "FP16":
        return _fp16_value(words[row * cache.d + dimension])
    scales = cache.k_scales if side == "K" else cache.v_scales
    scale = _fp16_value(scales[row * cache.groups + dimension // cache.group_size])
    if cache.cache_format == "FP8_E4M3":
        code = words[row * cache.d + dimension]
        return _rounded_fp16(scale * _e4m3(code))
    word = words[row * ((cache.d + 7) // 8) + dimension // 8]
    code = (word >> (4 * (dimension % 8))) & 15
    if cache.symmetric:
        zero = 8
    else:
        zeros = cache.k_zeros if side == "K" else cache.v_zeros
        group = dimension // cache.group_size
        zero_word = zeros[row * ((cache.groups + 7) // 8) + group // 8]
        zero = (zero_word >> (4 * (group % 8))) & 15
    return _rounded_fp16(scale * (code - zero))


def _decimal_weight(quantized_score: int) -> Fraction:
    if abs(quantized_score) > 16 << 24:
        raise ValueError("quantized attention score exceeds the declared [-16, 16] range")
    with localcontext() as context:
        context.prec = 200
        unit = Decimal(1) / Decimal(1 << 48)
        score = Decimal(quantized_score) / Decimal(1 << 24)
        ln2 = Decimal(2977044472) / Decimal(1 << 32)
        power = int((score / ln2).to_integral_value(rounding=ROUND_HALF_EVEN))
        remainder = score - power * ln2
        coefficients = [
            (Decimal(1 << 48) / Decimal(factorial(index))).to_integral_value(rounding=ROUND_HALF_EVEN) * unit
            for index in range(11)
        ]
        polynomial = coefficients[10]
        for index in range(9, -1, -1):
            product = (polynomial * remainder).quantize(unit, rounding=ROUND_HALF_EVEN)
            polynomial = coefficients[index] + product
        if polynomial <= 0:
            raise ValueError("oracle exponential approximation produced a nonpositive weight")
        weight = polynomial * (Decimal(2) ** power)
        numerator, denominator = weight.as_integer_ratio()
        return Fraction(numerator, denominator)


def oracle_attention_values(query: Any, cache: Any) -> tuple[Fraction, ...]:
    if query.m != cache.h or query.k != cache.d:
        raise ValueError("attention oracle query and cache shapes must match")
    scale = _fp16_value(struct.unpack("<H", struct.pack("<e", 1.0 / math.sqrt(cache.d)))[0])
    outputs = []
    for head in range(cache.h):
        weights = []
        values = [[] for _ in range(cache.d)]
        for position in range(cache.s):
            score = Fraction(0)
            for dimension in range(cache.d):
                activation = _fp16_value(query.words[head * cache.d + dimension])
                key = _cache_value(cache, "K", head, position, dimension)
                score += activation * key
            quantized = _rne(score * scale * (1 << 24))
            weight = _decimal_weight(quantized)
            weights.append(weight)
            for dimension in range(cache.d):
                values[dimension].append(weight * _cache_value(cache, "V", head, position, dimension))
        denominator = sum(weights, Fraction(0))
        for dimension in range(cache.d):
            outputs.append(sum(values[dimension], Fraction(0)) / denominator)
    return tuple(outputs)


def oracle_attention(query: Any, cache: Any) -> tuple[int, ...]:
    return tuple(_fp16_bits(value) for value in oracle_attention_values(query, cache))
