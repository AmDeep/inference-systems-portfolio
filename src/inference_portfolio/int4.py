"""Per-row symmetric INT4 quantization with packed nibbles."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence


@dataclass(frozen=True)
class QuantizedMatrix:
    rows: int
    columns: int
    scales: tuple[float, ...]
    packed: bytes


def quantize_int4(matrix: Sequence[Sequence[float]]) -> QuantizedMatrix:
    if not matrix or not matrix[0] or any(len(row) != len(matrix[0]) for row in matrix):
        raise ValueError("matrix must be non-empty and rectangular")
    columns = len(matrix[0])
    scales: list[float] = []
    packed = bytearray()
    for row in matrix:
        peak = max(abs(float(value)) for value in row)
        scale = peak / 7.0 if peak else 1.0
        scales.append(scale)
        quantized = [max(-7, min(7, round(float(value) / scale))) for value in row]
        for index in range(0, columns, 2):
            low = quantized[index] & 0x0F
            high = (quantized[index + 1] & 0x0F) if index + 1 < columns else 0
            packed.append(low | (high << 4))
    return QuantizedMatrix(len(matrix), columns, tuple(scales), bytes(packed))


def dequantize_int4(values: QuantizedMatrix) -> list[list[float]]:
    row_bytes = (values.columns + 1) // 2
    result: list[list[float]] = []
    for row in range(values.rows):
        output = []
        for col in range(values.columns):
            byte = values.packed[row * row_bytes + col // 2]
            nibble = (byte >> 4) & 0x0F if col % 2 else byte & 0x0F
            signed = nibble - 16 if nibble >= 8 else nibble
            output.append(signed * values.scales[row])
        result.append(output)
    return result


def reconstruction_metrics(original: Sequence[Sequence[float]], reconstructed: Sequence[Sequence[float]]) -> dict[str, float]:
    errors = [
        abs(float(a) - float(b))
        for row_a, row_b in zip(original, reconstructed)
        for a, b in zip(row_a, row_b)
    ]
    if not errors:
        raise ValueError("matrices must contain values")
    return {
        "mae": sum(errors) / len(errors),
        "max_abs_error": max(errors),
        "rmse": (sum(error * error for error in errors) / len(errors)) ** 0.5,
    }
