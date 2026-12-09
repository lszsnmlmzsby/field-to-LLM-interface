"""Shared profile, geometry and batching rules for raw variable-shape field QA."""

from __future__ import annotations
import copy
import hashlib
import math
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from torch.utils.data import Sampler


def experiment_config(config: Mapping, profile: str | None) -> dict:
    result = copy.deepcopy(dict(config))
    profiles = result.pop("profiles", None)
    if profiles is None:
        if profile is not None:
            raise ValueError("--profile requires a configuration with profiles.")
        return result
    if profile not in profiles:
        raise ValueError("Select --profile pilot or --profile full explicitly.")

    def merge(target, overlay):
        for key, value in overlay.items():
            if isinstance(value, Mapping) and isinstance(target.get(key), dict):
                merge(target[key], value)
            else:
                target[key] = copy.deepcopy(value)

    merge(result, profiles[profile])
    result["experiment_profile"] = profile
    return result


def parse_shapes(values: Sequence, *, allow_odd: bool = False) -> list[tuple[int, int]]:
    shapes = []
    for value in values:
        parts = value.lower().split("x") if isinstance(value, str) else value
        if len(parts) != 2:
            raise ValueError(f"Expected HxW, got {value!r}.")
        shape = tuple((int(part) for part in parts))
        if any((size < 4 or (size % 2 and (not allow_odd)) for size in shape)):
            raise ValueError(f"First variable-grid protocol requires even H,W >= 4: {shape}.")
        if shape in shapes:
            raise ValueError(f"Duplicate shape: {shape}.")
        shapes.append(shape)
    if not shapes:
        raise ValueError("At least one field shape is required.")
    return shapes


def record_shape(record: Mapping) -> tuple[int, int]:
    shape = record.get("metadata", {}).get("grid_shape")
    if not isinstance(shape, (tuple, list)) or len(shape) != 2:
        raise ValueError(f"Missing grid_shape for {record.get('qa_id')}.")
    height, width = (int(value) for value in shape)
    if min(height, width) <= 0:
        raise ValueError(f"Invalid grid_shape: {shape}.")
    return (height, width)


def shape_name(shape: Sequence[int]) -> str:
    return f"{int(shape[0])}x{int(shape[1])}"


def rectangular_quadrant(row: int, col: int, height: int, width: int) -> str:
    if not (0 <= row < height and 0 <= col < width):
        raise ValueError("Extremum coordinate is outside the grid.")
    return "ABCD"[2 * int(row >= height // 2) + int(col >= width // 2)]


def shape_matched_shuffle_indices(records: Sequence[Mapping], seed: int) -> list[int]:
    """Match shape and prefer the same field type while choosing a different trajectory."""
    by_shape = defaultdict(lambda: defaultdict(list))
    by_field = defaultdict(lambda: defaultdict(list))
    for index, record in enumerate(records):
        shape = record_shape(record)
        sample = int(record["sample_index"])
        by_shape[shape][sample].append(index)
        by_field[shape, str(record["field"])][sample].append(index)
    rng = random.Random(seed)
    indexed = {
        id(bucket): (list(bucket), {key: index for index, key in enumerate(bucket)})
        for bucket in list(by_shape.values()) + list(by_field.values())
    }
    result = []
    for record in records:
        shape = record_shape(record)
        sample = int(record["sample_index"])
        bucket = by_field[shape, str(record["field"])]
        if len(bucket) < 2:
            bucket = by_shape[shape]
        if len(bucket) < 2:
            raise ValueError(f"Shuffled control needs at least two trajectories for shape {shape}.")
        keys, positions = indexed[id(bucket)]
        draw = rng.randrange(len(keys) - 1)
        draw += int(draw >= positions[sample])
        result.append(rng.choice(bucket[keys[draw]]))
    return result
