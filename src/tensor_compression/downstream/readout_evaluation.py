"""Per-task, source, geometry, and answer-unit metrics for numerical generation."""

from __future__ import annotations
from collections import defaultdict
from .point_readout import json_hash, summarize_evaluation, summarize_scores


def count_bucket(value):
    """Inclusive, disjoint bins suitable for counts and areas of arbitrary shapes."""
    value = int(value)
    if value < 1:
        raise ValueError("Diagnostic counts must be positive")
    for lower, upper in (
        (1, 1),
        (2, 4),
        (5, 16),
        (17, 64),
        (65, 256),
        (257, 1024),
        (1025, 4096),
        (4097, 16384),
    ):
        if value <= upper:
            return str(lower) if lower == upper else f"{lower}-{upper}"
    return "16385+"


def evaluation_annotations(record, block_shape=(1, 1)):
    from .field_query_program import query_diagnostics

    tags = dict(query_diagnostics(record, block_shape=block_shape))
    for key in (
        "semantic_id",
        "query_protocol",
        "language_group",
        "template_family",
        "capability",
        "difficulty",
        "input_pair_id",
        "input_pair_member",
    ):
        if key in record:
            tags[key] = record[key]
    tags["state_ref"] = record["state_ref"]
    for count, bucket in (
        ("query_point_count", "query_points_bucket"),
        ("query_extent_cells", "query_area_bucket"),
        ("output_count", "output_length_bucket"),
    ):
        tags[bucket] = count_bucket(tags[count])
    tags["label_signature"] = json_hash(
        {
            "values": record["oracle"]["values"],
            "answer_kind": record["oracle"]["answer_kind"],
            "valid_coordinates": record["oracle"].get("valid_coordinates", []),
            "absolute_tolerance": record["oracle"]["absolute_tolerance"],
        }
    )
    return tags


def summarize_readout_evaluation(rows, train_shapes):
    result = summarize_evaluation(rows, train_shapes)
    for key in (
        "capability",
        "difficulty",
        "language_group",
        "template_family",
        "query_area_bucket",
        "query_points_bucket",
        "output_length_bucket",
        "block_relation",
        "operation_count",
        "roughness_bin",
    ):
        groups = defaultdict(list)
        for row in rows:
            if key in row:
                groups[str(row[key])].append(row)
        if groups:
            if sum(map(len, groups.values())) != len(rows):
                raise ValueError(f"Incomplete diagnostic annotation: {key}")
            result[f"by_{key}"] = {name: summarize_scores(group) for name, group in sorted(groups.items())}
    return result
