"""Evaluate untouched Qwen on the same generative QA, with the full field as text."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from transformers import AutoConfig

ROOT = Path(__file__).resolve().parents[3]
for path in (ROOT, ROOT / "src"):
    sys.path.insert(0, str(path))

from tensor_compression.workflows import train_point_readout as trainer
from tensor_compression.downstream.point_readout import build_prompt, score_answer
from tensor_compression.downstream.readout_evaluation import (
    evaluation_annotations,
    summarize_readout_evaluation,
)
from tensor_compression.downstream.point_readout_data import (
    PointReadoutDataset,
    load_config,
    read_jsonl,
    resolve_path,
    source_path,
    write_json,
)

BASELINE = "frozen_qwen_full_serialized_field_v2"


def prediction_status(prediction):
    """Read completion from the status field or the stored EOS flag."""
    if not isinstance(prediction.get("prediction"), str) or type(prediction.get("terminated")) is not bool:
        raise ValueError("Paired predictions need text and an explicit boolean terminated flag")
    status = prediction.get("status", "complete" if prediction["terminated"] else "length_limit")
    if status not in {"complete", "length_limit", "context_exceeded", "prompt_limit_exceeded", "oom"}:
        raise ValueError(f"Unknown prediction status: {status}")
    if (status == "complete") != prediction["terminated"]:
        raise ValueError("Prediction status disagrees with terminated flag")
    return status


def score_prediction(record, prediction):
    status = prediction_status(prediction)
    if status == "complete":
        return score_answer(record, prediction["prediction"], terminated=True)
    score = score_answer(record, "", terminated=False)
    if status != "length_limit":
        score["error"] = status
    return score


def generate_prediction(row, field, llm, tokenizer, device, dtype, audit, *, use_cache):
    """Resource failures belong to the question and do not abort later requests."""
    prompt = trainer.native_chat_ids(tokenizer, serialized_messages(row, field), generation_prompt=True)
    if not prompt:
        raise ValueError(f"Empty serialized prompt: {row['qa_id']}")
    result = {
        "prompt_tokens": len(prompt),
        "prediction": "",
        "terminated": False,
        "generated_tokens": 0,
        "stop_token_id": None,
    }
    if len(prompt) + audit["max_new_tokens"] > audit["model_context_tokens"]:
        return {**result, "status": "context_exceeded", "context_limit": audit["model_context_tokens"]}
    if len(prompt) > audit["max_prompt_tokens"]:
        return {**result, "status": "prompt_limit_exceeded", "prompt_limit": audit["max_prompt_tokens"]}
    try:
        generated = trainer.generate_from_prompt(
            llm, tokenizer, prompt, device, dtype, max_new_tokens=audit["max_new_tokens"], use_cache=use_cache
        )
        return {**result, **generated, "status": "complete" if generated["terminated"] else "length_limit"}
    except torch.cuda.OutOfMemoryError as exc:
        result.update(status="oom", failure_reason=str(exc), generated_tokens=None)
    # Leave the exception handler before collecting traceback-held KV/activation tensors.
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def serialized_messages(record, field):
    """Only the public question, shape and complete input field enter the prompt."""
    h, w = record["grid_shape"]
    grid = field.detach().cpu().float()
    if grid.ndim == 3 and grid.shape[0] == 1:
        grid = grid[0]
    if list(grid.shape) != [h, w] or not bool(torch.isfinite(grid).all()):
        raise ValueError("Serialized field must match the complete public grid shape")
    # JSON float representations round-trip the stored FP16->FP32 values exactly.
    # Serialize every input value at the field storage precision.
    matrix = json.dumps(grid.tolist(), allow_nan=False, separators=(",", ":"))
    instructions = build_prompt(record).split("\n", 1)[1].removesuffix("\nAnswer:")
    content = (
        f"The supplied field is a {h} by {w} standardized numerical grid.\n"
        f"Grid values as a JSON array of rows (top to bottom, each row left to right):\n{matrix}\n\n"
        f"{instructions}"
    )
    return [{"role": "system", "content": trainer.SYSTEM_MESSAGE}, {"role": "user", "content": content}]


def encode_serialized_prompt(record, field, tokenizer, max_prompt_tokens):
    prompt = trainer.native_chat_ids(tokenizer, serialized_messages(record, field), generation_prompt=True)
    if not prompt or len(prompt) > max_prompt_tokens:
        raise ValueError(
            f"Serialized prompt {record['qa_id']} has {len(prompt)} tokens; "
            f"limit={max_prompt_tokens}. Truncation is forbidden."
        )
    return prompt


def audit_prompts(
    dataset, tokenizer, output, *, split, context_limit, max_new_tokens, max_prompt_tokens=None
):
    """Scan the complete split and persist coverage before loading model weights."""
    if context_limit <= max_new_tokens or max_new_tokens <= 0:
        raise ValueError("Model context must reserve a positive answer budget")
    prompt_limit = context_limit - max_new_tokens
    if max_prompt_tokens is not None:
        if max_prompt_tokens <= 0:
            raise ValueError("Prompt limit must be positive")
        prompt_limit = min(prompt_limit, max_prompt_tokens)
    groups = {
        key: defaultdict(lambda: {"questions": 0, "over_limit": 0, "prompt_tokens_max": 0})
        for key in ("task_type", "shape", "source_id")
    }
    lengths = []
    over_limit = 0
    with (output / "prompt_lengths.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for index in range(len(dataset)):
            row, field = dataset[index]
            prompt = trainer.native_chat_ids(
                tokenizer, serialized_messages(row, field), generation_prompt=True
            )
            if not prompt:
                raise ValueError(f"Empty serialized prompt: {row['qa_id']}")
            length = len(prompt)
            exceeds = length > prompt_limit
            entry = {
                "qa_id": row["qa_id"],
                "task_type": row["task_type"],
                "shape": "x".join(map(str, row["grid_shape"])),
                "source_id": dataset.states[row["state_ref"]].get("source_id", "unspecified"),
                "prompt_tokens": length,
                "over_limit": exceeds,
            }
            handle.write(json.dumps(entry, allow_nan=False) + "\n")
            lengths.append(length)
            over_limit += exceeds
            for key, values in groups.items():
                group = values[entry[key]]
                group["questions"] += 1
                group["over_limit"] += exceeds
                group["prompt_tokens_max"] = max(group["prompt_tokens_max"], length)
            if (index + 1) % 500 == 0:
                print(
                    f"prompt_audit questions={index + 1}/{len(dataset)} over_limit={over_limit}", flush=True
                )
    if not lengths:
        raise ValueError("Baseline requires a nonempty evaluation split")
    audit = {
        "dataset": dataset.identity,
        "split": split,
        "questions": len(lengths),
        "prompt_tokens_min": min(lengths),
        "prompt_tokens_max": max(lengths),
        "prompt_tokens_mean": sum(lengths) / len(lengths),
        "model_context_tokens": context_limit,
        "max_new_tokens": max_new_tokens,
        "max_prompt_tokens": prompt_limit,
        "requested_max_prompt_tokens": max_prompt_tokens,
        "over_limit_questions": over_limit,
        "within_limit_questions": len(lengths) - over_limit,
        "complete_split_fits": over_limit == 0,
        "truncation": False,
        "serialization": "complete row-major JSON, exact stored FP16->FP32 values",
        "coverage": {f"by_{key}": dict(sorted(values.items())) for key, values in groups.items()},
    }
    write_json(output / "data_and_prompt_audit.json", audit)
    print(
        f"prompt_audit questions={len(lengths)} tokens_max={max(lengths)} "
        f"limit={prompt_limit} over_limit={over_limit}",
        flush=True,
    )
    return audit


def score_complete_predictions(dataset, predictions, block_shape=(1, 1), *, qa_ids=None):
    allowed = {r["qa_id"] for r in dataset.records}
    by_id = {}
    for p in predictions:
        key = p["qa_id"]
        if key not in allowed or key in by_id:
            raise ValueError("Unknown or duplicate prediction ID in paired benchmark")
        prediction_status(p)
        by_id[key] = p
    if set(by_id) != allowed:
        raise ValueError("Paired benchmark requires predictions for every question of the selected split")
    selected = allowed if qa_ids is None else set(qa_ids)
    if not selected <= allowed:
        raise ValueError("Scoring subset contains unknown question IDs")
    if not selected:
        return None
    scored = []
    for row in dataset.records:
        if row["qa_id"] not in selected:
            continue
        p = by_id[row["qa_id"]]
        status = prediction_status(p)
        score = score_prediction(row, p)
        state = dataset.states[row["state_ref"]]
        scored.append(
            {
                "qa_id": row["qa_id"],
                "task_type": row["task_type"],
                "shape": "x".join(map(str, row["grid_shape"])),
                "field": state["field"],
                **evaluation_annotations(row, block_shape),
                **{
                    key: state[key]
                    for key in ("source_id", "family", "is_static", "is_constant", "roughness_bin")
                    if key in state
                },
                "status": status,
                "score": score,
            }
        )
    metrics = summarize_readout_evaluation(scored, dataset.metadata["train_shapes"])

    def coverage(rows):
        counts = dict(Counter(r["status"] for r in rows))
        completed = counts.get("complete", 0)
        return {
            "total": len(rows),
            "completed": completed,
            "completion_rate": completed / len(rows),
            "status_counts": counts,
        }

    execution = coverage(scored)
    for key in ("task_type", "shape", "source_id"):
        groups = defaultdict(list)
        for row in scored:
            groups[row.get(key, "unspecified")].append(row)
        execution[f"by_{key}"] = {name: coverage(rows) for name, rows in sorted(groups.items())}
    metrics.update(
        execution=execution,
        accuracy_population="full_split" if qa_ids is None else "explicit_qa_ids",
        failure_policy="all non-complete requests count as incorrect; completion is EOS, independent of answer validity",
    )
    return metrics


def compare_metrics(baseline, interface):
    def pair(left, right):
        if left is None or right is None:
            return None
        key = "macro_task_answer_accuracy" if "macro_task_answer_accuracy" in left else "answer_accuracy"
        return {
            "questions": left["questions"],
            "baseline": left[key],
            "interface": right[key],
            "interface_minus_baseline_pp": 100 * (right[key] - left[key]),
            "baseline_answer_accuracy": left["answer_accuracy"],
            "interface_answer_accuracy": right["answer_accuracy"],
            "baseline_unit_accuracy": left["unit_accuracy"],
            "interface_unit_accuracy": right["unit_accuracy"],
        }

    def shape_group(key):
        result = pair(baseline[key], interface[key])
        if result is not None:
            result["by_task_type"] = {
                task: pair(value, interface[key]["by_task_type"][task])
                for task, value in baseline[key]["by_task_type"].items()
            }
        return result

    return {
        "metric": "macro_task_answer_accuracy (per task: answer_accuracy)",
        "overall": pair(baseline, interface),
        **{key: shape_group(key) for key in ("seen_shapes", "heldout_shapes")},
        **{
            key: {name: pair(value, interface[key][name]) for name, value in groups.items()}
            for key, groups in baseline.items()
            if key.startswith("by_")
        },
    }


def compare_predictions(dataset, baseline, interface, block_shape=(1, 1)):
    baseline_metrics = score_complete_predictions(dataset, baseline, block_shape)
    interface_metrics = score_complete_predictions(dataset, interface, block_shape)
    completed = [
        {p["qa_id"] for p in predictions if prediction_status(p) == "complete"}
        for predictions in (baseline, interface)
    ]
    common = sorted(completed[0] & completed[1])
    left = score_complete_predictions(dataset, baseline, block_shape, qa_ids=common)
    right = score_complete_predictions(dataset, interface, block_shape, qa_ids=common)
    return {
        **compare_metrics(baseline_metrics, interface_metrics),
        "population": "full selected split; failures count as incorrect",
        "baseline_execution": baseline_metrics["execution"],
        "interface_execution": interface_metrics["execution"],
        "common_completed": {
            "questions": len(common),
            "total_questions": len(dataset),
            "coverage": len(common) / len(dataset),
            "qa_ids": common,
            "selection": "both methods reached EOS; includes malformed and incorrect answers",
            "baseline_metrics": left,
            "interface_metrics": right,
            "comparison": compare_metrics(left, right) if common else None,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/field_to_llm_multisource_v2.yaml"))
    parser.add_argument("--profile", choices=("smoke", "pilot", "full"), required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--qa-dir")
    parser.add_argument("--hdf5-path")
    parser.add_argument("--model-dir")
    parser.add_argument(
        "--block-shape",
        type=int,
        nargs=2,
        metavar=("H", "W"),
        help="Reference interface recipe for --compare-predictions; baseline stays unchanged",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--max-prompt-tokens",
        type=int,
        help="Optional tighter prompt cap; default is model context minus answer budget",
    )
    parser.add_argument(
        "--compare-predictions", help="Interface predictions with a matching adjacent contract.json"
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Check data and tokenize all prompts without loading model weights",
    )
    parser.add_argument("--verbose", action="store_true")
    cli = parser.parse_args()
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("Use single-device python, not multi-rank torchrun")
    if cli.max_prompt_tokens is not None and cli.max_prompt_tokens <= 0:
        parser.error("--max-prompt-tokens must be positive")
    config = load_config(cli.config, cli.profile)
    if cli.block_shape is not None:
        config["memory"]["block_shape"] = cli.block_shape
    trainer.validate_config(config)
    qa_dir = resolve_path(cli.qa_dir or config["data"]["qa_dir"])
    hdf5_path = source_path(config, cli.hdf5_path)
    output = resolve_path(cli.output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new empty benchmark output directory")
    output.mkdir(parents=True, exist_ok=True)
    dataset = PointReadoutDataset(
        qa_dir, hdf5_path, cli.split, cache_size=config["data"].get("input_cache_size", 8)
    )
    try:
        print(f"data_audit split={cli.split} {dataset.audit()}", flush=True)
        interface_metrics = None
        if cli.compare_predictions:
            comparison_path = resolve_path(cli.compare_predictions)
            comparison_contract = json.loads(
                (comparison_path.parent / "contract.json").read_text(encoding="utf-8")
            )
            interface_predictions = read_jsonl(comparison_path)
            interface_metrics = score_complete_predictions(
                dataset, interface_predictions, config["memory"].get("block_shape", (1, 1))
            )
        args = trainer.model_args(config, cli.model_dir, checkpointing=False)
        trainer.core.apply_runtime_environment(args)
        trainer.core.seed_everything(args.seed)
        tokenizer = trainer.core.load_tokenizer(args)
        model_config = AutoConfig.from_pretrained(
            args.model_name_or_path, cache_dir=args.cache_dir, trust_remote_code=bool(args.trust_remote_code)
        )
        context_limit = getattr(model_config, "max_position_embeddings", None)
        if not isinstance(context_limit, int) or context_limit <= 0:
            raise ValueError("Model config must declare a positive max_position_embeddings")
        audit = audit_prompts(
            dataset,
            tokenizer,
            output,
            split=cli.split,
            context_limit=context_limit,
            max_new_tokens=config["evaluation"]["max_new_tokens"],
            max_prompt_tokens=cli.max_prompt_tokens,
        )
        if cli.audit_only:
            return
        device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if cli.device == "auto"
            else torch.device(cli.device)
        )
        if (
            device.type == "cuda"
            and config["model"]["torch_dtype"] == "bfloat16"
            and not torch.cuda.is_bf16_supported()
        ):
            raise ValueError("Selected GPU does not support BF16")
        llm, dtype = trainer.core.load_llm_with_bounded_host_memory(args, device)
        llm.requires_grad_(False)
        llm.eval()
        if llm.config.max_position_embeddings != context_limit:
            raise ValueError("Loaded model context differs from the audited model config")
        # Load the frozen language model for serialized-field generation.
        identity = trainer.run_identity(config, dataset, llm, tokenizer)
        identity["model_asset"] = trainer.model_asset_identity(
            args.model_name_or_path, llm, verbose=cli.verbose
        )
        if interface_metrics is not None and comparison_contract != identity:
            raise ValueError(
                "Interface contract differs in dataset/model/tokenizer/recipe; comparison refused"
            )
        contract = {
            "baseline": BASELINE,
            "reference_interface_identity": identity,
            **audit,
            "decoding": "full-vocabulary greedy",
            "stop_token_ids": trainer.generation_stop_ids(llm, tokenizer),
            "max_prompt_tokens": audit["max_prompt_tokens"],
            "max_new_tokens": config["evaluation"]["max_new_tokens"],
            "use_cache": config["evaluation"].get("use_cache", True),
            "failure_policy": "continue after per-question context/prompt overflow or CUDA OOM; all non-complete requests count as incorrect",
            "completion_definition": "generation reached EOS, independent of answer validity or correctness",
            "comparison_population": "full split and separate intersection of EOS-completed qa_ids",
            "scoring": dataset.metadata["scoring"],
            "trainable_parameters": 0,
        }
        if interface_metrics is not None:
            contract["comparison_predictions_sha256"] = trainer.core.sha256_file(comparison_path)
        write_json(output / "baseline_contract.json", contract)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        predictions = []
        with (output / f"{cli.split}_predictions.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
            for index in range(len(dataset)):
                row, field = dataset[index]
                generated = generate_prediction(
                    row,
                    field,
                    llm,
                    tokenizer,
                    device,
                    dtype,
                    audit,
                    use_cache=config["evaluation"].get("use_cache", True),
                )
                prediction = {
                    "qa_id": row["qa_id"],
                    "task_type": row["task_type"],
                    "shape": "x".join(map(str, row["grid_shape"])),
                    "field": dataset.states[row["state_ref"]]["field"],
                    **generated,
                    "score": score_prediction(row, generated),
                }
                predictions.append(prediction)
                handle.write(json.dumps(prediction, allow_nan=False) + "\n")
                handle.flush()
                interval = 100 if cli.verbose else 500
                if (index + 1) % interval == 0:
                    print(f"baseline questions={index + 1}/{len(dataset)}", flush=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        metrics = score_complete_predictions(
            dataset, predictions, config["memory"].get("block_shape", (1, 1))
        )
        metrics.update(
            elapsed_seconds=time.perf_counter() - start,
            peak_allocated_gib=(
                torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None
            ),
            generated_tokens=sum(p["generated_tokens"] or 0 for p in predictions),
            **audit,
        )
        write_json(output / f"{cli.split}_metrics.json", metrics)
        trainer.print_metric_summary("baseline", metrics)
        print(
            f"baseline completed={metrics['execution']['completed']}/{len(dataset)} "
            f"full_split_accuracy={metrics['answer_accuracy']:.4f} "
            f"statuses={metrics['execution']['status_counts']}",
            flush=True,
        )
        if interface_metrics is not None:
            comparison = compare_predictions(
                dataset, predictions, interface_predictions, config["memory"].get("block_shape", (1, 1))
            )
            write_json(output / "comparison.json", comparison)
            print(
                f"common_completed={comparison['common_completed']['questions']}/{len(dataset)}", flush=True
            )
            trainer.print_metric_summary("interface", interface_metrics)
            for name in ("overall", "seen_shapes", "heldout_shapes"):
                if comparison[name] is not None:
                    print(
                        f"comparison {name} delta_pp={comparison[name]['interface_minus_baseline_pp']:+.2f}",
                        flush=True,
                    )
            print("task (all shapes)             baseline  interface  delta_pp", flush=True)
            for task, row in comparison["by_task_type"].items():
                print(
                    f"{task:28s} {row['baseline']:8.2%} {row['interface']:10.2%} "
                    f"{row['interface_minus_baseline_pp']:+8.2f}",
                    flush=True,
                )
        print(f"results={output}", flush=True)
    finally:
        dataset.close()


if __name__ == "__main__":
    main()
