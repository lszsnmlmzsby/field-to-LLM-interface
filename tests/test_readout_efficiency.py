"""Local fixture/tiny-model checks; no remote Qwen14B performance claims."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import h5py
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "src"):
    sys.path.insert(0, str(folder))

from tensor_compression.workflows import benchmark_readout_efficiency as bench
from test_point_readout import data_fixture, tiny_components
from test_multisource_readout import config as multi_config
from tensor_compression.downstream.point_readout import normalize_field, make_record
from tensor_compression.downstream.point_readout_data import PointReadoutDataset, build_dataset


def test_selection_is_stable_paired_balanced_and_covers_boundaries():
    rows, states = [], {}
    for area in (1, 64, 65, 256, 257, 1024, 1025, 4096, 4097, 16384, 16385):
        for task in ("a", "b"):
            ref = f"{area}-{task}"
            rows.append({"qa_id": ref, "state_ref": ref, "task_type": task, "grid_shape": [1, area]})
            states[ref] = {"source_id": "source"}
    dataset = SimpleNamespace(records=rows, states=states, identity="fixture")
    plan = bench.select_requests(dataset, [64, 256, 1024, 4096, 16384], 2, 17)
    dataset.records = list(reversed(rows))
    assert plan == bench.select_requests(dataset, [64, 256, 1024, 4096, 16384], 2, 17)
    assert len(plan["requests"]) == 10
    assert plan["excluded_above_largest_bin"] == 2
    for stratum in plan["strata"]:
        assert (
            max(r["shape"][0] * r["shape"][1] for r in plan["requests"] if r["bin"] == stratum["bin"])
            == stratum["largest_available_cells"]
        )
    assert all(s["tasks"] == {"a": 1, "b": 1} or s["tasks"] == {"b": 1, "a": 1} for s in plan["strata"])
    with pytest.raises(ValueError):
        bench.select_requests(dataset, [64, 32], 2, 17)


def test_raw_single_source_matches_QA_and_detects_mutation(data_fixture):
    source, qa, _, _ = data_fixture
    dataset = PointReadoutDataset(qa, source, "val", cache_size=0)
    raw = bench.RawFields(dataset)
    try:
        row = dataset.records[0]
        request = {"record": row, "raw": raw.read(row["state_ref"])}
        raw.audit(request)
        request["raw"][0, 0] += 1
        with pytest.raises(ValueError, match="changed"):
            raw.audit(request)
    finally:
        raw.close()
        dataset.close()


def test_multisource_reads_original_instead_of_standardized_cache(multi_config, tmp_path):
    qa = tmp_path / "qa"
    build_dataset(multi_config, None, qa)
    dataset = PointReadoutDataset(qa, None, "val", cache_size=0)
    reader = bench.RawFields(dataset)
    try:
        # Include scalar, vector, time-independent and constant fields.
        fields = {}
        for row in dataset.records:
            state = dataset.states[row["state_ref"]]
            fields.setdefault((state["source_id"], state["field"]), row)
        for row in fields.values():
            raw = reader.read(row["state_ref"])
            reader.audit({"record": row, "raw": raw})
        row = next(
            r for r in fields.values() if dataset.states[r["state_ref"]]["field"] == "t0_fields/density"
        )
        raw = reader.read(row["state_ref"])
        z, _ = reader.normalize(raw)
        assert torch.all(z == 0) and not torch.all(raw == 0)
    finally:
        reader.close()
        dataset.close()


def test_checkpoint_snapshot_pins_hash_and_drops_optimizer(tmp_path):
    path = tmp_path / "last.pt"
    payload = {
        "checkpoint_type": bench.trainer.CHECKPOINT_TYPE,
        "step": 123,
        "identity": {"dataset": "x"},
        "sidecar": {"weight": torch.ones(3)},
        "optimizer": {"large": torch.zeros(100)},
    }
    torch.save(payload, path)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    state, metadata = bench.load_checkpoint_snapshot(path)
    assert "optimizer" not in state and metadata["sha256"] == before
    assert metadata["step"] == 123
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_selection_preserves_aspect_diversity():
    rows = [
        {"qa_id": str(i), "state_ref": "s", "task_type": "point", "grid_shape": shape}
        for i, shape in enumerate(([8, 8], [2, 32], [32, 2], [4, 16], [16, 4]))
    ]
    dataset = SimpleNamespace(records=rows, states={"s": {}}, identity="fixture")
    plan = bench.select_requests(dataset, [64], 3, 17)
    assert set(plan["strata"][0]["aspect_groups"]) == {"tall", "wide", "compact"}


def test_total_peak_minus_qwen_includes_resident_interface(monkeypatch):
    gib = 2**30
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _: 15 * gib)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _: 17 * gib)
    result = bench.memory_stats(torch.device("cuda"), initial=12 * gib, qwen_resident=10 * gib)
    assert result == {
        "peak_allocated_gib": 15,
        "peak_above_qwen_gib": 5,
        "incremental_peak_gib": 3,
        "peak_reserved_gib": 17,
    }


@pytest.fixture
def comparison_files(tmp_path):
    output = tmp_path / "comparison"
    output.mkdir()
    directories = [output / method for method in ("serialized", "interface_1x1", "interface_2x2")]
    requests = [{"qa_id": str(i), "bin": "cells_1_64", "shape": [8, 8]} for i in range(3)]
    plan = {"requests": requests, "strata": [{"bin": "cells_1_64"}]}
    base = {
        "status": "complete",
        "schema": "readout_efficiency_v2",
        "script_sha256": "code",
        "code_commit": "commit",
        "checkpoint": {"sha256": "checkpoint"},
        "config": {"memory": {"block_shape": [1, 1]}},
        "dataset": "data",
        "split": "test",
        "batch_size": 1,
        "model_dtype": "torch.bfloat16",
        "gpu": "fixture",
        "gpu_uuid": "GPU-0",
        "gpu_total_gib": 80,
        "attention_backend": "sdpa",
        "torch": "test",
        "transformers": "test",
        "cuda_runtime": "test",
        "timer": "raw-to-answer",
        "field_reuse": False,
        "memory_definition": "total-minus-qwen",
        "execution_settings": {"repeats": 1, "decode_modes": ["fixed"], "fixed_tokens": 32},
        "model_identity": {
            key: "same"
            for key in (
                "model_asset",
                "llm_config",
                "text_encoding",
                "tokenizer_sha256",
                "eos_token_id",
                "pad_token_id",
            )
        },
    }
    for index, directory in enumerate(directories):
        directory.mkdir()
        contract = copy.deepcopy(base)
        if index == 2:
            contract["config"]["memory"]["block_shape"] = [2, 2]
            contract["checkpoint"]["sha256"] = "checkpoint_2x2"
        (directory / "contract.json").write_text(json.dumps(contract), encoding="utf-8")
        (directory / "selection.json").write_text(json.dumps(plan), encoding="utf-8")
        rows = []
        for i, request in enumerate(requests):
            # Only question 0 finishes across all three methods. Distinct failures
            # in questions 1 and 2 must not create differently paired speed ratios.
            status = (
                "context_exceeded"
                if index == 0 and i == 1
                else "oom" if index == 2 and i == 2 else "fixed_length"
            )
            rows.append(
                {
                    **request,
                    "method": "serialized" if index == 0 else "interface",
                    "repeat": 0,
                    "decode_mode": "fixed",
                    "status": status,
                    "generated_tokens": 32,
                    "prompt_tokens": 100,
                    "memory_tokens": 0 if index == 0 else 64 // index**2,
                    "request_ms": 30 / (index + 1),
                    "ttft_ms": 3,
                    "preprocessing_ms": 1,
                    "field_to_memory_ms": 1,
                    "decode_after_first_ms": 2,
                    "peak_allocated_gib": 15,
                    "peak_above_qwen_gib": 5,
                }
            )
        (directory / "requests.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
    return output, directories


def test_three_method_table_uses_common_completed_population(comparison_files, monkeypatch):
    output, directories = comparison_files
    monkeypatch.setattr(bench, "save_plot", lambda *args: None)
    bench.merge_comparison(output, directories)
    result = json.loads((output / "comparison.json").read_text(encoding="utf-8"))["groups"]
    assert [row["completed"] for row in result] == [2, 3, 2]
    assert all(row["total"] == 3 and row["common_completed"] == 1 for row in result)
    assert all(row["common_qa_repeats"] == [["0", 0]] for row in result)
    assert [row["serialized_over_method_time"] for row in result] == [1, 2, 3]
    assert (output / "comparison.csv").is_file()
    assert "扣除 Qwen" in (output / "comparison.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "key", ["gpu_uuid", "model_dtype", "execution_settings", "model_identity", "checkpoint"]
)
def test_three_method_comparison_refuses_changed_conditions(comparison_files, key):
    output, directories = comparison_files
    path = directories[1] / "contract.json"
    contract = json.loads(path.read_text(encoding="utf-8"))
    if key == "model_identity":
        contract[key]["model_asset"] = "different weights"
    elif key == "checkpoint":
        contract[key]["sha256"] = "replaced checkpoint"
    else:
        contract[key] = "different"
    path.write_text(json.dumps(contract), encoding="utf-8")
    with pytest.raises(ValueError, match="differs|changed"):
        bench.merge_comparison(output, directories)


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "short_fixed"])
def test_three_method_table_refuses_incomplete_or_unequal_work(comparison_files, mutation):
    output, directories = comparison_files
    path = directories[2] / "requests.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if mutation == "missing":
        rows.pop()
    elif mutation == "duplicate":
        rows.append(rows[0])
    else:
        rows[0]["generated_tokens"] = 1
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="Incomplete|token budget"):
        bench.merge_comparison(output, directories)


def test_comparison_driver_uses_three_isolated_processes(tmp_path, monkeypatch):
    runs = [tmp_path / f"run_{block}" for block in (1, 2)]
    for block, run in zip((1, 2), runs):
        run.mkdir()
        config = {
            "memory": {"block_shape": [block, block]},
            "model": {"torch_dtype": "bfloat16"},
            "evaluation": {"max_new_tokens": 256, "use_cache": True},
            "training": {"max_prompt_tokens": 2048},
        }
        (run / "resolved_config.json").write_text(json.dumps(config), encoding="utf-8")
        (run / "best.pt").touch()
    commands = []

    def child(command, **kwargs):
        commands.append(command)
        output = Path(command[command.index("--output-dir") + 1])
        output.mkdir()
        (output / "selection.json").write_text('{"dataset":"same"}', encoding="utf-8")

    monkeypatch.setattr(bench.subprocess, "run", child)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark",
            "--run-dir",
            str(runs[0]),
            "--compare-run-dir",
            str(runs[1]),
            "--training-status",
            "completed",
            "--output-dir",
            str(tmp_path / "output"),
            "--audit-only",
        ],
    )
    bench.main()
    assert [command[command.index("--methods") + 1] for command in commands] == [
        "serialized",
        "interface",
        "interface",
    ]
    assert [command[command.index("--run-dir") + 1] for command in commands] == [
        str(runs[0]),
        str(runs[0]),
        str(runs[1]),
    ]
    assert all(command[command.index("--fixed-tokens") + 1] == "32" for command in commands)
    assert all("--audit-only" in command and "--compare-run-dir" not in command for command in commands)


def setup_request(block=(1, 1)):
    trainer, llm, sidecar, tokenizer, config = tiny_components()
    if block != (1, 1):
        config["memory"]["block_shape"] = list(block)
        trainer, llm, sidecar, tokenizer, config = tiny_components(config)
    raw = torch.arange(15).reshape(3, 5).float().square()
    z, _ = normalize_field(raw)
    row = make_record("test", z, "single_point", {"points": [[2, 3]]})
    request = {"record": row, "raw": raw, "bin": "cells_1_64"}
    normalizer = SimpleNamespace(normalize=lambda x: normalize_field(x))
    config["evaluation"]["max_new_tokens"] = 4
    return trainer, llm, sidecar, tokenizer, config, request, normalizer


@pytest.mark.parametrize("block", [(1, 1), (2, 2)])
def test_timed_generation_matches_existing_decoder_and_reencodes_each_request(block, monkeypatch):
    trainer, llm, sidecar, tokenizer, config, request, normalizer = setup_request(block)
    llm.eval()
    sidecar.eval()
    z = normalizer.normalize(request["raw"])[0]
    before = {k: v.clone() for k, v in sidecar.state_dict().items()}
    reference = trainer.generate_answer(
        llm,
        sidecar,
        tokenizer,
        request["record"],
        z[None],
        torch.device("cpu"),
        torch.float32,
        max_new_tokens=4,
        max_prompt_tokens=2048,
    )
    encodes = []
    projections = []
    hook = sidecar.memory.register_forward_hook(lambda *args: encodes.append(True))
    kv_hooks = [
        bridge.k_proj.register_forward_hook(lambda *args: projections.append(True))
        for bridge in sidecar.bridges
    ]
    original_decode = bench.timed_decode

    def decode_after_field_projection(*args, **kwargs):
        assert all(bridge._projected_memory is not None for bridge in sidecar.bridges)
        return original_decode(*args, **kwargs)

    monkeypatch.setattr(bench, "timed_decode", decode_after_field_projection)
    try:
        for _ in range(2):
            result = bench.measure_request(
                request,
                normalizer,
                llm,
                sidecar,
                tokenizer,
                torch.device("cpu"),
                torch.float32,
                config,
                "interface",
                "natural",
                4,
            )
            for key in ("prediction", "terminated", "generated_tokens", "stop_token_id"):
                assert result[key] == reference[key]
            assert result["request_ms"] >= result["ttft_ms"] > 0
            assert result["memory_tokens"] == (15 if block == (1, 1) else 6)
            assert sidecar._bound_state is None
        assert len(encodes) == 2
        assert len(projections) == 2 * len(sidecar.bridges)
        assert all(torch.equal(v, before[k]) for k, v in sidecar.state_dict().items())
    finally:
        hook.remove()
        for hook in kv_hooks:
            hook.remove()


def test_fixed_decode_runs_full_budget_even_when_every_token_is_EOS():
    trainer, llm, sidecar, tokenizer, _, request, _ = setup_request()
    llm.eval()
    sidecar.bind(None, mode="no_tensor")

    class EOSHead(torch.nn.Module):
        def forward(self, hidden):
            logits = hidden.new_zeros((hidden.shape[0], 256))
            logits[:, tokenizer.eos_token_id] = 100
            return logits

    llm.set_output_embeddings(EOSHead())
    prompt = trainer.encode_prompt(request["record"], tokenizer, 2048)
    natural = bench.timed_decode(llm, tokenizer, prompt, torch.device("cpu"), torch.float32, 5)
    fixed = bench.timed_decode(llm, tokenizer, prompt, torch.device("cpu"), torch.float32, 5, fixed=True)
    assert natural["terminated"] and natural["generated_tokens"] == 1
    assert not fixed["terminated"] and fixed["generated_tokens"] == 5


@pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason="CUDA BF16 required"
)
def test_eager_field_projection_matches_lazy_generation_in_bfloat16():
    trainer, llm, sidecar, tokenizer, config, request, normalizer = setup_request((2, 2))
    device = torch.device("cuda:0")
    llm.to(device=device, dtype=torch.bfloat16).eval()
    sidecar.to(device).eval()
    z = normalizer.normalize(request["raw"])[0]
    reference = trainer.generate_answer(
        llm,
        sidecar,
        tokenizer,
        request["record"],
        z[None],
        device,
        torch.bfloat16,
        max_new_tokens=4,
        max_prompt_tokens=2048,
    )
    projections = []
    hooks = [
        bridge.k_proj.register_forward_hook(lambda *args: projections.append(True))
        for bridge in sidecar.bridges
    ]
    try:
        measured = bench.measure_request(
            request,
            normalizer,
            llm,
            sidecar,
            tokenizer,
            device,
            torch.bfloat16,
            config,
            "interface",
            "natural",
            4,
        )
        assert measured["prediction"] == reference["prediction"]
        assert measured["generated_tokens"] == reference["generated_tokens"]
        assert len(projections) == len(sidecar.bridges)
    finally:
        for hook in hooks:
            hook.remove()


def test_context_overflow_is_recorded_without_generation_or_truncation(monkeypatch):
    trainer, llm, sidecar, tokenizer, config, request, normalizer = setup_request()
    llm.config.max_position_embeddings = 10

    def unexpected(*args, **kwargs):
        pytest.fail("Must not decode over-context requests")

    monkeypatch.setattr(bench, "timed_decode", unexpected)
    result = bench.measure_request(
        request,
        normalizer,
        llm,
        None,
        tokenizer,
        torch.device("cpu"),
        torch.float32,
        config,
        "serialized",
        "natural",
        4,
    )
    assert result["status"] == "context_exceeded" and result["prompt_tokens"] > 10
    assert "prediction" not in result


def test_oom_keeps_failure_and_clears_memory(monkeypatch):
    _, llm, sidecar, tokenizer, config, request, normalizer = setup_request()

    def fail(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("fixture")

    monkeypatch.setattr(bench, "timed_decode", fail)
    result = bench.measure_request(
        request,
        normalizer,
        llm,
        sidecar,
        tokenizer,
        torch.device("cpu"),
        torch.float32,
        config,
        "interface",
        "natural",
        4,
    )
    assert result["status"] == "oom" and sidecar._bound_state is None


def test_summary_pairs_identical_completed_requests_and_keeps_failures():
    rows = []
    for method, latency in (("serialized", 20.0), ("interface", 10.0)):
        for number, status in enumerate(("complete", "length_limit", "oom")):
            rows.append(
                {
                    "method": method,
                    "decode_mode": "natural",
                    "bin": "x",
                    "qa_id": str(number),
                    "repeat": 0,
                    "request_ms": latency,
                    "status": status,
                    "generated_tokens": 4,
                    "ttft_ms": 1.0,
                }
            )
    summary = bench.summarize(rows, [{"bin": "x"}])
    pair = summary["paired_comparisons"][0]
    assert pair["paired_completed_requests"] == 1
    assert pair["serialized_over_interface_time"] == 2
    assert summary["groups"][0]["statuses"] == {"complete": 1, "length_limit": 1, "oom": 1}
    assert summary["groups"][0]["completed_requests_per_active_second"] == pytest.approx(1 / 0.03)


def test_audit_only_cli_leaves_training_artifacts_unchanged(data_fixture, tmp_path, monkeypatch):
    source, qa, config, _ = data_fixture
    run, output = tmp_path / "training", tmp_path / "benchmark"
    run.mkdir()
    config = copy.deepcopy(config)
    config["data"].update(qa_dir=str(qa), hdf5_path=str(source))
    (run / "resolved_config.json").write_text(json.dumps(config), encoding="utf-8")
    dataset = PointReadoutDataset(qa, source, "val")
    identity = dataset.identity
    dataset.close()
    torch.save(
        {
            "checkpoint_type": bench.trainer.CHECKPOINT_TYPE,
            "identity": {"dataset": identity},
            "sidecar": {},
            "step": 17,
        },
        run / "last.pt",
    )
    digests = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in run.iterdir()}
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark",
            "--run-dir",
            str(run),
            "--checkpoint-name",
            "last.pt",
            "--training-status",
            "in_progress",
            "--output-dir",
            str(output),
            "--audit-only",
            "--per-bin",
            "2",
        ],
    )
    bench.main()
    assert digests == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in run.iterdir()}
    assert (output / "selection.json").is_file()
    assert not (output / "requests.jsonl").exists()
    contract = json.loads((output / "contract.json").read_text(encoding="utf-8"))
    assert contract["checkpoint"]["source_training_status"] == "in_progress"


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() != 1,
    reason="Single local CUDA device required for tiny-model orchestration check",
)
def test_full_cli_with_local_tiny_model_only(data_fixture, tmp_path, monkeypatch):
    """Exercise real CUDA timers/peaks and file outputs; no Qwen14B assets used."""
    source, qa, original, _ = data_fixture
    trainer, llm, sidecar, tokenizer, config = tiny_components(original)
    config["data"].update(qa_dir=str(qa), hdf5_path=str(source))
    config["evaluation"]["max_new_tokens"] = 2
    config["training"]["max_target_tokens"] = 2
    trainer.core.set_frozen_llm_execution_mode(llm, checkpoint_training=False)
    dataset = PointReadoutDataset(qa, source, "val")
    identity = trainer.run_identity(config, dataset, llm, tokenizer)
    identity["model_asset"] = {"fixture": "random tiny Qwen, not pretrained Qwen14B"}
    dataset.close()
    run, output = tmp_path / "training", tmp_path / "benchmark"
    run.mkdir()
    (run / "resolved_config.json").write_text(json.dumps(config), encoding="utf-8")
    torch.save(
        {
            "checkpoint_type": trainer.CHECKPOINT_TYPE,
            "identity": identity,
            "sidecar": sidecar.state_dict(),
            "step": 1,
        },
        run / "last.pt",
    )
    # Restore the undecorated backbone before the baseline is measured.
    for index, layer in enumerate(llm.model.layers):
        llm.model.layers[index] = layer.base_layer
    monkeypatch.setattr(trainer.core, "load_tokenizer", lambda args: tokenizer)
    monkeypatch.setattr(
        trainer.core,
        "load_llm_with_bounded_host_memory",
        lambda args, device: (llm.to(device), torch.float32),
    )
    monkeypatch.setattr(trainer, "model_asset_identity", lambda *a, **kw: identity["model_asset"])
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark",
            "--run-dir",
            str(run),
            "--checkpoint-name",
            "last.pt",
            "--training-status",
            "in_progress",
            "--output-dir",
            str(output),
            "--per-bin",
            "1",
            "--repeats",
            "1",
            "--warmup",
            "1",
            "--fixed-tokens",
            "2",
        ],
    )
    bench.main()
    contract = json.loads((output / "contract.json").read_text(encoding="utf-8"))
    assert contract["status"] == "complete" and contract["batch_size"] == 1
    results = [
        json.loads(line) for line in (output / "requests.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert {r["method"] for r in results} == {"interface", "serialized"}
    assert all(r["peak_allocated_gib"] > 0 for r in results)
    assert all(
        r["peak_above_qwen_gib"] == pytest.approx(r["peak_allocated_gib"] - contract["qwen_resident_gib"])
        for r in results
    )
    assert all(r["peak_above_qwen_gib"] >= r["incremental_peak_gib"] for r in results)
    assert all(r["generated_tokens"] == 2 for r in results if r["decode_mode"] == "fixed")
    assert all(r["request_ms"] >= r["ttft_ms"] for r in results)
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert any(p["paired_completed_requests"] for p in summary["paired_comparisons"])
    assert (output / "summary.csv").is_file()
