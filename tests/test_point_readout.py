from __future__ import annotations

import copy
import json
import os
import random
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    sys.path.insert(0, str(path))

from tensor_compression.downstream.point_readout import (
    TASKS,
    LOCATION_TASKS,
    build_prompt,
    make_record,
    normalize_field,
    oracle_answer,
    parse_answer,
    query_points,
    sample_spec,
    score_answer,
    summarize_scores,
    validate_record,
)
from tensor_compression.downstream.point_readout_data import (
    PointReadoutDataset,
    build_dataset,
    load_config,
    write_json,
)
from tensor_compression.workflows.score_point_readout import score_predictions


@pytest.fixture
def z():
    return normalize_field(torch.arange(120).reshape(10, 12).float())[0]


@pytest.mark.parametrize("task", TASKS)
def test_truth_replay_and_reference_scoring(z, task):
    spec = sample_spec(task, z.shape, random.Random(2), z=z)
    row = make_record("state", z, task, spec)
    validate_record(row, z)
    assert score_answer(row, row["answer"])["all_correct"]
    row["oracle"]["values"][0] += 1
    with pytest.raises(ValueError, match="replay|canonical"):
        validate_record(row, z)


def test_region_statistics_use_subregion_of_whole_grid():
    field = torch.tensor([[90.0, 90.0, 90.0], [90.0, 1.0, 3.0], [90.0, 5.0, 7.0]])
    spec = {"start": [2, 2], "size": [2, 2]}
    expected = {"region_mean": 4.0, "region_std": 5.0**0.5, "region_min": 1.0, "region_max": 7.0}
    for task, value in expected.items():
        values, coordinates = oracle_answer(field, task, spec)
        assert values == pytest.approx([value])
        assert coordinates == []
        row = make_record("state", field, task, spec)
        validate_record(row, field)


@pytest.mark.parametrize("task", LOCATION_TASKS)
def test_coordinate_ties_are_complete_pairs_not_fuzzy_values(task):
    field = torch.tensor([[9.0, 9.0, 9.0], [9.0, 1.0, 4.0], [9.0, 4.0, 1.0]])
    spec = {"start": [2, 2], "size": [2, 2], "target": 1.0}
    row = make_record("state", field, task, spec)
    correct = [[2, 3], [3, 2]] if task == "region_argmax" else [[2, 2], [3, 3]]
    assert row["oracle"]["valid_coordinates"] == correct
    for pair in correct:
        score = score_answer(row, json.dumps(pair))
        assert score["all_correct"] and score["scoring_units"] == 1
        assert score["absolute_errors"] == []
    wrong = [correct[0][0], correct[1][1]]
    assert score_answer(row, json.dumps(wrong))["correct_values"] == 0
    for pair in ([2.1, 2], [0, 2], [4, 2]):
        assert score_answer(row, json.dumps(pair))["error"] == "invalid_coordinate"
    assert score_answer(row, "[2, 2, 3, 3]")["error"] == "wrong_value_count"


def test_nearest_value_uses_visible_rounded_target():
    field = torch.tensor([[0.14, 0.11], [0.9, 0.8]])
    spec = {"start": [1, 1], "size": [2, 2], "target": 0.1}
    row = make_record("state", field, "nearest_value_location", spec)
    assert row["oracle"]["values"] == [1, 2]
    assert "0.1" in row["question"]
    sampled = sample_spec("nearest_value_location", [2, 2], random.Random(1), z=field)
    assert sampled["target"] == round(sampled["target"], 1)


def test_coordinate_prompt_uses_no_oracle(z):
    row = make_record("state", z, "region_argmax", {"start": [1, 1], "size": [2, 2]})
    prompt = build_prompt(row)
    row["oracle"] = {"values": "SECRET", "valid_coordinates": "SECRET"}
    row["answer"] = "SECRET"
    assert build_prompt(row) == prompt


def test_region_and_vertical_line_order():
    assert query_points("region_values", {"start": [2, 3], "size": [2, 2]}, [5, 7]) == [
        [2, 3],
        [2, 4],
        [3, 3],
        [3, 4],
    ]
    assert query_points("line_profile", {"start": [1, 7], "step": [1, 0], "count": 3}, [5, 7]) == [
        [1, 7],
        [2, 7],
        [3, 7],
    ]


@pytest.mark.parametrize("points", [[[0, 1]], [[11, 1]], [[1, 13]], [[1.0, 2]], [[True, 1]]])
def test_coordinates_are_strictly_one_based(z, points):
    with pytest.raises(ValueError):
        make_record("state", z, "single_point", {"points": points})


def test_odd_shapes_and_boundary_reads():
    z = normalize_field(torch.arange(17 * 90).reshape(17, 90).float())[0]
    row = make_record("odd", z, "single_point", {"points": [[17, 90]]})
    validate_record(row, z)
    assert "17 by 90" in build_prompt(row)
    assert row["oracle"]["values"] == [float(z[-1, -1])]


def test_prompt_allowlist(z):
    row = make_record("state", z, "single_point", {"points": [[2, 3]]})
    prompt = build_prompt(row)
    poisoned = copy.deepcopy(row)
    poisoned.update(answer="LEAK", state_ref="LEAK", task_type="LEAK", secret="LEAK")
    poisoned["oracle"] = {"values": [999], "query_spec": "LEAK"}
    assert build_prompt(poisoned) == prompt
    assert "LEAK" not in build_prompt(poisoned)
    assert "Choices:" not in prompt and "Options:" not in prompt


@pytest.mark.parametrize(
    "text",
    [
        "[NaN]",
        "[Infinity]",
        "[true]",
        "[[0.2]]",
        "[]",
        "0.2",
        "Answer: [0.2]",
        "[0.2] or [0.3]",
        "[0.2,]",
        "[1e999]",
    ],
)
def test_reject_ambiguous_or_nonfinite_arrays(text):
    assert parse_answer(text)[1] is not None


def test_numeric_equivalence_and_order(z):
    row = make_record("state", z, "multi_point", {"points": [[1, 1], [10, 12]]})
    values = row["oracle"]["values"]
    assert score_answer(row, f"[ {values[0]:.2e}, {values[1]:.2e} ]")["all_correct"]
    assert not score_answer(row, json.dumps(list(reversed(values))))["all_correct"]
    missing = score_answer(row, json.dumps(values[:1]))
    assert not missing["valid"] and missing["correct_values"] == 0 and missing["missing_count"] == 1
    extra = score_answer(row, json.dumps(values + [3]))
    assert extra["error"] == "wrong_value_count" and extra["extra_count"] == 1
    assert score_answer(row, row["answer"], terminated=False)["error"] == "generation_truncated"


def test_tolerance_is_not_relative_to_target(z):
    row = make_record("state", z, "single_point", {"points": [[1, 1]]})
    value = row["oracle"]["values"][0]
    assert score_answer(row, json.dumps([value + 0.19]))["all_correct"]
    assert not score_answer(row, json.dumps([value + 0.21]))["all_correct"]
    with pytest.raises(ValueError, match="rounding"):
        make_record("state", z, "single_point", {"points": [[1, 1]]}, decimals=0, tolerance=0.2)


def test_aggregate_keeps_invalid_answers_in_denominator(z):
    row = make_record("state", z, "single_point", {"points": [[1, 1]]})
    scores = [
        {"task_type": "single_point", "shape": "10x12", "field": "Vx", "score": score_answer(row, text)}
        for text in (row["answer"], "garbage")
    ]
    metrics = summarize_scores(scores)
    assert metrics["valid_rate"] == 0.5
    assert metrics["point_accuracy"] == 0.5
    assert metrics["macro_task_point_accuracy"] == 0.5


def test_mixed_task_macro_gives_each_task_equal_weight(z):
    read = make_record("state", z, "region_values", {"start": [1, 1], "size": [2, 2]})
    locate = make_record("state", z, "region_argmax", {"start": [1, 1], "size": [2, 2]})
    rows = [
        {"task_type": row["task_type"], "shape": "10x12", "field": "Vx", "score": score_answer(row, answer)}
        for row, answer in ((read, read["answer"]), (locate, "[1, 1]"))
    ]
    metrics = summarize_scores(rows)
    assert metrics["scoring_units"] == 5
    assert metrics["unit_accuracy"] == 0.8
    assert metrics["macro_task_answer_accuracy"] == 0.5
    assert metrics["by_answer_kind"]["coordinate"]["answer_accuracy"] == 0


@pytest.fixture
def data_fixture(tmp_path):
    source = tmp_path / "source.h5"
    # Generated fixture only, never a source family offered by the experiment.
    array = np.random.default_rng(5).normal(size=(20, 3, 24, 28)).astype("float32")
    with h5py.File(source, "w") as handle:
        handle.create_dataset("Vx", data=array)
        handle.create_dataset("Vy", data=array * 3 + 7)
    config = load_config(ROOT / "tests/fixtures/field_to_llm_point_readout.yaml", "smoke")
    config["data"].update(fields=["Vx", "Vy"], train_shapes=["8x8", "8x12"], heldout_shapes=["9x11"])
    config["generation"].update(train_states=8, eval_states_per_shape=2)
    output = tmp_path / "qa"
    metadata = build_dataset(config, source, output)
    return source, output, config, metadata


def test_dataset_splits_replay_and_reproducibility(data_fixture, tmp_path):
    source, qa, config, metadata = data_fixture
    sets = [set(ids) for ids in metadata["trajectory_splits"].values()]
    assert all(not a & b for i, a in enumerate(sets) for b in sets[i + 1 :])
    for split in ("train", "val", "test"):
        dataset = PointReadoutDataset(qa, source, split)
        try:
            assert dataset.audit()["questions"] == metadata["counts"][split]
        finally:
            dataset.close()
    repeated = build_dataset(config, source, tmp_path / "repeat")
    assert repeated["files"] == metadata["files"]
    with pytest.raises(FileExistsError):
        build_dataset(config, source, qa)


def test_selected_tasks_and_invalid_statistic_region(data_fixture, tmp_path):
    source, _, config, _ = data_fixture
    config = copy.deepcopy(config)
    config["generation"]["tasks"] = ["single_point", "region_mean", "region_argmax"]
    metadata = build_dataset(config, source, tmp_path / "selected")
    assert metadata["counts"]["train"] == 24
    assert metadata["task_counts"]["train"] == {name: 8 for name in config["generation"]["tasks"]}
    config["generation"]["statistic_region_shapes"] = [[30, 30]]
    with pytest.raises(ValueError, match="region must fit"):
        build_dataset(config, source, tmp_path / "bad_region")


def test_source_mutation_rejected(data_fixture):
    source, qa, _, _ = data_fixture
    dataset = PointReadoutDataset(qa, source, "val")
    try:
        state = dataset.states[dataset.records[0]["state_ref"]]
        r, c = state["top_left"]
        with h5py.File(source, "r+") as handle:
            handle[state["field"]][state["sample_index"], state["time_index"], r, c] += 1
        with pytest.raises(ValueError, match="changed"):
            dataset[0]
    finally:
        dataset.close()


def test_manifest_mutation_and_unfinished_build_rejected(data_fixture):
    source, qa, _, _ = data_fixture
    path = qa / "val.jsonl"
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        PointReadoutDataset(qa, source, "val")
    (qa / ".build_in_progress").touch()
    with pytest.raises(ValueError, match="did not finish"):
        PointReadoutDataset(qa, source, "val")


def test_independent_scorer_missing_duplicates_and_unknown_ids(data_fixture):
    source, qa, _, _ = data_fixture
    dataset = PointReadoutDataset(qa, source, "test")
    try:
        predictions = [{"qa_id": r["qa_id"], "prediction": r["answer"]} for r in dataset.records]
        assert score_predictions(dataset, predictions)["point_accuracy"] == 1
        assert score_predictions(dataset, predictions[:-1])["all_correct_rate"] < 1
        with pytest.raises(ValueError, match="duplicate"):
            score_predictions(dataset, predictions + predictions[:1])
        with pytest.raises(ValueError, match="Unknown"):
            score_predictions(dataset, [{"qa_id": "unknown", "prediction": "[0]"}])
    finally:
        dataset.close()


class CharacterTokenizer:
    pad_token_id, bos_token_id, eos_token_id = 0, 1, 2
    chat_template = "test-native-chat-v1"

    def __call__(self, text, add_special_tokens=True, truncation=False):
        return {"input_ids": ([1] if add_special_tokens else []) + [ord(c) + 3 for c in text]}

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(n - 3) if n >= 3 else f"<{n}>" for n in ids)

    def get_vocab(self):
        return {f"token_{i}": i for i in range(256)}

    def get_chat_template(self):
        return self.chat_template

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, **kwargs):
        ids = [self.bos_token_id]
        for message in messages:
            ids.extend(
                self(f"{message['role']}:\n{message['content']}", add_special_tokens=False)["input_ids"]
            )
            ids.extend([self.eos_token_id, ord("\n") + 3])
        if add_generation_prompt:
            ids.extend(self("assistant:\n", add_special_tokens=False)["input_ids"])
        return ids


def tiny_components(config=None):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from tensor_compression.workflows import train_point_readout as trainer

    torch.set_num_threads(1)
    torch.manual_seed(123)
    if config is None:
        config = load_config(ROOT / "tests/fixtures/field_to_llm_point_readout.yaml", "smoke")
    config = copy.deepcopy(config)
    config["model"].update(torch_dtype="float32", gradient_checkpointing=False)
    config["spatial_adapter"].update(adapter_dim=16, adapter_layers=1, adapter_heads=2)
    config["cross_attention"].update(layers_1based=[1, 2], bridge_dim=16, heads=2, gate_init=0.2)
    config["memory"].update(value_fourier_bands=1, value_hidden_dim=8)
    config["field_encoder"]["model"]["base_channels"] = 8
    config["training"].update(max_prompt_tokens=2048, max_target_tokens=96)
    llm = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=256,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=4096,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
    )
    args = trainer.model_args(config)
    encoder, spatial, _, _ = trainer.core.build_scratch_memory_components(args, (1, 16, 16))
    sidecar, _ = trainer.core.build_sidecar(llm, spatial, args, torch.device("cpu"), encoder)
    return trainer, llm, sidecar, CharacterTokenizer(), config


def test_answer_masking_and_no_truncation(z):
    from tensor_compression.workflows.train_point_readout import training_tensors

    row = make_record("state", z, "multi_point", {"points": [[1, 1], [10, 12]]})
    tokenizer = CharacterTokenizer()
    training = {"max_prompt_tokens": 2048, "max_target_tokens": 96}
    ids, mask, labels = training_tensors([row], tokenizer, training)
    first = int(labels.ne(-100).nonzero()[0, 1])
    assert bool(labels[0, :first].eq(-100).all())
    assert int(labels[0, -1]) == tokenizer.eos_token_id
    supervised = labels[0, labels[0].ne(-100)].tolist()
    assert tokenizer.decode(supervised[:-1]) == row["answer"]
    assert "assistant:\n" in tokenizer.decode(ids[0, :first].tolist())
    assert torch.equal(ids[labels.ne(-100)], labels[labels.ne(-100)])
    assert bool(mask.all())
    with pytest.raises(ValueError, match="Prompt"):
        training_tensors([row], tokenizer, {**training, "max_prompt_tokens": 4})
    with pytest.raises(ValueError, match="Answer"):
        training_tensors([row], tokenizer, {**training, "max_target_tokens": 1})


def test_native_chat_is_required_and_prefix_must_match(z):
    from tensor_compression.workflows.train_point_readout import encode_prompt, training_tensors

    row = make_record("state", z, "single_point", {"points": [[1, 1]]})
    tokenizer = CharacterTokenizer()
    tokenizer.chat_template = None
    with pytest.raises(ValueError, match="native chat template"):
        encode_prompt(row, tokenizer, 2048)

    class BrokenPrefix(CharacterTokenizer):
        def apply_chat_template(self, *args, **kwargs):
            result = super().apply_chat_template(*args, **kwargs)
            if not kwargs["add_generation_prompt"]:
                result[0] = 99
            return result

    with pytest.raises(ValueError, match="prefix"):
        training_tensors([row], BrokenPrefix(), {"max_prompt_tokens": 2048, "max_target_tokens": 96})


def test_huggingface_native_template_and_supervision(z):
    """Exercise the real Transformers chat API, including special-token boundaries."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast
    from tensor_compression.workflows.train_point_readout import training_tensors, encode_prompt

    backend = Tokenizer(
        WordLevel(
            {
                "[UNK]": 0,
                "<|endoftext|>": 1,
                "<|im_start|>": 2,
                "<|im_end|>": 3,
                "[": 4,
                "]": 5,
                "0": 6,
                ".": 7,
                "3": 8,
            },
            unk_token="[UNK]",
        )
    )
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        additional_special_tokens=["<|im_start|>"],
    )
    tokenizer.chat_template = (
        "{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>\n' }}"
        "{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
    )
    row = make_record("state", z, "single_point", {"points": [[1, 1]]})
    row["answer"] = "[0.3]"
    prompt = encode_prompt(row, tokenizer, 2048)
    ids, _, labels = training_tensors([row], tokenizer, {"max_prompt_tokens": 2048, "max_target_tokens": 96})
    assert ids[0, : len(prompt)].tolist() == prompt
    assert labels[0, : len(prompt)].eq(-100).all()
    assert ids[0, len(prompt) :].tolist() == tokenizer("[0.3]", add_special_tokens=False)["input_ids"] + [
        tokenizer.eos_token_id
    ]


@pytest.mark.skipif(
    not os.environ.get("FIELD_TO_LLM_MODEL_DIR"),
    reason="Set FIELD_TO_LLM_MODEL_DIR for actual local tokenizer checks",
)
def test_local_qwen_chat_template_for_all_tasks(z):
    """Uses only local tokenizer/config assets, never downloads or loads model weights."""
    from types import SimpleNamespace
    from transformers import AutoTokenizer, GenerationConfig
    from tensor_compression.workflows.train_point_readout import (
        encode_prompt,
        training_tensors,
        generation_stop_ids,
    )

    path = os.environ["FIELD_TO_LLM_MODEL_DIR"]
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    generation = GenerationConfig.from_pretrained(path, local_files_only=True)
    llm = SimpleNamespace(generation_config=generation)
    assert set(generation.eos_token_id) <= set(generation_stop_ids(llm, tokenizer))
    for task in TASKS:
        row = make_record("state", z, task, sample_spec(task, z.shape, random.Random(2), z=z))
        prompt = encode_prompt(row, tokenizer, 384)
        assert tokenizer.decode(prompt).endswith("<|im_start|>assistant\n")
        ids, _, labels = training_tensors(
            [row], tokenizer, {"max_prompt_tokens": 384, "max_target_tokens": 96}
        )
        assert ids[0, : len(prompt)].tolist() == prompt
        answer = labels[0, labels[0].ne(-100)].tolist()
        assert answer[-1] == tokenizer.eos_token_id
        assert tokenizer.decode(answer[:-1]) == row["answer"]


@pytest.mark.parametrize("eos_source", ["generation_config", "config"])
def test_generation_recognizes_alternative_eos_without_emitting_it(z, monkeypatch, eos_source):
    trainer, llm, sidecar, tokenizer, _ = tiny_components()
    llm.eval()
    sidecar.eval()
    alternate = 5  # A second EOS, different from tokenizer.eos_token_id.
    getattr(llm, eos_source).eos_token_id = [tokenizer.eos_token_id, alternate]
    row = make_record("state", z, "single_point", {"points": [[1, 1]]})
    sequence = iter(tokenizer("[0.3]", add_special_tokens=False)["input_ids"] + [alternate])

    def next_logits(hidden):
        logits = hidden.new_full((hidden.shape[0], 256), -100)
        logits[:, next(sequence)] = 100
        return logits

    monkeypatch.setattr(llm.get_output_embeddings(), "forward", next_logits)
    result = trainer.generate_answer(
        llm,
        sidecar,
        tokenizer,
        row,
        z[None],
        torch.device("cpu"),
        torch.float32,
        max_prompt_tokens=2048,
        max_new_tokens=12,
    )
    assert result == {
        "prediction": "[0.3]",
        "terminated": True,
        "stop_token_id": alternate,
        "generated_tokens": 6,
    }
    assert sidecar._bound_state is None


def test_backward_reaches_field_and_bridges_but_not_qwen(z):
    trainer, llm, sidecar, tokenizer, config = tiny_components()
    llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainer.core.set_frozen_llm_execution_mode(llm, checkpoint_training=True)
    sidecar.train()
    row = make_record("state", z, "single_point", {"points": [[1, 1]]})
    try:
        loss, _ = trainer.training_loss(
            llm,
            sidecar,
            tokenizer,
            [row],
            z[None, None],
            torch.device("cpu"),
            torch.float32,
            config["training"],
        )
        loss.backward()
        assert sidecar.bridges[0].gate.grad.abs() > 0
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0 for p in sidecar.memory.field_encoder.parameters()
        )
        side_ids = {id(p) for p in sidecar.parameters()}
        assert all(p.grad is None and not p.requires_grad for p in llm.parameters() if id(p) not in side_ids)
    finally:
        sidecar.clear()


def test_cached_generation_matches_uncached_and_clears_memory(z):
    trainer, llm, sidecar, tokenizer, _ = tiny_components()
    llm.eval()
    sidecar.eval()
    row = make_record("state", z, "single_point", {"points": [[1, 1]]})
    kwargs = dict(max_prompt_tokens=2048, max_new_tokens=5)
    cached = trainer.generate_answer(
        llm, sidecar, tokenizer, row, z[None], torch.device("cpu"), torch.float32, use_cache=True, **kwargs
    )
    uncached = trainer.generate_answer(
        llm, sidecar, tokenizer, row, z[None], torch.device("cpu"), torch.float32, use_cache=False, **kwargs
    )
    assert cached == uncached
    assert sidecar._bound_state is None
    assert all(bridge._memory is None for bridge in sidecar.bridges)
    # A second, different-shaped field must also bind cleanly after cached decoding.
    other = normalize_field(torch.arange(7 * 9).reshape(7, 9).float())[0]
    other_row = make_record("other", other, "single_point", {"points": [[7, 9]]})
    trainer.generate_answer(
        llm, sidecar, tokenizer, other_row, other[None], torch.device("cpu"), torch.float32, **kwargs
    )
    assert sidecar._bound_state is None


def test_generation_exception_clears_bound_memory(z, monkeypatch):
    trainer, llm, sidecar, tokenizer, _ = tiny_components()
    row = make_record("state", z, "single_point", {"points": [[1, 1]]})

    def fail(*args, **kwargs):
        raise RuntimeError("injected decoder failure")

    monkeypatch.setattr(llm.model, "forward", fail)
    with pytest.raises(RuntimeError, match="injected"):
        trainer.generate_answer(
            llm, sidecar, tokenizer, row, z[None], torch.device("cpu"), torch.float32, max_prompt_tokens=2048
        )
    assert sidecar._bound_state is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_bfloat16_cuda_training_and_generation(z):
    if not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA device does not support BF16")
    trainer, llm, sidecar, tokenizer, config = tiny_components()
    device = torch.device("cuda")
    llm.to(device=device, dtype=torch.bfloat16)
    sidecar.to(device=device, dtype=torch.float32)
    llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainer.core.set_frozen_llm_execution_mode(llm, checkpoint_training=True)
    sidecar.train()
    row = make_record("state", z, "multi_point", {"points": [[1, 1], [10, 12]]})
    try:
        loss, _ = trainer.training_loss(
            llm, sidecar, tokenizer, [row], z[None, None], device, torch.bfloat16, config["training"]
        )
        loss.backward()
        assert torch.isfinite(sidecar.bridges[0].gate.grad)
    finally:
        sidecar.clear()
    trainer.core.set_frozen_llm_execution_mode(llm, checkpoint_training=False)
    sidecar.eval()
    result = trainer.generate_answer(
        llm,
        sidecar,
        tokenizer,
        row,
        z[None],
        device,
        torch.bfloat16,
        max_prompt_tokens=2048,
        max_new_tokens=3,
    )
    assert result["generated_tokens"] <= 3
    assert sidecar._bound_state is None


def test_batching_has_no_duplication_and_is_deterministic(data_fixture):
    from tensor_compression.workflows.train_point_readout import shape_batches

    source, qa, _, _ = data_fixture
    dataset = PointReadoutDataset(qa, source, "train")
    try:
        batches = shape_batches(dataset.records, 3, 42, 0)
        assert sorted(i for batch in batches for i in batch) == list(range(len(dataset)))
        assert all(len({tuple(dataset.records[i]["grid_shape"]) for i in b}) == 1 for b in batches)
        assert batches == shape_batches(dataset.records, 3, 42, 0)
        assert batches != shape_batches(dataset.records, 3, 42, 1)
    finally:
        dataset.close()


def test_batch32_preserves_tail_samples_and_reports_actual_size():
    from tensor_compression.workflows.train_point_readout import (
        shape_batches,
        batch_statistics,
        planned_updates,
    )

    rows = [{"grid_shape": [2, 3]} for _ in range(35)] + [{"grid_shape": [3, 2]} for _ in range(11)]
    batches = shape_batches(rows, 32, 42, 0)
    assert sorted(map(len, batches)) == [3, 11, 32]
    assert sorted(i for batch in batches for i in batch) == list(range(46))
    stats = batch_statistics(batches, 32)
    assert stats["questions_per_epoch"] == 46
    assert stats["micro_batch_mean"] == pytest.approx(46 / 3)
    assert stats["partial_micro_batches_per_epoch"] == 2
    assert planned_updates(rows, {"batch_size": 32, "epochs": 2, "gradient_accumulation_steps": 1}, 42) == 6


def test_overwrite_preserves_old_run_and_rejects_unrecognized_directory(tmp_path):
    from tensor_compression.workflows.train_point_readout import prepare_output_directory

    output = tmp_path / "run"
    output.mkdir()
    (output / "last.pt").write_bytes(b"original checkpoint")
    with pytest.raises(FileExistsError):
        prepare_output_directory(output)
    with pytest.raises(ValueError, match="recognized"):
        prepare_output_directory(output, overwrite=True)
    for name in ("contract.json", "resolved_config.json"):
        (output / name).write_text("{}")
    with pytest.raises(ValueError, match="resume"):
        prepare_output_directory(output, overwrite=True, resume=True)
    prepare_output_directory(output, overwrite=True)
    assert not list(output.iterdir())
    backups = list(tmp_path.glob("run.backup-*"))
    assert len(backups) == 1
    assert (backups[0] / "last.pt").read_bytes() == b"original checkpoint"


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--batch-size", "0"),
        ("--gradient-accumulation-steps", "-1"),
        ("--save-every-updates", "0"),
        ("--eval-every-updates", "-2"),
    ],
)
def test_invalid_training_override_fails_before_output_creation(tmp_path, monkeypatch, flag, value):
    from tensor_compression.workflows import train_point_readout as trainer

    output = tmp_path / "unused"
    monkeypatch.setattr(
        sys, "argv", ["train_point_readout.py", "--profile", "full", "--output-dir", str(output), flag, value]
    )
    with pytest.raises(SystemExit) as error:
        trainer.main()
    assert error.value.code == 2
    assert not output.exists()


@pytest.mark.parametrize("block", [1, 2])
def test_true_batch32_matches_question_weighted_single_sample_gradients(block):
    trainer, llm, sidecar, tokenizer, config = tiny_components()
    config["memory"]["block_shape"] = [block, block]
    trainer, llm, sidecar, tokenizer, config = tiny_components(config)
    sidecar.eval()
    llm.eval()
    fields = torch.randn(32, 1, 3, 5)
    rows = [make_record(str(i), fields[i, 0], "single_point", {"points": [[1, 1]]}) for i in range(32)]
    loss, _ = trainer.training_loss(
        llm, sidecar, tokenizer, rows, fields, torch.device("cpu"), torch.float32, config["training"]
    )
    loss.backward()
    expected_loss = loss.detach()
    expected_gradients = {
        name: p.grad.clone() for name, p in sidecar.named_parameters() if p.grad is not None
    }
    sidecar.clear()
    sidecar.zero_grad(set_to_none=True)
    actual_loss = 0.0
    for i in range(32):
        loss, _ = trainer.training_loss(
            llm,
            sidecar,
            tokenizer,
            rows[i : i + 1],
            fields[i : i + 1],
            torch.device("cpu"),
            torch.float32,
            config["training"],
        )
        (loss / 32).backward()
        actual_loss += loss.detach() / 32
        sidecar.clear()
    torch.testing.assert_close(actual_loss, expected_loss, rtol=1e-5, atol=1e-6)
    for name, p in sidecar.named_parameters():
        if name in expected_gradients:
            torch.testing.assert_close(p.grad, expected_gradients[name], rtol=2e-4, atol=2e-6)


def test_automatic_training_budget_respects_selected_tasks(data_fixture):
    from tensor_compression.workflows.train_point_readout import planned_updates

    source, qa, config, _ = data_fixture
    dataset = PointReadoutDataset(qa, source, "train")
    try:
        training = {**config["training"], "max_updates": None, "epochs": 2}
        assert planned_updates(dataset.records, training, 42) == 44
        subset = [r for r in dataset.records if r["task_type"] == "single_point"]
        assert planned_updates(subset, training, 42) == 4
        assert planned_updates(subset, {**training, "max_updates": 7}, 42) == 7
    finally:
        dataset.close()


def test_resume_rejects_wrong_protocol_or_changed_contract():
    from tensor_compression.workflows.train_point_readout import CHECKPOINT_TYPE, validate_resume

    with pytest.raises(ValueError, match="multiple-choice"):
        validate_resume({"checkpoint_type": "old"}, {})
    with pytest.raises(ValueError, match="differs"):
        validate_resume(
            {"checkpoint_type": CHECKPOINT_TYPE, "identity": {"dataset": "old"}}, {"dataset": "new"}
        )


def test_resume_binds_native_template_and_generation_stops(data_fixture):
    source, qa, initial, _ = data_fixture
    trainer, llm, _, tokenizer, config = tiny_components(initial)
    dataset = PointReadoutDataset(qa, source, "train")
    try:
        identity = trainer.run_identity(config, dataset, llm, tokenizer)
        old = {k: v for k, v in identity.items() if k != "text_encoding"}
        with pytest.raises(ValueError, match="chat template/stop protocol"):
            trainer.validate_resume({"checkpoint_type": trainer.CHECKPOINT_TYPE, "identity": old}, identity)
        llm.generation_config.eos_token_id = [tokenizer.eos_token_id, 5]
        changed = trainer.run_identity(config, dataset, llm, tokenizer)
        assert changed["text_encoding"]["stop_token_ids"] == [2, 5]
        with pytest.raises(ValueError, match="chat template/stop protocol"):
            trainer.validate_resume(
                {"checkpoint_type": trainer.CHECKPOINT_TYPE, "identity": identity}, changed
            )
        tokenizer.chat_template = "another-native-template"
        assert (
            trainer.run_identity(config, dataset, llm, tokenizer)["text_encoding"] != changed["text_encoding"]
        )
    finally:
        dataset.close()


def test_local_model_identity_tracks_weight_contents_and_allows_relocation(tmp_path):
    from tensor_compression.workflows.train_point_readout import model_asset_identity

    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    for path in (first, second):
        (path / "model.safetensors").write_bytes(b"weight fixture")
    expected = model_asset_identity(str(first), None)
    assert model_asset_identity(str(second), None) == expected
    (second / "model.safetensors").write_bytes(b"different weights")
    assert model_asset_identity(str(second), None) != expected


@pytest.mark.parametrize("block", [None, 2], ids=["legacy", "2x2"])
def test_training_resume_and_independent_test_evaluation(data_fixture, tmp_path, monkeypatch, block):
    """Exercise the actual CLI loop with a tiny real Qwen, including interrupted resume."""
    import yaml
    from transformers import Qwen2ForCausalLM
    from tensor_compression.workflows import train_point_readout as trainer

    source, qa, initial, _ = data_fixture
    _, example_llm, _, tokenizer, config = tiny_components(initial)
    llm_config = copy.deepcopy(example_llm.config)
    config["model"]["gradient_checkpointing"] = True
    config["training"].update(
        max_updates=2,
        log_interval=1,
        save_every_updates=1,
        eval_every_updates=1,
        gradient_accumulation_steps=2,
    )
    config["training"]["max_target_tokens"] = 48
    config["evaluation"]["max_new_tokens"] = 48
    config["experiment_profile"] = "test"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump({"profiles": {"smoke": config}}), encoding="utf-8")

    def load_model(args, device):
        torch.manual_seed(123)
        llm = Qwen2ForCausalLM(copy.deepcopy(llm_config)).to(device)
        llm.config.use_cache = False
        if args.llm_gradient_checkpointing:
            llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        return llm, torch.float32

    monkeypatch.setattr(trainer.core, "load_tokenizer", lambda args: tokenizer)
    monkeypatch.setattr(trainer.core, "load_llm_with_bounded_host_memory", load_model)
    base = [
        "train_point_readout.py",
        "--config",
        str(config_path),
        "--profile",
        "smoke",
        "--qa-dir",
        str(qa),
        "--hdf5-path",
        str(source),
        "--device",
        "cpu",
        "--batch-size",
        "3",
        "--gradient-accumulation-steps",
        "2",
        "--save-every-updates",
        "1",
        "--eval-every-updates",
        "1",
    ]
    if block:
        base += ["--block-shape", str(block), str(block)]

    def run(out, *extra):
        monkeypatch.setattr(sys, "argv", base + ["--output-dir", str(out), *extra])
        trainer.main()

    uninterrupted = tmp_path / "complete"
    run(uninterrupted)
    assert (uninterrupted / "best.pt").exists()
    assert not list(uninterrupted.glob("test*"))
    expected = torch.load(uninterrupted / "last.pt", weights_only=True)
    resolved = json.loads((uninterrupted / "resolved_config.json").read_text())
    assert resolved["training"]["batch_size"] == 3
    entries = [json.loads(line) for line in (uninterrupted / "train.jsonl").read_text().splitlines()]
    assert all(entry["questions_in_update"] == sum(entry["micro_batch_sizes"]) for entry in entries)
    assert any(3 in entry["micro_batch_sizes"] for entry in entries)
    interrupted = tmp_path / "interrupted"
    run(interrupted, "--stop-after-updates", "1")
    summary = json.loads((interrupted / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "stopped" and summary["step"] == 1 and summary["planned_updates"] == 2
    assert torch.load(interrupted / "last.pt", weights_only=True)["validation_pending"]
    run(interrupted, "--resume", str(interrupted / "last.pt"), "--console-every-updates", "1", "--verbose")
    resumed = torch.load(interrupted / "last.pt", weights_only=True)
    with pytest.raises(ValueError, match="another experiment|differs"):
        run(interrupted, "--resume", str(interrupted / "last.pt"), "--batch-size", "2")
    assert json.loads((interrupted / "run_summary.json").read_text(encoding="utf-8"))["status"] == "completed"
    assert resumed["step"] == expected["step"] == 2
    assert not resumed["validation_pending"]
    assert [
        json.loads(line)["step"] for line in (interrupted / "validation.jsonl").read_text().splitlines()
    ] == [1, 2]
    assert (resumed["epoch"], resumed["cursor"]) == (expected["epoch"], expected["cursor"])
    for name in expected["sidecar"]:
        torch.testing.assert_close(resumed["sidecar"][name], expected["sidecar"][name], rtol=0, atol=0)
    # Recreate a final-step checkpoint saved before validation; resume must finish
    # validation even though no optimizer updates remain, and produce best.pt.
    pending = tmp_path / "pending_final.pt"
    torch.save({**expected, "validation_pending": True, "best": -1.0}, pending)
    recovered = tmp_path / "recovered_final"
    run(recovered, "--resume", str(pending))
    assert (recovered / "best.pt").exists()
    assert torch.load(recovered / "last.pt", weights_only=True)["step"] == 2
    evaluation = tmp_path / "test_eval"
    run(evaluation, "--resume", str(interrupted / "best.pt"), "--evaluate-only", "--split", "test")
    online = json.loads((evaluation / "test_metrics.json").read_text(encoding="utf-8"))
    dataset = PointReadoutDataset(qa, source, "test")
    try:
        predictions = [
            json.loads(line)
            for line in (evaluation / "test_predictions.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        offline = score_predictions(dataset, predictions)
        assert online["point_accuracy"] == offline["point_accuracy"]
        assert online["questions"] == len(dataset)
        for prediction, record in zip(predictions, dataset.records):
            ph = block or 1
            h, w = record["grid_shape"]
            assert prediction["field_tokens"] == ((h + ph - 1) // ph) * ((w + ph - 1) // ph)
    finally:
        dataset.close()

    # Benchmark the same test questions on an untouched tiny Qwen and verify that
    # the baseline never constructs an encoder/adapter/bridge.
    from tensor_compression.workflows import benchmark_point_readout as benchmark

    monkeypatch.setattr(benchmark.AutoConfig, "from_pretrained", lambda *a, **k: copy.deepcopy(llm_config))

    def forbidden_sidecar(*args, **kwargs):
        raise AssertionError("Baseline must not construct a field sidecar")

    monkeypatch.setattr(trainer.core, "build_sidecar", forbidden_sidecar)
    baseline_output = tmp_path / "baseline"
    baseline_args = [
        "benchmark_point_readout.py",
        "--config",
        str(evaluation / "resolved_config.json"),
        "--profile",
        "smoke",
        "--qa-dir",
        str(qa),
        "--hdf5-path",
        str(source),
        "--split",
        "test",
        "--device",
        "cpu",
        "--compare-predictions",
        str(evaluation / "test_predictions.jsonl"),
    ]
    if block:
        baseline_args += ["--block-shape", str(block), str(block)]
    monkeypatch.setattr(sys, "argv", baseline_args + ["--output-dir", str(baseline_output)])
    benchmark.main()
    comparison = json.loads((baseline_output / "comparison.json").read_text())
    baseline = json.loads((baseline_output / "test_metrics.json").read_text())
    assert comparison["overall"]["questions"] == online["questions"] == baseline["questions"]
    assert comparison["seen_shapes"]["interface"] == online["seen_shapes"]["macro_task_answer_accuracy"]
    assert json.loads((baseline_output / "baseline_contract.json").read_text())["trainable_parameters"] == 0
    wrong_comparison = tmp_path / "wrong_comparison"
    wrong_comparison.mkdir()
    (wrong_comparison / "test_predictions.jsonl").write_bytes(
        (evaluation / "test_predictions.jsonl").read_bytes()
    )
    contract = json.loads((evaluation / "contract.json").read_text())
    contract["dataset"] = "different_dataset"
    write_json(wrong_comparison / "contract.json", contract)
    invalid_args = list(baseline_args)
    invalid_args[invalid_args.index("--compare-predictions") + 1] = str(
        wrong_comparison / "test_predictions.jsonl"
    )
    monkeypatch.setattr(sys, "argv", invalid_args + ["--output-dir", str(tmp_path / "bad_baseline")])
    with pytest.raises(ValueError, match="Interface contract differs"):
        benchmark.main()

    def forbidden_model(*args, **kwargs):
        raise AssertionError("Audit-only must not load model weights")

    monkeypatch.setattr(trainer.core, "load_llm_with_bounded_host_memory", forbidden_model)
    audit_output = tmp_path / "baseline_audit"
    monkeypatch.setattr(sys, "argv", baseline_args + ["--output-dir", str(audit_output), "--audit-only"])
    benchmark.main()
    assert (audit_output / "data_and_prompt_audit.json").exists()
    assert not (audit_output / "test_metrics.json").exists()
    # Audit keeps every overflow; evaluation emits a failed row for every question.
    for audit_only in (True, False):
        overflow_output = tmp_path / f"overflow_{audit_only}"
        argv = baseline_args + ["--output-dir", str(overflow_output), "--max-prompt-tokens", "10"]
        monkeypatch.setattr(sys, "argv", argv + (["--audit-only"] if audit_only else []))
        if audit_only:
            benchmark.main()
        else:
            monkeypatch.setattr(trainer.core, "load_llm_with_bounded_host_memory", load_model)
            benchmark.main()
        report = json.loads((overflow_output / "data_and_prompt_audit.json").read_text())
        assert report["over_limit_questions"] == report["questions"] == online["questions"]
        assert not report["complete_split_fits"]
        assert len(benchmark.read_jsonl(overflow_output / "prompt_lengths.jsonl")) == report["questions"]
        if audit_only:
            assert not (overflow_output / "test_predictions.jsonl").exists()
        else:
            rows = benchmark.read_jsonl(overflow_output / "test_predictions.jsonl")
            assert len(rows) == report["questions"]
            assert all(row["status"] == "prompt_limit_exceeded" for row in rows)
            metrics = json.loads((overflow_output / "test_metrics.json").read_text())
            assert metrics["answer_accuracy"] == metrics["execution"]["completion_rate"] == 0
            paired = json.loads((overflow_output / "comparison.json").read_text())
            assert paired["common_completed"]["comparison"] is None


def test_epoch_budget_tail_and_signal_exit(data_fixture, tmp_path, monkeypatch):
    import signal
    import yaml
    from transformers import Qwen2ForCausalLM

    source, qa, initial, _ = data_fixture
    trainer, example_llm, _, tokenizer, config = tiny_components(initial)
    llm_config = copy.deepcopy(example_llm.config)
    config["training"].update(max_updates=None, epochs=2, log_interval=1)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump({"profiles": {"full": config}}), encoding="utf-8")
    monkeypatch.setattr(trainer.core, "load_tokenizer", lambda args: tokenizer)
    monkeypatch.setattr(
        trainer.core,
        "load_llm_with_bounded_host_memory",
        lambda args, device: (Qwen2ForCausalLM(copy.deepcopy(llm_config)).to(device), torch.float32),
    )
    # Isolate the training budget/interrupt behavior; generation is covered by the integration test above.
    monkeypatch.setattr(
        trainer,
        "evaluate",
        lambda *a, **k: {
            "seen_shapes": {"macro_task_answer_accuracy": 0.0},
            "heldout_shapes": None,
            "valid_rate": 0.0,
            "errors": {},
            "questions": 66,
            "elapsed_seconds": 0.0,
            "generation_batches": 66,
            "batch_parity_checked": 0,
            "batch_parity_mismatches": 0,
        },
    )
    base = [
        "train_point_readout.py",
        "--config",
        str(config_path),
        "--profile",
        "full",
        "--qa-dir",
        str(qa),
        "--hdf5-path",
        str(source),
        "--device",
        "cpu",
        "--batch-size",
        "32",
        "--gradient-accumulation-steps",
        "3",
        "--epochs",
        "2",
        "--save-every-updates",
        "100",
        "--eval-every-updates",
        "100",
    ]
    out = tmp_path / "epochs"
    monkeypatch.setattr(sys, "argv", base + ["--output-dir", str(out)])
    trainer.main()
    entries = [json.loads(line) for line in (out / "train.jsonl").read_text().splitlines()]
    assert sum(entry["questions_in_update"] for entry in entries) == 88 * 2
    assert len(entries[-1]["micro_batch_sizes"]) == 2
    resolved = out / "resolved_config.json"
    assert load_config(resolved, "full")["training"]["batch_size"] == 32
    assert isinstance(load_config(resolved, "full")["training"]["lr"], float)
    with pytest.raises(ValueError):
        load_config(resolved, "smoke")

    original_loss = trainer.training_loss

    def interrupt_after_loss(*args, **kwargs):
        result = original_loss(*args, **kwargs)
        signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        return result

    monkeypatch.setattr(trainer, "training_loss", interrupt_after_loss)
    out = tmp_path / "interrupted"
    monkeypatch.setattr(sys, "argv", base + ["--output-dir", str(out)])
    with pytest.raises(SystemExit) as error:
        trainer.main()
    assert error.value.code == 130
    assert (out / "last.pt").is_file()
    assert json.loads((out / "run_summary.json").read_text())["status"] == "stopped"


def test_baseline_serializes_entire_field_exactly_and_no_oracle(z):
    from tensor_compression.workflows.benchmark_point_readout import (
        serialized_messages,
        encode_serialized_prompt,
    )

    row = make_record("state", z, "single_point", {"points": [[1, 1]]})
    messages = serialized_messages(row, z[None])
    matrix = json.loads(messages[1]["content"].splitlines()[2])
    assert matrix == z.tolist()
    assert row["question"] in messages[1]["content"]
    poisoned = {**row, "oracle": "SECRET", "answer": "SECRET", "task_type": "SECRET", "state_ref": "SECRET"}
    assert serialized_messages(poisoned, z) == messages
    with pytest.raises(ValueError, match="Truncation is forbidden"):
        encode_serialized_prompt(row, z, CharacterTokenizer(), 10)
    with pytest.raises(ValueError, match="complete public grid"):
        serialized_messages(row, z[:2, :2])


def test_benchmark_pairing_rescores_answers_and_requires_complete_coverage(data_fixture):
    from tensor_compression.workflows.benchmark_point_readout import (
        score_complete_predictions,
        compare_metrics,
    )

    source, qa, _, _ = data_fixture
    dataset = PointReadoutDataset(qa, source, "val")
    try:
        for index, state in enumerate(dataset.states.values()):
            state["source_id"] = f"source_{index % 2}"
        perfect = [
            {"qa_id": row["qa_id"], "prediction": row["answer"], "terminated": True}
            for row in dataset.records
        ]
        correct = score_complete_predictions(dataset, perfect)
        assert sum(group["questions"] for group in correct["by_output_length_bucket"].values()) == len(
            dataset
        )
        wrong = [{**p, "prediction": "garbage", "score": {"all_correct": True}} for p in perfect]
        incorrect = score_complete_predictions(dataset, wrong)
        paired = compare_metrics(incorrect, correct)
        assert paired["overall"]["interface_minus_baseline_pp"] == 100
        assert all(
            group["interface_minus_baseline_pp"] == 100
            for group in paired["by_output_length_bucket"].values()
        )
        assert set(paired["by_source_id"]) == {"source_0", "source_1"}
        assert sum(group["questions"] for group in paired["by_source_id"].values()) == len(dataset)
        assert paired["heldout_shapes"]["interface"] == 1
        assert paired["seen_shapes"]["by_task_type"]["single_point"]["interface_minus_baseline_pp"] == 100
        for predictions in (perfect[:-1], perfect + perfect[:1], [{**perfect[0], "qa_id": "alien"}]):
            with pytest.raises(ValueError):
                score_complete_predictions(dataset, predictions)
        with pytest.raises(ValueError, match="terminated"):
            score_complete_predictions(
                dataset, [{k: v for k, v in p.items() if k != "terminated"} for p in perfect]
            )
    finally:
        dataset.close()


def test_baseline_prompt_audit_reserves_answer_budget(data_fixture, tmp_path):
    from tensor_compression.workflows.benchmark_point_readout import audit_prompts

    source, qa, _, _ = data_fixture
    dataset = PointReadoutDataset(qa, source, "val")
    try:
        report = audit_prompts(
            dataset, CharacterTokenizer(), tmp_path, split="val", context_limit=100000, max_new_tokens=256
        )
        assert report["max_prompt_tokens"] == 99744
        assert report["complete_split_fits"]
        # Exactly enough space for the longest prompt and the complete answer.
        maximum = report["prompt_tokens_max"]
        fits = audit_prompts(
            dataset,
            CharacterTokenizer(),
            tmp_path,
            split="val",
            context_limit=maximum + 256,
            max_new_tokens=256,
        )
        assert fits["complete_split_fits"]
        exceeds = audit_prompts(
            dataset,
            CharacterTokenizer(),
            tmp_path,
            split="val",
            context_limit=maximum + 255,
            max_new_tokens=256,
            max_prompt_tokens=100000,
        )
        assert exceeds["over_limit_questions"] > 0
        assert exceeds["max_prompt_tokens"] == maximum - 1
        for groups in exceeds["coverage"].values():
            assert sum(group["questions"] for group in groups.values()) == len(dataset)
            assert sum(group["over_limit"] for group in groups.values()) == exceeds["over_limit_questions"]
        with pytest.raises(ValueError, match="answer budget"):
            audit_prompts(
                dataset, CharacterTokenizer(), tmp_path, split="val", context_limit=256, max_new_tokens=256
            )
    finally:
        dataset.close()


def test_baseline_mixed_failures_keep_full_denominator_and_unbiased_common_set(data_fixture):
    from tensor_compression.workflows.benchmark_point_readout import (
        compare_predictions,
        score_complete_predictions,
    )

    source, qa, _, _ = data_fixture
    dataset = PointReadoutDataset(qa, source, "val")
    try:
        baseline = [
            {"qa_id": row["qa_id"], "prediction": row["answer"], "terminated": True}
            for row in dataset.records
        ]
        interface = copy.deepcopy(baseline)
        for index, status in enumerate(("context_exceeded", "oom", "length_limit")):
            # Even a perfect-looking answer in a failed request must count as wrong.
            baseline[index].update(status=status, terminated=False)
        baseline[3]["prediction"] = "invalid JSON"
        interface[4].update(status="oom", terminated=False)
        metrics = score_complete_predictions(dataset, baseline)
        assert metrics["questions"] == len(dataset)
        assert metrics["answer_accuracy"] == pytest.approx((len(dataset) - 4) / len(dataset))
        assert metrics["execution"]["completed"] == len(dataset) - 3
        assert metrics["execution"]["completion_rate"] == pytest.approx((len(dataset) - 3) / len(dataset))
        assert metrics["errors"]["context_exceeded"] == metrics["errors"]["oom"] == 1
        assert sum(group["total"] for group in metrics["execution"]["by_task_type"].values()) == len(dataset)
        result = compare_predictions(dataset, baseline, interface)
        common = result["common_completed"]
        assert common["questions"] == len(dataset) - 4
        assert baseline[3]["qa_id"] in common["qa_ids"]  # Invalid answers are not selection criteria.
        assert common["baseline_metrics"]["answer_accuracy"] == pytest.approx(
            (len(dataset) - 5) / (len(dataset) - 4)
        )
        assert common["interface_metrics"]["answer_accuracy"] == 1
        assert result["overall"]["baseline_answer_accuracy"] == metrics["answer_accuracy"]
        with pytest.raises(ValueError, match="every question"):
            compare_predictions(dataset, baseline, interface[:-1])
        with pytest.raises(ValueError, match="status"):
            score_complete_predictions(dataset, [{**baseline[0], "terminated": True}, *baseline[1:]])
        failed = [{**p, "status": "oom", "terminated": False} for p in baseline]
        empty = compare_predictions(dataset, failed, interface)["common_completed"]
        assert empty["questions"] == 0 and empty["qa_ids"] == []
        assert empty["baseline_metrics"] is empty["comparison"] is None
    finally:
        dataset.close()


def test_baseline_request_continues_after_context_overflow_and_oom(z, monkeypatch):
    from tensor_compression.workflows import benchmark_point_readout as benchmark

    row = make_record("state", z, "single_point", {"points": [[1, 1]]})
    tokenizer = CharacterTokenizer()
    length = len(benchmark.encode_serialized_prompt(row, z, tokenizer, 100000))
    audit = {"model_context_tokens": length + 8, "max_new_tokens": 8, "max_prompt_tokens": length}
    calls, collected, emptied = [], [], []

    def generate(*args, **kwargs):
        calls.append(True)
        if len(calls) == 1:
            raise torch.cuda.OutOfMemoryError("injected request OOM")
        return {"prediction": row["answer"], "terminated": True, "generated_tokens": 4}

    monkeypatch.setattr(benchmark.trainer, "generate_from_prompt", generate)
    monkeypatch.setattr(benchmark.gc, "collect", lambda: collected.append(True))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(True))

    def run(settings):
        return benchmark.generate_prediction(
            row, z, None, tokenizer, torch.device("cuda:0"), torch.float32, settings, use_cache=True
        )

    overflow = run({**audit, "model_context_tokens": length + 7})
    assert overflow["status"] == "context_exceeded" and calls == []
    oom = run(audit)
    assert oom["status"] == "oom" and oom["generated_tokens"] is None
    assert "injected" in oom["failure_reason"] and collected == emptied == [True]
    succeeded = run(audit)
    assert succeeded["status"] == "complete" and succeeded["prediction"] == row["answer"]
    assert len(calls) == 2

    def programming_error(*args, **kwargs):
        raise RuntimeError("unexpected model error")

    monkeypatch.setattr(benchmark.trainer, "generate_from_prompt", programming_error)
    with pytest.raises(RuntimeError, match="unexpected model error"):
        run(audit)


def test_baseline_cli_mixed_overflow_oom_and_completed_answers(data_fixture, tmp_path, monkeypatch):
    import yaml
    from tensor_compression.workflows import benchmark_point_readout as benchmark

    source, qa, initial, _ = data_fixture
    trainer, llm, _, tokenizer, config = tiny_components(initial)
    config["evaluation"]["max_new_tokens"] = 8
    config["training"]["max_target_tokens"] = 8
    dataset = PointReadoutDataset(qa, source, "val")
    try:
        ids = [row["qa_id"] for row in dataset.records]
        lengths = [
            len(benchmark.encode_serialized_prompt(row, field, tokenizer, 100000)) for row, field in dataset
        ]
    finally:
        dataset.close()
    limit = sorted(lengths)[len(lengths) // 2]
    llm.config.max_position_embeddings = limit + 8
    config_path = tmp_path / "baseline.yaml"
    config_path.write_text(yaml.safe_dump({"profiles": {"smoke": config}}), encoding="utf-8")
    monkeypatch.setattr(trainer.core, "load_tokenizer", lambda args: tokenizer)
    monkeypatch.setattr(benchmark.AutoConfig, "from_pretrained", lambda *a, **k: copy.deepcopy(llm.config))
    monkeypatch.setattr(trainer.core, "load_llm_with_bounded_host_memory", lambda *a: (llm, torch.float32))
    monkeypatch.setattr(trainer, "model_asset_identity", lambda *a, **k: {"fixture": "tiny model"})
    calls = []

    def generate(*args, **kwargs):
        calls.append(True)
        if len(calls) == 1:
            raise torch.cuda.OutOfMemoryError("injected request OOM")
        return {"prediction": "malformed", "terminated": True, "generated_tokens": 2, "stop_token_id": 2}

    monkeypatch.setattr(trainer, "generate_from_prompt", generate)
    output = tmp_path / "results"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "baseline",
            "--config",
            str(config_path),
            "--profile",
            "smoke",
            "--split",
            "val",
            "--qa-dir",
            str(qa),
            "--hdf5-path",
            str(source),
            "--device",
            "cpu",
            "--output-dir",
            str(output),
        ],
    )
    benchmark.main()
    rows = benchmark.read_jsonl(output / "val_predictions.jsonl")
    assert [row["qa_id"] for row in rows] == ids
    metrics = json.loads((output / "val_metrics.json").read_text())
    counts = metrics["execution"]["status_counts"]
    assert counts["context_exceeded"] == sum(length > limit for length in lengths) > 0
    assert counts["oom"] == 1 and counts["complete"] == len(calls) - 1 > 0
    assert sum(counts.values()) == metrics["questions"] == len(ids)
    assert metrics["answer_accuracy"] == 0
    assert metrics["execution"]["completion_rate"] == pytest.approx(counts["complete"] / len(ids))


def test_server_field_inspection_and_download_checksum(data_fixture, tmp_path):
    import hashlib
    from tensor_compression.workflows.check_field_qa_environment import inspect_fields
    from tensor_compression.workflows.download_pdebench_field import verify

    source, _, _, _ = data_fixture
    result = inspect_fields(source, ["Vx", "Vy"])
    assert result["Vx"] == [20, 3, 24, 28]
    with pytest.raises(ValueError):
        inspect_fields(source, ["missing"])
    artifact = tmp_path / "download.part"
    artifact.write_bytes(b"complete fixture")
    verify(artifact, hashlib.md5(b"complete fixture").hexdigest())
    with pytest.raises(ValueError, match="MD5 mismatch"):
        verify(artifact, hashlib.md5(b"incomplete fixture").hexdigest())


def test_local_model_preflight_requires_all_indexed_shards_and_tensor_names(tmp_path):
    from safetensors.torch import save_file
    from tensor_compression.workflows.check_field_qa_environment import inspect_weight_files

    shard_a, shard_b = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
    index = {"weight_map": {"a": shard_a, "b": shard_b}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    save_file({"a": torch.ones(2)}, str(tmp_path / shard_a))
    with pytest.raises(FileNotFoundError, match="Missing/empty"):
        inspect_weight_files(tmp_path)
    save_file({"wrong_name": torch.ones(2)}, str(tmp_path / shard_b))
    with pytest.raises(ValueError, match="indexed tensors"):
        inspect_weight_files(tmp_path)
    save_file({"b": torch.ones(2)}, str(tmp_path / shard_b))
    result = inspect_weight_files(tmp_path)
    assert result["weight_files"] == [shard_a, shard_b]
    assert result["weight_size_gib"] == sum(p.stat().st_size for p in tmp_path.glob("*.safetensors")) / 2**30


def test_local_model_preflight_rejects_truncated_safetensors(tmp_path):
    from safetensors import SafetensorError
    from safetensors.torch import save_file
    from tensor_compression.workflows.check_field_qa_environment import inspect_weight_files

    shard = tmp_path / "model.safetensors"
    save_file({"a": torch.ones(16)}, str(shard))
    assert inspect_weight_files(tmp_path)["weight_files"] == [shard.name]
    shard.write_bytes(shard.read_bytes()[:-1])
    with pytest.raises(SafetensorError):
        inspect_weight_files(tmp_path)


def test_download_refuses_aria2_partial_without_starting_curl(tmp_path, monkeypatch):
    from tensor_compression.workflows import download_pdebench_field as downloader

    partial = tmp_path / "source.hdf5.part"
    partial.write_bytes(b"preserve downloaded ranges")
    control = partial.with_name(partial.name + ".aria2")
    control.write_bytes(b"preserve aria2 progress")
    calls = []
    monkeypatch.setattr(downloader.subprocess, "run", lambda *args, **kwargs: calls.append(args))
    with pytest.raises(ValueError, match="aria2 control file"):
        downloader.download_partial(partial)
    assert not calls
    assert partial.read_bytes() == b"preserve downloaded ranges"
    assert control.read_bytes() == b"preserve aria2 progress"


def test_download_restarts_partial_transfer_without_discarding_bytes(tmp_path, monkeypatch):
    import subprocess
    from tensor_compression.workflows import download_pdebench_field as downloader

    partial = tmp_path / "source.hdf5.part"
    partial.write_bytes(b"existing")
    calls, sleeps = [], []

    def transfer(command, check):
        assert check and command[command.index("--continue-at") + 1] == "-"
        assert command[command.index("--output") + 1] == str(partial)
        calls.append(partial.read_bytes())
        with partial.open("ab") as handle:
            handle.write(b"more")
        if len(calls) == 1:
            raise subprocess.CalledProcessError(18, command)

    monkeypatch.setattr(downloader.subprocess, "run", transfer)
    monkeypatch.setattr(downloader.time, "sleep", sleeps.append)
    downloader.download_partial(partial, resume_retries=1)
    assert calls == [b"existing", b"existingmore"]
    assert partial.read_bytes() == b"existingmoremore"
    assert sleeps == [10]


@pytest.mark.parametrize("exit_code,attempts", [(18, 3), (22, 1), (23, 1)])
def test_download_retries_are_bounded_and_preserve_failed_file(tmp_path, monkeypatch, exit_code, attempts):
    import subprocess
    from tensor_compression.workflows import download_pdebench_field as downloader

    partial = tmp_path / "source.hdf5.part"
    partial.write_bytes(b"keep")
    calls = []

    def fail(command, check):
        calls.append(command)
        raise subprocess.CalledProcessError(exit_code, command)

    monkeypatch.setattr(downloader.subprocess, "run", fail)
    monkeypatch.setattr(downloader.time, "sleep", lambda seconds: None)
    with pytest.raises(subprocess.CalledProcessError):
        downloader.download_partial(partial, resume_retries=2)
    assert len(calls) == attempts
    assert partial.read_bytes() == b"keep"
