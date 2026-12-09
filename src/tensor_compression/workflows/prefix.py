"""Train the spatial-prefix initializer and provide shared MCQ scoring utilities."""

from __future__ import annotations
import argparse
import atexit
import copy
import gc
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import OrderedDict, defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler, get_worker_info
from torch.utils.data.distributed import DistributedSampler
from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
from tensor_compression.workflows.alignment import (
    TensorPatchAlignmentAdapter,
    synchronize_gradients,
    distributed_is_initialized,
    distributed_rank,
    distributed_world_size,
    is_main_process,
)
from tensor_compression.downstream.patch_qa_contract import (
    PATCH_LATENT_AUDIT_FORMAT,
    PATCH_LATENT_FORMAT,
    PATCH_MATCHED_QA_FORMAT,
    PATCH_QA_BUILD_MARKER,
    PATCH_QA_FORMAT,
    PATCH_QA_PROMPT_CONTRACT,
    MATCHED_GROUP_FORMAT,
    canonical_normalization,
    canonical_path,
    latent_identity_from_record,
    latent_qa_stats_from_record,
    sha256_file,
    validate_stage1_alignment_checkpoint_payload,
    validate_patch_latent_payload,
)
from tensor_compression.downstream.patch_qa_prompt import build_prompt
from tensor_compression.downstream.field_io import resolve_device
from tensor_compression.integrations import WandbLogger
from tensor_compression.utils import dump_json
from tensor_compression.utils.pipeline_config import (
    environment_override,
    first_nested,
    load_yaml_mapping,
    require_args,
    resolve_path_string,
    set_default,
    value_to_csv,
)

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers import logging as transformers_logging
except ImportError as exc:
    raise ImportError(
        "src/tensor_compression/workflows/prefix.py requires transformers. Install it with: pip install transformers accelerate safetensors"
    ) from exc
IGNORE_INDEX = -100
SUPPORTED_BASELINE_MODES = {"correct", "no_latent", "zero_latent", "shuffled", "shuffled_stats"}
LATENT_CHANNEL_POLICIES = frozenset({"all", "value_only"})
DIRECT_ALIGNMENT_ARCHITECTURES = frozenset({"alignment_adapter"})


def is_direct_alignment_architecture(value: str) -> bool:
    return str(value) in DIRECT_ALIGNMENT_ARCHITECTURES


def apply_latent_channel_policy(
    latent: torch.Tensor, policy: str, *, source: str | Path | None = None
) -> torch.Tensor:
    normalized = str(policy)
    if normalized not in LATENT_CHANNEL_POLICIES:
        raise ValueError(
            f"Unsupported latent channel policy {policy!r}; expected one of {sorted(LATENT_CHANNEL_POLICIES)}."
        )
    if normalized == "all":
        return latent
    if latent.ndim != 3 or int(latent.shape[0]) < 1:
        suffix = f" from {source}" if source is not None else ""
        raise ValueError(
            f"value_only latent policy requires [C,H,W] with at least one channel; got {tuple(latent.shape)}{suffix}."
        )
    value_only = torch.zeros_like(latent)
    value_only[0].copy_(latent[0])
    return value_only


def model_identifier_leaf(value: str | Path) -> str:
    normalized = str(value).strip().replace("\\", "/").rstrip("/")
    return normalized.rsplit("/", 1)[-1].casefold() if normalized else ""


def validate_stage1_model_identity(
    checkpoint_args: Mapping[str, Any], current_model_name_or_path: str | Path
) -> None:
    checkpoint_model = str(checkpoint_args.get("model_name_or_path", "")).strip()
    current_model = str(current_model_name_or_path).strip()
    if not checkpoint_model:
        raise ValueError(
            "The Stage-1 checkpoint does not record model_name_or_path, so its frozen-LLM identity cannot be verified for direct Stage 2."
        )
    if not current_model:
        raise ValueError("Stage 2 does not specify model_name_or_path.")
    if model_identifier_leaf(checkpoint_model) != model_identifier_leaf(current_model):
        raise ValueError(
            f"Stage-1 and Stage-2 must use the same frozen LLM. Checkpoint model={checkpoint_model!r}, current model={current_model!r}."
        )


def validate_stage1_teacher_supervision(checkpoint: Mapping[str, Any]) -> dict[str, Any] | None:
    """Validate the Stage-1 hidden-trajectory contract without loading loss-only transforms."""
    raw_version = checkpoint.get("checkpoint_version", 0)
    try:
        checkpoint_version = int(raw_version)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Stage-1 checkpoint_version must be an integer, got {raw_version!r}.") from exc
    raw_metadata = checkpoint.get("teacher_supervision")
    if raw_metadata is None:
        if checkpoint_version >= 3:
            raise ValueError("Stage-1 checkpoint version 3 or newer is missing teacher_supervision metadata.")
        return None
    if not isinstance(raw_metadata, Mapping):
        raise ValueError("Stage-1 teacher_supervision must be a mapping.")
    raw_layers = raw_metadata.get("layers")
    raw_auxiliary_layers = raw_metadata.get("auxiliary_layers")
    if (
        not isinstance(raw_layers, Sequence)
        or isinstance(raw_layers, (str, bytes))
        or (not isinstance(raw_auxiliary_layers, Sequence))
        or isinstance(raw_auxiliary_layers, (str, bytes))
    ):
        raise ValueError("Stage-1 teacher layers and auxiliary_layers must be numeric sequences.")
    try:
        primary_layer = int(raw_metadata["primary_layer"])
        layers = [int(layer) for layer in raw_layers]
        auxiliary_layers = [int(layer) for layer in raw_auxiliary_layers]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "Stage-1 teacher_supervision must define integer primary_layer, layers, and auxiliary_layers."
        ) from exc
    if primary_layer <= 0 or not layers or any((layer <= 0 for layer in layers)):
        raise ValueError("Stage-1 teacher layers must use positive 1-based transformer block indices.")
    if layers != sorted(set(layers)):
        raise ValueError(f"Stage-1 teacher layers must be sorted and unique, got {layers}.")
    if primary_layer not in layers:
        raise ValueError(f"Stage-1 primary teacher layer {primary_layer} is absent from layers={layers}.")
    expected_auxiliary = sorted(set(layers) - {primary_layer})
    if auxiliary_layers != expected_auxiliary:
        raise ValueError(
            f"Stage-1 auxiliary teacher layers disagree with the complete layer list: expected={expected_auxiliary}, observed={auxiliary_layers}."
        )
    raw_weights = raw_metadata.get("auxiliary_layer_weights")
    if not isinstance(raw_weights, Mapping):
        raise ValueError("Stage-1 teacher_supervision is missing auxiliary_layer_weights.")
    try:
        auxiliary_weight_pairs = [(int(layer), float(weight)) for layer, weight in raw_weights.items()]
    except (TypeError, ValueError) as exc:
        raise ValueError("Stage-1 auxiliary teacher weights must map layer indices to numbers.") from exc
    auxiliary_weights = dict(auxiliary_weight_pairs)
    if len(auxiliary_weights) != len(auxiliary_weight_pairs):
        raise ValueError("Stage-1 auxiliary teacher weights contain duplicate numeric layer keys.")
    if sorted(auxiliary_weights) != expected_auxiliary:
        raise ValueError(
            f"Stage-1 auxiliary teacher weights do not cover exactly the auxiliary layers: layers={expected_auxiliary}, weights={sorted(auxiliary_weights)}."
        )
    if any((not math.isfinite(weight) or weight <= 0.0 for weight in auxiliary_weights.values())):
        raise ValueError("Stage-1 auxiliary teacher weights must be finite and positive.")
    primary_transform = str(raw_metadata.get("primary_feature_transform", ""))
    if primary_transform not in {"none", "projection", "whitening"}:
        raise ValueError(
            f"Stage-1 primary_feature_transform must be none, projection, or whitening; got {primary_transform!r}."
        )
    auxiliary_transform = str(raw_metadata.get("auxiliary_feature_transform", ""))
    if auxiliary_transform != "native_centered_and_branch_mean":
        raise ValueError(
            f"Stage-1 auxiliary_feature_transform has an unsupported contract: {auxiliary_transform!r}."
        )
    return {
        "primary_layer": primary_layer,
        "layers": layers,
        "auxiliary_layers": auxiliary_layers,
        "auxiliary_layer_weights": {str(layer): auxiliary_weights[layer] for layer in expected_auxiliary},
        "primary_feature_transform": primary_transform,
        "auxiliary_feature_transform": auxiliary_transform,
    }


def _configured_checkpoint_path(value: Any) -> Path | None:
    raw = str(value or "").strip()
    if raw.lower() in {"", "none", "null"}:
        return None
    return Path(raw).expanduser().resolve()


def validate_direct_alignment_provenance(
    *,
    metadata_checkpoint: Any,
    configured_checkpoint: Any,
    adapter_checkpoint: Any,
    require_metadata_checkpoint: bool,
) -> dict[str, Any]:
    paths = {
        "qa_metadata": _configured_checkpoint_path(metadata_checkpoint),
        "patch_qa_config": _configured_checkpoint_path(configured_checkpoint),
        "adapter_init": _configured_checkpoint_path(adapter_checkpoint),
    }
    if require_metadata_checkpoint and paths["qa_metadata"] is None:
        raise ValueError(
            "Formal direct Stage 2 requires QA metadata to record the Stage-1 alignment checkpoint. Regenerate the QA assets with the current build_tensor_patch_qa.py."
        )
    if paths["adapter_init"] is None:
        raise ValueError("Direct Stage 2 requires adapter.init_checkpoint from Stage 1.")
    reference_name = "qa_metadata" if paths["qa_metadata"] is not None else "patch_qa_config"
    reference = paths[reference_name]
    if reference is None:
        raise ValueError(
            "Direct Stage 2 cannot establish QA/adapter provenance: neither QA metadata nor patch_qa.alignment_checkpoint identifies Stage 1."
        )
    mismatches = {name: path for name, path in paths.items() if path is not None and path != reference}
    if mismatches:
        rendered = ", ".join((f"{name}={path}" for name, path in paths.items() if path is not None))
        raise ValueError(
            "Direct Stage 2 must use exactly the Stage-1 checkpoint that generated the QA latent cache. "
            + rendered
        )
    return {
        "validated": True,
        "reference": reference_name,
        "checkpoint": str(reference),
        "sources": {name: str(path) if path is not None else None for name, path in paths.items()},
    }


def validate_stage2_warm_start_file(args: argparse.Namespace) -> Path | None:
    """Fail before distributed/model startup when Stage-2B's parent is absent."""
    return None


def validate_adapter_loss_contract(args):
    """The prefix ranking objective compares field input with a zero prefix."""
    if float(args.ranking_loss_weight) > 0 and args.ranking_loss_negative != "no_latent":
        raise ValueError("Prefix ranking requires ranking_loss_negative=no_latent.")


LOCAL_QUESTION_ANCHOR_TEXT = "Tensor evidence requested:"
_ACTIVE_RUN_LIFECYCLE: "RunLifecycle | None" = None


def initialize_distributed_device(requested_device: str, distributed_timeout_seconds: float) -> torch.device:
    timeout_seconds = float(distributed_timeout_seconds)
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0.0:
        raise ValueError("llm_training.distributed_timeout_seconds must be finite and positive.")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return resolve_device(requested_device)
    if not torch.cuda.is_available():
        raise RuntimeError("Distributed Stage-2 training requires CUDA and the NCCL backend.")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if local_rank < 0 or local_rank >= torch.cuda.device_count():
        raise ValueError(
            f"LOCAL_RANK={local_rank} is invalid for {torch.cuda.device_count()} visible CUDA devices."
        )
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", init_method="env://", timeout=timedelta(seconds=timeout_seconds))
    return torch.device("cuda", local_rank)


def distributed_barrier() -> None:
    if distributed_is_initialized():
        dist.barrier()


def run_on_rank_zero_and_broadcast(operation, stage: str) -> Any:
    """Execute rank-0-only work while making failures visible to every rank."""
    if not distributed_is_initialized():
        return operation()
    original_error: BaseException | None = None
    envelope: dict[str, Any] | None = None
    if is_main_process():
        try:
            envelope = {"ok": True, "value": operation()}
        except BaseException as exc:
            original_error = exc
            envelope = {"ok": False, "error_type": type(exc).__name__, "error_message": str(exc)[:4000]}
    payload = [envelope]
    dist.broadcast_object_list(payload, src=0)
    received = payload[0]
    if not isinstance(received, Mapping) or not bool(received.get("ok", False)):
        error_type = (
            str(received.get("error_type", "RuntimeError"))
            if isinstance(received, Mapping)
            else "RuntimeError"
        )
        error_message = (
            str(received.get("error_message", "rank 0 returned an invalid status envelope"))
            if isinstance(received, Mapping)
            else "rank 0 returned an invalid status envelope"
        )
        if original_error is not None:
            raise original_error
        raise RuntimeError(f"Rank-0 {stage} failed with {error_type}: {error_message}")
    return received.get("value")


def build_distributed_run_dir(output_root: str | Path, run_name: str) -> Path:
    if not distributed_is_initialized():
        return build_run_dir(output_root, run_name)
    path = run_on_rank_zero_and_broadcast(
        lambda: str(build_run_dir(output_root, run_name)), "run directory creation"
    )
    if not isinstance(path, str) or not path:
        raise RuntimeError("Rank 0 broadcast an invalid Stage-2 run directory.")
    return Path(path)


@torch.no_grad()
def synchronize_module_from_rank_zero(module: nn.Module) -> None:
    if not distributed_is_initialized():
        return
    for parameter in module.parameters():
        dist.broadcast(parameter.data, src=0)
    for buffer in module.buffers():
        dist.broadcast(buffer.data, src=0)


def average_trainable_gradients(module: nn.Module) -> None:
    synchronize_gradients([module])


def optimizer_parameter_audit(
    optimizer: torch.optim.Optimizer, module: nn.Module, *, allow_frozen_parameters: bool = False
) -> dict[str, int]:
    """Verify that optimizer membership matches the intended adapter boundary."""
    module_parameters = list(module.parameters())
    module_ids = {id(parameter) for parameter in module_parameters}
    trainable_ids = {id(parameter) for parameter in module_parameters if parameter.requires_grad}
    optimizer_parameters = [
        parameter for group in optimizer.param_groups for parameter in group.get("params", [])
    ]
    optimizer_ids = [id(parameter) for parameter in optimizer_parameters]
    duplicate_count = len(optimizer_ids) - len(set(optimizer_ids))
    missing_count = len(trainable_ids - set(optimizer_ids))
    outside_module_count = len(set(optimizer_ids) - module_ids)
    frozen_count = len((set(optimizer_ids) & module_ids) - trainable_ids)
    extra_count = outside_module_count + (0 if allow_frozen_parameters else frozen_count)
    if duplicate_count or missing_count or extra_count:
        raise RuntimeError(
            f"Stage-2 optimizer parameter audit failed: duplicates={duplicate_count}, missing_trainable={missing_count}, outside_module={outside_module_count}, frozen_in_optimizer={frozen_count}, extra={extra_count}."
        )
    return {
        "trainable_parameters": sum(
            (parameter.numel() for parameter in module_parameters if parameter.requires_grad)
        ),
        "optimizer_parameters": sum((parameter.numel() for parameter in optimizer_parameters)),
        "optimizer_tensor_count": len(optimizer_parameters),
        "optimizer_duplicate_tensor_count": duplicate_count,
        "optimizer_missing_trainable_tensor_count": missing_count,
        "optimizer_extra_tensor_count": extra_count,
        "optimizer_outside_module_tensor_count": outside_module_count,
        "optimizer_frozen_tensor_count": frozen_count,
        "optimizer_allows_frozen_parameters": int(bool(allow_frozen_parameters)),
    }


def assert_finite_gradients(module: nn.Module, context: str) -> None:
    """Fail at the first update containing a non-finite trainable gradient."""
    invalid: list[str] = []
    for name, parameter in module.named_parameters():
        if parameter.grad is not None and (not bool(torch.isfinite(parameter.grad).all())):
            invalid.append(str(name))
    if invalid:
        preview = ", ".join(invalid[:8])
        raise FloatingPointError(
            f"Non-finite gradients detected in {context}: {preview}{(' ...' if len(invalid) > 8 else '')}."
        )


def average_trainable_gradients_by_record_count(
    module: nn.Module, local_record_count: int, device: torch.device
) -> int:
    """Synchronize accumulated record-sum gradients and convert them to a global record mean."""
    local_count = int(local_record_count)
    if local_count <= 0:
        raise ValueError("Cannot normalize accumulated gradients with zero local records.")
    average_trainable_gradients(module)
    count_tensor = torch.tensor([float(local_count)], dtype=torch.float64, device=device)
    if distributed_is_initialized():
        dist.all_reduce(count_tensor, op=dist.ReduceOp.SUM)
    global_count = int(round(float(count_tensor.item())))
    if global_count <= 0:
        raise RuntimeError("Distributed gradient normalization received zero global records.")
    scale = float(distributed_world_size()) / float(global_count)
    with torch.no_grad():
        for parameter in module.parameters():
            if parameter.grad is not None:
                parameter.grad.mul_(scale)
    return global_count


def distributed_sum_scalars(values: Mapping[str, float], device: torch.device) -> dict[str, float]:
    names = list(values)
    tensor = torch.tensor([float(values[name]) for name in names], dtype=torch.float64, device=device)
    if distributed_is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return {name: float(value) for name, value in zip(names, tensor.cpu().tolist())}


def numeric_quantile(values: Sequence[float], probability: float) -> float:
    if not values:
        return 0.0
    ordered = sorted((float(value) for value in values))
    position = max(0.0, min(1.0, float(probability))) * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def gather_cuda_memory(device: torch.device) -> list[dict[str, float]]:
    if device.type != "cuda":
        return []
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    local = torch.tensor(
        [free_bytes, total_bytes, torch.cuda.memory_allocated(device)], dtype=torch.int64, device=device
    )
    if distributed_is_initialized():
        gathered = [torch.empty_like(local) for _ in range(distributed_world_size())]
        dist.all_gather(gathered, local)
    else:
        gathered = [local]
    return [
        {
            "rank": float(rank),
            "free_gib": float(values[0].item()) / 1024**3,
            "total_gib": float(values[1].item()) / 1024**3,
            "allocated_gib": float(values[2].item()) / 1024**3,
        }
        for rank, values in enumerate(gathered)
    ]


def read_host_memory_snapshot(proc_root: str | Path = "/proc") -> dict[str, float]:
    """Read Linux host memory without adding a process-monitoring dependency."""
    root = Path(proc_root)
    meminfo_path = root / "meminfo"
    status_path = root / "self" / "status"
    if not meminfo_path.exists():
        return {}
    meminfo: dict[str, int] = {}
    with meminfo_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            name, separator, raw_value = line.partition(":")
            if not separator:
                continue
            parts = raw_value.strip().split()
            if not parts:
                continue
            try:
                value_kib = int(parts[0])
            except ValueError:
                continue
            meminfo[name] = value_kib
    process_rss_kib = 0
    if status_path.exists():
        with status_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    parts = line.partition(":")[2].strip().split()
                    if parts:
                        process_rss_kib = int(parts[0])
                    break
    divisor = 1024**2
    return {
        "total_gib": float(meminfo.get("MemTotal", 0)) / divisor,
        "available_gib": float(meminfo.get("MemAvailable", meminfo.get("MemFree", 0))) / divisor,
        "process_rss_gib": float(process_rss_kib) / divisor,
    }


def gather_host_memory(device: torch.device) -> list[dict[str, float]]:
    snapshot = read_host_memory_snapshot()
    if not snapshot:
        return []
    local = torch.tensor(
        [snapshot["total_gib"], snapshot["available_gib"], snapshot["process_rss_gib"]],
        dtype=torch.float64,
        device=device,
    )
    if distributed_is_initialized():
        gathered = [torch.empty_like(local) for _ in range(distributed_world_size())]
        dist.all_gather(gathered, local)
    else:
        gathered = [local]
    return [
        {
            "rank": float(rank),
            "total_gib": float(values[0].item()),
            "available_gib": float(values[1].item()),
            "process_rss_gib": float(values[2].item()),
        }
        for rank, values in enumerate(gathered)
    ]


def enforce_host_memory_floor(
    device: torch.device, minimum_available_gib: float, stage: str
) -> list[dict[str, float]]:
    reports = gather_host_memory(device)
    available = [item["available_gib"] for item in reports if item["available_gib"] > 0]
    if available and float(minimum_available_gib) > 0 and (min(available) < float(minimum_available_gib)):
        raise RuntimeError(
            f"Host memory safety guard stopped {stage}: MemAvailable={min(available):.2f} GiB is below the configured floor {float(minimum_available_gib):.2f} GiB. Reduce ranks/workers/cache or use a host with more RAM."
        )
    return reports


def local_timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def atomic_dump_json(path: str | Path, payload: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    try:
        dump_json(temporary, payload)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def append_jsonl(path: str | Path, payload: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(dict(payload), ensure_ascii=True, allow_nan=False)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(serialized + "\n")


def atomic_torch_save(path: str | Path, payload: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


class RunLifecycle:

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.started_at = local_timestamp()
        self.started_monotonic = time.monotonic()
        self.finished = False
        self.last_payload: dict[str, Any] | None = None
        self._write("running")
        atexit.register(self._finish_at_exit)

    def _payload(self, status: str, error: BaseException | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status": status,
            "started_at": self.started_at,
            "ended_at": None if status == "running" else local_timestamp(),
            "duration_seconds": (
                None if status == "running" else round(time.monotonic() - self.started_monotonic, 3)
            ),
            "timezone": datetime.now().astimezone().tzname(),
        }
        if error is not None:
            payload["error_type"] = type(error).__name__
            payload["error_message"] = str(error)[:2000]
        return payload

    def _write(self, status: str, error: BaseException | None = None) -> dict[str, Any]:
        timing = self._payload(status, error)
        summary_path = self.run_dir / "run_summary.json"
        if summary_path.exists():
            try:
                with summary_path.open("r", encoding="utf-8") as handle:
                    summary = json.load(handle)
                if not isinstance(summary, dict):
                    raise ValueError("run_summary.json must contain a JSON object")
                summary["timing"] = timing
                atomic_dump_json(summary_path, summary)
            except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
                timing["run_summary_update_error"] = f"{type(exc).__name__}: {str(exc)[:1000]}"
        self.last_payload = timing
        atomic_dump_json(self.run_dir / "run_timing.json", timing)
        return timing

    def finish(self, status: str, error: BaseException | None = None) -> dict[str, Any]:
        if self.finished:
            return dict(self.last_payload or self._payload(status, error))
        self.finished = True
        return self._write(status, error)

    def _finish_at_exit(self) -> None:
        if not self.finished:
            self.finish("aborted_or_failed")


def last_nonpadding_indices(attention_mask: torch.Tensor) -> torch.Tensor:
    if attention_mask.ndim != 2:
        raise ValueError(f"Expected a [batch,tokens] attention mask, got {tuple(attention_mask.shape)}.")
    valid = attention_mask.to(dtype=torch.bool)
    if int(valid.shape[1]) == 0:
        raise ValueError("Natural-language questions must contain at least one token.")
    positions = torch.arange(valid.shape[1], device=valid.device).unsqueeze(0).expand_as(valid)
    return positions.masked_fill(~valid, -1).max(dim=1).values


def _all_visible_soft_prompt_mask(
    soft_embeds: torch.Tensor, *, dtype: torch.dtype = torch.long
) -> torch.Tensor:
    return torch.ones(
        (int(soft_embeds.shape[0]), int(soft_embeds.shape[1])), dtype=dtype, device=soft_embeds.device
    )


def prefix_attention_mask(adapter, soft_embeds, mode="correct", *, dtype=torch.long, precomputed=None):
    """Use every spatial prefix position, or validate a supplied visibility mask."""
    if precomputed is None:
        return _all_visible_soft_prompt_mask(soft_embeds, dtype=dtype)
    mask = precomputed.to(device=soft_embeds.device, dtype=dtype)
    if tuple(mask.shape) != tuple(soft_embeds.shape[:2]):
        raise ValueError(
            f"Prefix mask {tuple(mask.shape)} differs from embeddings {tuple(soft_embeds.shape[:2])}."
        )
    return mask


def validate_prefix_mask(adapter, embeddings, mask):
    """Check that reused prefix embeddings carry their visibility mask."""
    if (embeddings is None) != (mask is None):
        raise ValueError("Provide precomputed prefix embeddings and their attention mask together.")


class TensorReadoutQADataset(Dataset):

    def __init__(
        self,
        jsonl_path: str | Path,
        latent_dir: str | Path,
        max_records: int | None = None,
        subset_mode: str = "prefix",
        subset_seed: int = 42,
        prefer_record_latent_ref: bool = False,
        shuffle_seed: int = 42,
        latent_cache_size: int = 0,
        latent_contract: Mapping[str, Any] | None = None,
        latent_channel_policy: str = "all",
    ) -> None:
        self.jsonl_path = Path(jsonl_path)
        self.latent_dir = Path(latent_dir)
        self.prefer_record_latent_ref = bool(prefer_record_latent_ref)
        self.subset_mode = str(subset_mode)
        self.subset_seed = int(subset_seed)
        self.records = self._load_records(
            self.jsonl_path,
            max_records=max_records,
            subset_mode=self.subset_mode,
            subset_seed=self.subset_seed,
        )
        if not self.records:
            raise RuntimeError(f"No QA records found in {self.jsonl_path}.")
        self.latent_cache_size = max(0, int(latent_cache_size))
        self.latent_contract = dict(latent_contract) if isinstance(latent_contract, Mapping) else None
        self.latent_channel_policy = str(latent_channel_policy)
        if self.latent_channel_policy not in LATENT_CHANNEL_POLICIES:
            raise ValueError(
                f"Unsupported latent channel policy: {self.latent_channel_policy!r}; expected one of {sorted(LATENT_CHANNEL_POLICIES)}."
            )
        self._latent_cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._latent_path_cache: dict[str, Path] = {}
        self._latent_identity_cache: dict[str, dict[str, Any]] = {}
        self._latent_qa_stats_cache: dict[str, dict[str, float]] = {}
        self._random_different_indices = self._build_random_different_indices(int(shuffle_seed))

    @staticmethod
    def _load_records(
        path: Path, max_records: int | None = None, subset_mode: str = "prefix", subset_seed: int = 42
    ) -> list[dict[str, Any]]:
        record_limit = None if max_records is None else max(0, int(max_records))
        records: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if (
                    str(subset_mode) == "prefix"
                    and record_limit is not None
                    and (len(records) >= record_limit)
                ):
                    break
                stripped = line.strip()
                if not stripped:
                    continue
                payload = json.loads(stripped)
                if not isinstance(payload, dict):
                    raise ValueError(f"Expected JSON object at {path}:{line_number}.")
                payload.pop("oracle", None)
                records.append(payload)
        if str(subset_mode) == "prefix" or record_limit is None:
            return records if record_limit is None or str(subset_mode) != "prefix" else records[:record_limit]
        if str(subset_mode) != "hash_state":
            raise ValueError(f"Unsupported record subset mode: {subset_mode!r}.")
        if record_limit <= 0:
            return []
        grouped: dict[str, list[int]] = defaultdict(list)
        for index, payload in enumerate(records):
            state_ref = str(payload.get("state_ref") or "")
            if not state_ref:
                state_ref = f"__record_{index:012d}"
            grouped[state_ref].append(index)
        digest_order = sorted(
            grouped, key=lambda key: hashlib.sha256(f"{int(subset_seed)}:{key}".encode("utf-8")).hexdigest()
        )
        selected: set[int] = set()
        selected_count = 0
        for state_ref in digest_order:
            indices = grouped[state_ref]
            if selected_count + len(indices) > record_limit:
                continue
            selected.update(indices)
            selected_count += len(indices)
            if selected_count == record_limit:
                break
        if not selected and records and (record_limit > 0):
            smallest = min(grouped.values(), key=len)
            if len(smallest) <= record_limit:
                selected.update(smallest)
                selected_count = len(smallest)
        return [payload for index, payload in enumerate(records) if index in selected]

    def effective_latent_cache_size(self) -> int:
        """Treat latent_cache_size as a per-rank budget shared by its loader workers."""
        if self.latent_cache_size <= 0:
            return 0
        worker = get_worker_info()
        if worker is None or int(worker.num_workers) <= 1:
            return self.latent_cache_size
        return max(1, math.ceil(self.latent_cache_size / int(worker.num_workers)))

    def _build_random_different_indices(self, seed: int) -> list[int]:
        unique_states = {str(record.get("state_ref", "")) for record in self.records}
        if len(unique_states) < 2:
            raise RuntimeError(
                "Cannot build shuffled latent baseline: every record belongs to the same state_ref."
            )
        rng = random.Random(seed)
        by_field_task_sample: dict[tuple[str, str], dict[int, list[int]]] = defaultdict(
            lambda: defaultdict(list)
        )
        by_field_task_state: dict[tuple[str, str], dict[str, list[int]]] = defaultdict(
            lambda: defaultdict(list)
        )
        by_field_sample: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
        by_field_state: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
        by_sample: dict[int, list[int]] = defaultdict(list)
        by_state: dict[str, list[int]] = defaultdict(list)
        for candidate_index, candidate_record in enumerate(self.records):
            field = str(
                candidate_record.get("field") or candidate_record.get("metadata", {}).get("field") or ""
            )
            task = str(candidate_record.get("task_type", ""))
            sample_index = int(candidate_record.get("sample_index", -1))
            state_ref = str(candidate_record.get("state_ref", ""))
            by_field_task_sample[field, task][sample_index].append(candidate_index)
            by_field_task_state[field, task][state_ref].append(candidate_index)
            by_field_sample[field][sample_index].append(candidate_index)
            by_field_state[field][state_ref].append(candidate_index)
            by_sample[sample_index].append(candidate_index)
            by_state[state_ref].append(candidate_index)

        def index_buckets(
            buckets: Mapping[Any, Sequence[int]]
        ) -> tuple[tuple[Any, ...], dict[Any, int], Mapping[Any, Sequence[int]]]:
            keys = tuple(buckets)
            return (keys, {key: index for index, key in enumerate(keys)}, buckets)

        field_task_sources = {key: index_buckets(buckets) for key, buckets in by_field_task_sample.items()}
        field_task_state_sources = {
            key: index_buckets(buckets) for key, buckets in by_field_task_state.items()
        }
        field_sources = {key: index_buckets(buckets) for key, buckets in by_field_sample.items()}
        field_state_sources = {key: index_buckets(buckets) for key, buckets in by_field_state.items()}
        sample_source = index_buckets(by_sample)
        state_source = index_buckets(by_state)

        def choose_from_other_bucket(
            source: tuple[tuple[Any, ...], Mapping[Any, int], Mapping[Any, Sequence[int]]], excluded_key: Any
        ) -> int | None:
            keys, positions, buckets = source
            if not keys:
                return None
            excluded_position = positions.get(excluded_key)
            if excluded_position is None:
                selected_key = keys[rng.randrange(len(keys))]
            elif len(keys) <= 1:
                return None
            else:
                selected_position = rng.randrange(len(keys) - 1)
                if selected_position >= excluded_position:
                    selected_position += 1
                selected_key = keys[selected_position]
            return int(rng.choice(buckets[selected_key]))

        indices: list[int] = []
        for record in self.records:
            state_ref = str(record.get("state_ref", ""))
            sample_index = int(record.get("sample_index", -1))
            field = str(record.get("field") or record.get("metadata", {}).get("field") or "")
            task = str(record.get("task_type", ""))
            candidate = choose_from_other_bucket(
                field_task_sources.get((field, task), ((), {}, {})), sample_index
            )
            if candidate is None:
                candidate = choose_from_other_bucket(field_sources.get(field, ((), {}, {})), sample_index)
            if candidate is None:
                candidate = choose_from_other_bucket(sample_source, sample_index)
            if candidate is None:
                candidate = choose_from_other_bucket(
                    field_task_state_sources.get((field, task), ((), {}, {})), state_ref
                )
            if candidate is None:
                candidate = choose_from_other_bucket(field_state_sources.get(field, ((), {}, {})), state_ref)
            if candidate is None:
                candidate = choose_from_other_bucket(state_source, state_ref)
            if candidate is None:
                raise RuntimeError("Failed to sample a different-state shuffled latent.")
            indices.append(int(candidate))
        return indices

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[int(index)]
        return {"index": int(index), "record": record, "latent_map": self.load_latent_for_record(record)}

    def latent_path_for_record(self, record: Mapping[str, Any]) -> Path:
        state_ref = str(record.get("state_ref") or "")
        if not state_ref:
            sample_index = int(record["sample_index"])
            time_index = int(record["time_index"])
            state_ref = f"sample{sample_index:06d}_t{time_index:04d}"
        cached = self._latent_path_cache.get(state_ref)
        if cached is not None:
            return cached
        latent_from_dir = self.latent_dir / f"{state_ref}.pt"
        record_ref = record.get("latent_ref")
        if self.prefer_record_latent_ref and record_ref:
            selected = Path(str(record_ref))
        elif latent_from_dir.exists():
            selected = latent_from_dir
        elif record_ref:
            selected = Path(str(record_ref))
        else:
            selected = latent_from_dir
        self._latent_path_cache[state_ref] = selected
        return selected

    def load_latent_for_record(self, record: Mapping[str, Any]) -> torch.Tensor:
        path = self.latent_path_for_record(record)
        if not path.exists():
            raise FileNotFoundError(f"Latent cache file not found: {path}")
        cache_key = str(path)
        if self.latent_contract is not None:
            self._validate_record_identity_for_path(path, record)
            self._validate_record_qa_stats_for_path(path, record)
        cached = self._latent_cache.get(cache_key)
        if cached is not None:
            self._latent_cache.move_to_end(cache_key)
            return cached
        payload = torch.load(path, map_location="cpu", weights_only=True)
        latent = self._latent_from_payload(payload, path=path, record=record)
        payload = None
        latent = latent.to(dtype=torch.float32)
        latent = apply_latent_channel_policy(latent, self.latent_channel_policy, source=path)
        cache_capacity = self.effective_latent_cache_size()
        if cache_capacity > 0:
            self._latent_cache[cache_key] = latent
            self._latent_cache.move_to_end(cache_key)
            while len(self._latent_cache) > cache_capacity:
                self._latent_cache.popitem(last=False)
        return latent

    def _latent_from_payload(self, payload: Any, *, path: Path, record: Mapping[str, Any]) -> torch.Tensor:
        if self.latent_contract is not None:
            expected_identity = self._validate_record_identity_for_path(path, record)
            latent = validate_patch_latent_payload(
                payload,
                path=path,
                expected_identity=expected_identity,
                expected_alignment_checkpoint=self.latent_contract["alignment_checkpoint"],
                expected_alignment_sha256=self.latent_contract["alignment_checkpoint_sha256"],
                expected_normalization=self.latent_contract["encoder_input_normalization"],
                expected_shape=self.latent_contract["latent_shape"],
                expected_storage_dtype=self.latent_contract.get("storage_dtype"),
                expected_qa_stats=self._validate_record_qa_stats_for_path(path, record),
            )
        else:
            latent = payload.get("latent_map") if isinstance(payload, Mapping) else payload
            if not isinstance(latent, torch.Tensor):
                raise ValueError(f"Latent cache file does not contain a tensor latent_map: {path}")
            if latent.ndim == 4 and latent.shape[0] == 1:
                latent = latent.squeeze(0)
            if latent.ndim != 3:
                raise ValueError(f"Expected latent_map [C,H,W], got {tuple(latent.shape)} from {path}")
            if not bool(torch.isfinite(latent).all()):
                raise FloatingPointError(f"Latent cache contains NaN or infinity: {path}")
        return latent

    def _validate_record_identity_for_path(self, path: Path, record: Mapping[str, Any]) -> dict[str, Any]:
        expected = latent_identity_from_record(record)
        key = str(path.resolve())
        identity_cache = getattr(self, "_latent_identity_cache", None)
        if identity_cache is None:
            identity_cache = {}
            self._latent_identity_cache = identity_cache
        previous = identity_cache.get(key)
        if previous is not None and previous != expected:
            raise ValueError(
                f"QA records map different patch identities to one latent cache file {path}: first={previous}, current={expected}."
            )
        identity_cache[key] = expected
        return expected

    def _validate_record_qa_stats_for_path(self, path: Path, record: Mapping[str, Any]) -> dict[str, float]:
        expected = latent_qa_stats_from_record(record)
        key = str(path.resolve())
        stats_cache = getattr(self, "_latent_qa_stats_cache", None)
        if stats_cache is None:
            stats_cache = {}
            self._latent_qa_stats_cache = stats_cache
        previous = stats_cache.get(key)
        if previous is not None and previous != expected:
            raise ValueError(
                f"QA records map different normalization statistics to one latent cache file {path}: first={previous}, current={expected}."
            )
        stats_cache[key] = expected
        return expected

    def validate_latent_file_for_record(self, record: Mapping[str, Any]) -> dict[str, Any]:
        """Validate one unique cache payload without populating the runtime LRU."""
        path = self.latent_path_for_record(record)
        if not path.exists():
            raise FileNotFoundError(f"Latent cache file not found: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        latent = self._latent_from_payload(payload, path=path, record=record)
        result = {
            "path": str(path.resolve()),
            "shape": [int(value) for value in latent.shape],
            "dtype": str(latent.dtype).replace("torch.", ""),
        }
        payload = None
        latent = None
        return result

    def load_shuffled_latent(self, index: int) -> torch.Tensor:
        other_index = self._random_different_indices[int(index)]
        return self.load_latent_for_record(self.records[other_index])

    def shuffled_record_for_index(self, index: int) -> Mapping[str, Any]:
        other_index = self._random_different_indices[int(index)]
        return self.records[other_index]


class StateTaskGroupedBatchSampler(Sampler[list[int]]):
    """Batch state/task chunks and explicit matched groups atomically."""

    def __init__(
        self,
        dataset: TensorReadoutQADataset,
        batch_size: int,
        questions_per_group: int,
        seed: int,
        rank: int = 0,
        num_replicas: int = 1,
    ) -> None:
        self.dataset = dataset
        self.batch_size = max(1, int(batch_size))
        self.questions_per_group = max(1, int(questions_per_group))
        if self.questions_per_group > self.batch_size:
            raise ValueError("llm_training.questions_per_state_group cannot exceed llm_training.batch_size.")
        self.seed = int(seed)
        self.rank = int(rank)
        self.num_replicas = max(1, int(num_replicas))
        if self.rank < 0 or self.rank >= self.num_replicas:
            raise ValueError(f"rank must be in [0, {self.num_replicas}), got {self.rank}.")
        self.epoch = 0
        initial_batches = self._global_batches(epoch=0)
        self._length = math.ceil(len(initial_batches) / self.num_replicas)
        self.initial_global_batch_count = len(initial_batches)
        self.initial_padding_batch_count = self._length * self.num_replicas - len(initial_batches)
        self.initial_padding_record_count = (
            sum(
                (
                    len(initial_batches[index % len(initial_batches)])
                    for index in range(self.initial_padding_batch_count)
                )
            )
            if initial_batches
            else 0
        )
        initial_sizes = [len(batch) for batch in initial_batches]
        self.initial_batch_size_min = min(initial_sizes, default=0)
        self.initial_batch_size_max = max(initial_sizes, default=0)
        self.initial_batch_size_mean = sum(initial_sizes) / len(initial_sizes) if initial_sizes else 0.0

    def __len__(self) -> int:
        return self._length

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _global_batches(self, epoch: int) -> list[list[int]]:
        rng = random.Random(self.seed + int(epoch))
        explicit_flags = [isinstance(record.get("matched_group"), Mapping) for record in self.dataset.records]
        if any(explicit_flags) and (not all(explicit_flags)):
            raise ValueError("A dataset cannot mix explicit matched groups with legacy ungrouped records.")
        units: list[list[int]] = []
        if explicit_flags and all(explicit_flags):
            grouped: dict[str, list[tuple[int, int]]] = defaultdict(list)
            declared_sizes: dict[str, int] = {}
            for index, record in enumerate(self.dataset.records):
                spec = record["matched_group"]
                if str(spec.get("format", "")) != MATCHED_GROUP_FORMAT:
                    raise ValueError(f"Record {record.get('qa_id')} has unsupported matched_group format.")
                group_id = str(spec.get("batch_group_id", ""))
                size = int(spec.get("batch_group_size", 0))
                member = int(spec.get("batch_member_index", -1))
                if not group_id or size <= 0 or member < 0 or (member >= size):
                    raise ValueError(f"Record {record.get('qa_id')} has an invalid batch group contract.")
                if size > self.batch_size:
                    raise ValueError(
                        f"Explicit group {group_id} has size {size}, exceeding batch_size={self.batch_size}."
                    )
                previous_size = declared_sizes.setdefault(group_id, size)
                if previous_size != size:
                    raise ValueError(f"Explicit group {group_id} declares inconsistent sizes.")
                grouped[group_id].append((member, index))
            for group_id, members in grouped.items():
                size = declared_sizes[group_id]
                observed_members = sorted((member for member, _index in members))
                if observed_members != list(range(size)):
                    raise ValueError(
                        f"Explicit group {group_id} is incomplete or duplicates members: {observed_members}."
                    )
                units.append([index for _member, index in sorted(members)])
        else:
            grouped_legacy: dict[tuple[str, str], list[int]] = defaultdict(list)
            for index, record in enumerate(self.dataset.records):
                key = (str(record.get("state_ref", "")), str(record.get("task_type", "")))
                grouped_legacy[key].append(index)
            for indices in grouped_legacy.values():
                rng.shuffle(indices)
                units.extend(
                    (
                        indices[start : start + self.questions_per_group]
                        for start in range(0, len(indices), self.questions_per_group)
                    )
                )
        rng.shuffle(units)
        units.sort(key=len, reverse=True)
        batches: list[list[int]] = []
        available_by_capacity: dict[int, list[int]] = defaultdict(list)
        for unit in units:
            selected_batch: int | None = None
            for capacity in range(len(unit), self.batch_size + 1):
                if available_by_capacity[capacity]:
                    selected_batch = available_by_capacity[capacity].pop()
                    break
            if selected_batch is None:
                batches.append(list(unit))
                selected_batch = len(batches) - 1
            else:
                batches[selected_batch].extend(unit)
            remaining = self.batch_size - len(batches[selected_batch])
            if remaining > 0:
                available_by_capacity[remaining].append(selected_batch)
        rng.shuffle(batches)
        return batches

    def __iter__(self):
        batches = self._global_batches(self.epoch)
        if self.num_replicas > 1:
            target_count = len(self) * self.num_replicas
            if len(batches) < target_count:
                if not batches:
                    return
                missing = target_count - len(batches)
                padding_source = list(batches)
                batches.extend(
                    (copy.deepcopy(padding_source[index % len(padding_source)]) for index in range(missing))
                )
            batches = batches[self.rank : target_count : self.num_replicas]
        yield from batches


def validate_atomic_group_batch_size(batch_size: int, group_size: int, *, context: str) -> int:
    """Validate a tunable outer batch while preserving complete task groups."""
    batch = int(batch_size)
    group = int(group_size)
    if group <= 0:
        raise ValueError(f"{context} atomic group size must be positive, got {group}.")
    if batch < group:
        raise ValueError(
            f"{context} batch_size must be at least one complete atomic group: batch_size={batch}, group_size={group}."
        )
    if batch % group != 0:
        raise ValueError(
            f"{context} batch_size must be a multiple of the atomic group size so no group is split or silently under-fills a forward: batch_size={batch}, group_size={group}. Use one of {group}, {group * 2}, {group * 3}, ..."
        )
    return batch // group


class ExactDistributedEvalSampler(Sampler[int]):
    """Shard evaluation records without padding or repeating any example."""

    def __init__(self, dataset: Dataset, rank: int, num_replicas: int) -> None:
        self.dataset = dataset
        self.rank = int(rank)
        self.num_replicas = max(1, int(num_replicas))
        if self.rank < 0 or self.rank >= self.num_replicas:
            raise ValueError(f"rank must be in [0, {self.num_replicas}), got {self.rank}.")

    def __iter__(self):
        return iter(range(self.rank, len(self.dataset), self.num_replicas))

    def __len__(self) -> int:
        if self.rank >= len(self.dataset):
            return 0
        return (len(self.dataset) - 1 - self.rank) // self.num_replicas + 1


def collate_tensor_readout(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        "indices": [int(item["index"]) for item in items],
        "records": [item["record"] for item in items],
        "latent_map": torch.stack([item["latent_map"] for item in items], dim=0),
    }


_DISPLAYED_OPTION_PATTERN = re.compile(
    "(?:Options:\\s*|;\\s*)([A-D]):\\s*([-+]?(?:\\d+(?:\\.\\d*)?|\\.\\d+)(?:[eE][-+]?\\d+)?)"
)
_GROUNDING_QUERY_TYPE_BY_TASK = {
    "normalized_point_value": "point",
    "raw_point_value_with_stats": "point",
    "point_compare": "point_pair",
    "region_mean_compare": "region_pair",
    "extreme_quadrant": "none",
}
_GROUNDING_ACTIVE_ROLES_BY_TYPE = {"point": 1, "point_pair": 2, "region_pair": 2, "none": 0}


def grounding_query_spec_for_record(record: Mapping[str, Any]) -> Mapping[str, Any]:
    task = str(record.get("task_type", ""))
    expected_type = _GROUNDING_QUERY_TYPE_BY_TASK.get(task)
    if expected_type is None:
        raise ValueError(f"Grounded Stage-2B does not support task_type={task!r}.")
    matched = record.get("matched_group")
    query_spec = matched.get("query_spec") if isinstance(matched, Mapping) else None
    if not isinstance(query_spec, Mapping):
        query_spec = record.get("grounding_target")
    if not isinstance(query_spec, Mapping):
        raise ValueError(f"Grounded record {record.get('qa_id')} has no query_spec.")
    observed_type = str(query_spec.get("type", ""))
    if observed_type != expected_type:
        raise ValueError(
            f"Grounded task {task!r} requires query_spec.type={expected_type!r}, got {observed_type!r}."
        )
    if int(query_spec.get("coordinate_origin", -1)) != 0:
        raise ValueError("Grounded routing targets must use zero-based coordinates.")
    return query_spec


def audit_matched_groups(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    explicit = [record for record in records if isinstance(record.get("matched_group"), Mapping)]
    if not explicit:
        return {"present": False, "records": 0, "batch_groups": 0, "margin_groups": 0}
    if len(explicit) != len(records):
        raise ValueError("A split cannot mix matched-group and ordinary records.")
    batch_groups: dict[str, list[tuple[int, Mapping[str, Any], Mapping[str, Any]]]] = defaultdict(list)
    margin_groups: dict[str, list[tuple[int, Mapping[str, Any], Mapping[str, Any]]]] = defaultdict(list)
    active_roles = 0
    for record in records:
        spec = record["matched_group"]
        if str(spec.get("format", "")) != MATCHED_GROUP_FORMAT:
            raise ValueError(f"Unsupported matched_group format in {record.get('qa_id')}.")
        query_spec = grounding_query_spec_for_record(record)
        active_roles += _GROUNDING_ACTIVE_ROLES_BY_TYPE[str(query_spec["type"])]
        batch_id = str(spec.get("batch_group_id", ""))
        batch_groups[batch_id].append((int(spec.get("batch_member_index", -1)), record, spec))
        margin_id = str(spec.get("margin_group_id") or "")
        if margin_id:
            margin_groups[margin_id].append((int(spec.get("margin_member_index", -1)), record, spec))

    def validate_members(
        groups: Mapping[str, Sequence[tuple[int, Mapping[str, Any], Mapping[str, Any]]]], size_field: str
    ) -> None:
        for group_id, members in groups.items():
            if not group_id:
                raise ValueError("Matched groups require non-empty identifiers.")
            declared = {int(spec.get(size_field, 0)) for _member, _record, spec in members}
            if len(declared) != 1:
                raise ValueError(f"Matched group {group_id} declares inconsistent sizes: {declared}.")
            size = next(iter(declared))
            observed = sorted((member for member, _record, _spec in members))
            if size <= 0 or observed != list(range(size)):
                raise ValueError(
                    f"Matched group {group_id} is incomplete or duplicated: size={size}, members={observed}."
                )

    validate_members(batch_groups, "batch_group_size")
    validate_members(margin_groups, "margin_group_size")
    for group_id, members in batch_groups.items():
        states = {str(record.get("state_ref", "")) for _member, record, _spec in members}
        declared_sizes = {int(spec.get("batch_group_size", 0)) for _member, _record, spec in members}
        if len(states) != 1 or declared_sizes != {3}:
            raise ValueError(
                f"Atomic batch group {group_id} must contain exactly three records from one state."
            )
    coordinate_groups = 0
    role_swap_groups = 0
    for group_id, members in margin_groups.items():
        ordered_items = sorted(members, key=lambda item: item[0])
        ordered = [record for _member, record, _spec in ordered_items]
        specs = [spec for _member, _record, spec in ordered_items]
        kinds = {str(spec.get("margin_kind", "")) for spec in specs}
        if len(kinds) != 1:
            raise ValueError(f"Margin group {group_id} mixes margin kinds: {kinds}.")
        choices = [tuple((str(value) for value in item.get("choices", ()))) for item in ordered]
        if len(set(choices)) != 1:
            raise ValueError(f"Margin group {group_id} must share ordered choices.")
        option_hashes = {str(spec.get("option_set_sha256", "")) for spec in specs}
        coordinate_sets = {str(spec.get("coordinate_set_id", "")) for spec in specs}
        tasks = {str(item.get("task_type", "")) for item in ordered}
        if (
            len(option_hashes) != 1
            or "" in option_hashes
            or len(coordinate_sets) != 1
            or ("" in coordinate_sets)
            or (len(tasks) != 1)
        ):
            raise ValueError(
                f"Margin group {group_id} must share task, option-set hash, and coordinate-set hash."
            )
        kind = next(iter(kinds))
        if kind == "coordinate_choice":
            coordinate_groups += 1
            answers = [str(item.get("answer", "")) for item in ordered]
            if len(set(answers)) != len(answers):
                raise ValueError(f"Coordinate group {group_id} must use distinct answers.")
        elif kind == "role_swap":
            role_swap_groups += 1
            if len(ordered) != 2 or {str(item.get("answer", "")) for item in ordered} != {"A", "B"}:
                raise ValueError(f"Role-swap group {group_id} must be one A/B answer pair.")
        else:
            raise ValueError(f"Margin group {group_id} has unsupported kind={kind!r}.")
    return {
        "present": True,
        "records": len(records),
        "batch_groups": len(batch_groups),
        "margin_groups": len(margin_groups),
        "coordinate_groups": coordinate_groups,
        "role_swap_groups": role_swap_groups,
        "active_roles": active_roles,
    }


def audit_qa_datasets(
    datasets: Mapping[str, TensorReadoutQADataset],
    require_disjoint_splits: bool,
    require_complete_split_coverage: bool = True,
) -> dict[str, Any]:
    split_states: dict[str, set[str]] = {}
    split_samples: dict[str, set[int]] = {}
    split_latent_paths: dict[str, set[str]] = {}
    split_tasks: dict[str, set[str]] = {}
    split_fields: dict[str, set[str]] = {}
    summary: dict[str, Any] = {}
    globally_validated_latents: dict[str, dict[str, Any]] = {}
    globally_validated_identities: dict[str, dict[str, Any]] = {}
    globally_validated_qa_stats: dict[str, dict[str, float]] = {}
    globally_seen_latent_paths: set[str] = set()
    latent_audit_started = time.monotonic()
    for split, dataset in datasets.items():
        record_contract_digest = hashlib.sha256()
        qa_ids: set[str] = set()
        states: set[str] = set()
        samples: set[int] = set()
        latent_paths: set[str] = set()
        task_counts: dict[str, int] = defaultdict(int)
        field_counts: dict[str, int] = defaultdict(int)
        answer_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        choice_labels: dict[str, set[str]] = defaultdict(set)
        numeric_option_records = 0
        ascending_numeric_option_records = 0
        for record in dataset.records:
            record_contract_digest.update(
                json.dumps(
                    record, ensure_ascii=True, sort_keys=True, allow_nan=False, separators=(",", ":")
                ).encode("utf-8")
                + b"\n"
            )
            qa_id = str(record.get("qa_id", ""))
            if not qa_id or qa_id in qa_ids:
                raise ValueError(f"QA audit found a missing or duplicate qa_id in {split}: {qa_id!r}")
            qa_ids.add(qa_id)
            state_ref = str(record.get("state_ref", ""))
            if not state_ref:
                raise ValueError(f"QA audit found a missing state_ref: {qa_id}")
            states.add(state_ref)
            samples.add(int(record["sample_index"]))
            task = str(record.get("task_type", "unknown"))
            field = str(record.get("field") or record.get("metadata", {}).get("field") or "unknown")
            task_counts[task] += 1
            field_counts[field] += 1
            answer_counts[task][str(record.get("answer", ""))] += 1
            choices = record.get("choices")
            if (
                not isinstance(choices, Sequence)
                or isinstance(choices, str)
                or str(record.get("answer")) not in choices
            ):
                raise ValueError(f"QA audit found invalid choices/answer: {qa_id}")
            choice_labels[task].update((str(choice) for choice in choices))
            latent_path = dataset.latent_path_for_record(record)
            resolved_latent_path = str(latent_path.resolve())
            strict_latent_contract = getattr(dataset, "latent_contract", None) is not None
            if strict_latent_contract:
                record_identity = latent_identity_from_record(record)
                previous_identity = globally_validated_identities.get(resolved_latent_path)
                if previous_identity is not None and previous_identity != record_identity:
                    raise ValueError(
                        f"QA audit found different patch identities mapped to one latent file: path={resolved_latent_path}, first={previous_identity}, current={record_identity}."
                    )
                globally_validated_identities[resolved_latent_path] = record_identity
                record_stats = latent_qa_stats_from_record(record)
                previous_stats = globally_validated_qa_stats.get(resolved_latent_path)
                if previous_stats is not None and previous_stats != record_stats:
                    raise ValueError(
                        f"QA audit found different normalization statistics mapped to one latent file: path={resolved_latent_path}, first={previous_stats}, current={record_stats}."
                    )
                globally_validated_qa_stats[resolved_latent_path] = record_stats
            if resolved_latent_path not in latent_paths:
                if not latent_path.exists():
                    raise FileNotFoundError(f"QA audit found a missing latent cache file: {latent_path}")
                if strict_latent_contract and resolved_latent_path not in globally_seen_latent_paths:
                    globally_validated_latents[resolved_latent_path] = (
                        dataset.validate_latent_file_for_record(record)
                    )
                    globally_seen_latent_paths.add(resolved_latent_path)
                    validated_count = len(globally_validated_latents)
                    if validated_count % 1024 == 0:
                        print(
                            f"startup=latent_audit validated={validated_count} elapsed={timedelta(seconds=int(time.monotonic() - latent_audit_started))}",
                            flush=True,
                        )
                latent_paths.add(resolved_latent_path)
            if task in {"normalized_point_value", "raw_point_value_with_stats"}:
                displayed = _DISPLAYED_OPTION_PATTERN.findall(
                    str(record.get("query") or record.get("question") or "")
                )
                displayed_values = [float(value) for _label, value in displayed]
                if len(displayed_values) != len(choices) or len(set(displayed_values)) != len(
                    displayed_values
                ):
                    raise ValueError(
                        f"QA audit found missing or duplicate displayed numeric options: {qa_id}. Regenerate patch QA with sufficient decimal_places."
                    )
                numeric_option_records += 1
                ascending_numeric_option_records += int(
                    all((left < right for left, right in zip(displayed_values, displayed_values[1:])))
                )
        split_states[split] = states
        split_samples[split] = samples
        split_latent_paths[split] = latent_paths
        split_tasks[split] = set(task_counts)
        split_fields[split] = set(field_counts)
        missing_answer_labels = {
            task: sorted(labels - set(answer_counts[task]))
            for task, labels in choice_labels.items()
            if labels - set(answer_counts[task])
        }
        if missing_answer_labels and require_disjoint_splits and require_complete_split_coverage:
            raise ValueError(
                f"QA audit found answer labels absent from formal split {split}: {missing_answer_labels}"
            )
        ascending_fraction = ascending_numeric_option_records / max(1, numeric_option_records)
        if require_disjoint_splits and numeric_option_records >= 16 and (ascending_fraction > 0.5):
            raise ValueError(
                f"QA audit found {ascending_fraction:.1%} ascending numeric option lists in {split}. This looks like stale QA generated before option-order randomization; rerun src/tensor_compression/workflows/build_mcq.py."
            )
        summary[split] = {
            "records": len(dataset.records),
            "states": len(states),
            "samples": len(samples),
            "latent_files": len(latent_paths),
            "by_task": dict(sorted(task_counts.items())),
            "by_field": dict(sorted(field_counts.items())),
            "answers_by_task": {
                task: dict(sorted(counts.items())) for task, counts in sorted(answer_counts.items())
            },
            "missing_answer_labels": missing_answer_labels,
            "numeric_option_records": numeric_option_records,
            "ascending_numeric_option_fraction": ascending_fraction,
            "matched_groups": audit_matched_groups(dataset.records),
            "complete_coverage_checked": bool(require_complete_split_coverage),
            "record_contract_sha256": record_contract_digest.hexdigest(),
        }
    reference_split = "train" if "train" in split_tasks else next(iter(split_tasks))
    if require_complete_split_coverage:
        for split in split_tasks:
            if not require_disjoint_splits or split == reference_split:
                continue
            if split_tasks[split] != split_tasks[reference_split]:
                raise ValueError(
                    f"QA audit found task coverage mismatch between {reference_split} and {split}: {sorted(split_tasks[reference_split])} vs {sorted(split_tasks[split])}"
                )
            if split_fields[split] != split_fields[reference_split]:
                raise ValueError(
                    f"QA audit found field coverage mismatch between {reference_split} and {split}: {sorted(split_fields[reference_split])} vs {sorted(split_fields[split])}"
                )
    split_names = list(split_states)
    overlaps: dict[str, int] = {}
    sample_overlaps: dict[str, int] = {}
    latent_file_overlaps: dict[str, int] = {}
    for left_index, left in enumerate(split_names):
        for right in split_names[left_index + 1 :]:
            count = len(split_states[left] & split_states[right])
            overlaps[f"{left}_{right}"] = count
            if count and require_disjoint_splits:
                raise ValueError(
                    f"QA audit found {count} state_ref values shared by {left} and {right}; formal evaluation requires disjoint states."
                )
            sample_count = len(split_samples[left] & split_samples[right])
            sample_overlaps[f"{left}_{right}"] = sample_count
            if sample_count and require_disjoint_splits:
                raise ValueError(
                    f"QA audit found {sample_count} sample_index values shared by {left} and {right}; use patch_qa.split_mode: sample for generalization evaluation."
                )
            latent_count = len(split_latent_paths[left] & split_latent_paths[right])
            latent_file_overlaps[f"{left}_{right}"] = latent_count
            if latent_count and require_disjoint_splits:
                raise ValueError(f"QA audit found {latent_count} latent files shared by {left} and {right}.")
    summary["state_overlap"] = overlaps
    summary["sample_overlap"] = sample_overlaps
    summary["latent_file_overlap"] = latent_file_overlaps
    summary["require_disjoint_splits"] = bool(require_disjoint_splits)
    summary["strict_latent_payloads_validated"] = len(globally_validated_latents)
    summary["strict_latent_contract_enabled"] = all(
        (getattr(dataset, "latent_contract", None) is not None for dataset in datasets.values())
    )
    summary["evaluation_scope"] = "formal_generalization" if require_disjoint_splits else "sanity_only"
    summary["_audit_scope"] = {
        "disjoint_records_checked": bool(require_disjoint_splits),
        "complete_split_coverage_checked": bool(require_complete_split_coverage),
        "coverage_note": (
            "Full task/field/answer coverage checks were applied."
            if require_complete_split_coverage
            else "Coverage checks were skipped because at least one split was explicitly truncated for a smoke test."
        ),
    }
    return summary


JOINT_RUN_SCOPES = ("screening", "formal")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a soft-prompt adapter from cached tensor latents into a frozen causal LM."
    )
    parser.add_argument("--config", type=str, default=None, help="Optional tensor-LLM pipeline YAML config.")
    parser.add_argument("--qa-dir", type=str, default=None)
    parser.add_argument("--latent-dir", type=str, default=None)
    parser.add_argument(
        "--qa-alignment-checkpoint",
        type=str,
        default=None,
        help="Checkpoint provenance expected in patch QA metadata; useful for isolated transfer tests.",
    )
    parser.add_argument("--model-name-or-path", type=str, default=None)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--hf-home", type=str, default=None)
    parser.add_argument("--output-root", type=str, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--train-split", type=str, default=None)
    parser.add_argument("--val-split", type=str, default=None)
    parser.add_argument("--test-split", type=str, default=None)
    parser.add_argument("--max-train-records", type=int, default=None)
    parser.add_argument("--max-val-records", type=int, default=None)
    parser.add_argument("--max-test-records", type=int, default=None)
    parser.add_argument("--initial-eval-records", type=int, default=None)
    parser.add_argument("--require-disjoint-splits", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--require-untruncated-prompts", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--prefer-record-latent-ref", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--latent-cache-size", type=int, default=None)
    parser.add_argument(
        "--latent-channel-policy",
        choices=tuple(sorted(LATENT_CHANNEL_POLICIES)),
        default=None,
        help="Runtime view of cached latent channels. 'value_only' preserves channel 0 and zeros all learned channels without modifying cache files; intended for controlled ablations.",
    )
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument(
        "--distributed-timeout-seconds",
        type=float,
        default=None,
        help="Timeout for Stage-2 distributed collectives, including rank-0-only audits.",
    )
    parser.add_argument(
        "--serialize-llm-loading",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Load one distributed LLM replica at a time to bound host-RAM startup peaks.",
    )
    parser.add_argument(
        "--low-cpu-mem-usage",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use Transformers' low-host-memory checkpoint loader.",
    )
    parser.add_argument(
        "--min-host-memory-available-gib",
        type=float,
        default=None,
        help="Abort coherently when Linux MemAvailable falls below this safety floor; 0 disables the guard.",
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--torch-dtype",
        type=str,
        default=None,
        choices=("auto", "float32", "float16", "bfloat16"),
        help="LLM parameter dtype. CPU always uses float32.",
    )
    parser.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--shuffle-seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--eval-choice-batch-size", type=int, default=None)
    parser.add_argument(
        "--train-choice-batch-size",
        type=int,
        default=None,
        help="Maximum candidate-answer sequences sent through the frozen LLM in one training forward.",
    )
    parser.add_argument("--gradient-accumulation-steps", type=int, default=None)
    parser.add_argument(
        "--llm-gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Checkpoint frozen-LLM decoder layers while retaining gradients to tensor soft prompts.",
    )
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lr-scheduler", choices=("constant", "cosine"), default=None)
    parser.add_argument("--warmup-ratio", type=float, default=None)
    parser.add_argument("--min-lr-ratio", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--grad-clip-norm", type=float, default=None)
    parser.add_argument("--ce-loss-weight", type=float, default=None)
    parser.add_argument("--choice-ce-loss-weight", type=float, default=None)
    parser.add_argument("--ranking-loss-weight", type=float, default=None)
    parser.add_argument("--ranking-loss-margin", type=float, default=None)
    parser.add_argument("--matched-group-loss-weight", type=float, default=None)
    parser.add_argument("--matched-group-loss-margin", type=float, default=None)
    parser.add_argument("--ranking-loss-negative", type=str, default=None, choices=("no_latent",))
    parser.add_argument("--soft-prompt-tokens", type=int, default=None)
    parser.add_argument("--adapter-init-checkpoint", type=str, default=None)
    parser.add_argument("--adapter-dim", type=int, default=None)
    parser.add_argument("--adapter-layers", type=int, default=None)
    parser.add_argument("--adapter-heads", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument(
        "--latent-pos-encoding",
        type=str,
        default=None,
        choices=("none", "grid"),
        help="Positional encoding added to latent tokens before adapter cross-attention.",
    )
    parser.add_argument("--question-condition-gate-init", type=float, default=None)
    parser.add_argument(
        "--freeze-conditioned-backbone",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Freeze the Stage-1 backbone copied into the residual question branch.",
    )
    parser.add_argument("--freeze-global-adapter", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--global-unfreeze-epoch", type=int, default=None)
    parser.add_argument(
        "--record-subset-mode",
        type=str,
        default=None,
        choices=("prefix", "hash_state"),
        help="How max_*_records is applied; hash_state selects complete deterministic state groups.",
    )
    parser.add_argument("--group-questions-by-state", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--questions-per-state-group", type=int, default=None)
    parser.add_argument("--soft-prompt-scale", type=float, default=None)
    parser.add_argument(
        "--prompt-template",
        type=str,
        default=None,
        choices=("generic", "task_specific"),
        help="Text prompt template used before the answer target.",
    )
    parser.add_argument("--max-prompt-tokens", type=int, default=None)
    parser.add_argument("--max-target-tokens", type=int, default=None)
    parser.add_argument("--append-eos", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--eval-baselines",
        type=str,
        default=None,
        help="Comma-separated: correct,no_latent,zero_latent,shuffled,shuffled_stats.",
    )
    parser.add_argument(
        "--final-eval-baselines",
        type=str,
        default=None,
        help="Comma-separated baselines used once on the final best checkpoint.",
    )
    parser.add_argument(
        "--choice-score",
        type=str,
        default=None,
        choices=("mean", "sum"),
        help="Normalize candidate NLL by target-token count or not.",
    )
    parser.add_argument(
        "--choice-scoring-mode",
        type=str,
        default=None,
        choices=("auto", "label", "sequence"),
        help="Use one-forward restricted-label scoring when possible, or retain the exact sequence scorer.",
    )
    parser.add_argument("--log-interval", type=int, default=None)
    parser.add_argument("--console-progress", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--save-step-metrics", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--checkpoint-updates",
        type=str,
        default=None,
        help="Comma-separated optimizer updates at which to screen and save adapter candidates.",
    )
    parser.add_argument(
        "--checkpoint-fractions",
        type=str,
        default=None,
        help="Batch-size-independent fractions of the optimizer budget to screen and save.",
    )
    parser.add_argument("--checkpoint-screening-records", type=int, default=None)
    parser.add_argument("--checkpoint-full-eval-top-k", type=int, default=None)
    parser.add_argument("--evaluate-test", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--checkpoint-metric", type=str, default=None, choices=("correct_accuracy", "macro_latent_gain")
    )
    parser.add_argument("--wandb-enabled", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--wandb-api-key", type=str, default=None)
    parser.add_argument("--wandb-project", type=str, default=None)
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument("--wandb-group", type=str, default=None)
    parser.add_argument("--wandb-tags", type=str, default=None, help="Comma-separated W&B tags.")
    parser.add_argument("--wandb-mode", type=str, default=None, choices=("online", "offline", "disabled"))
    parser.add_argument("--wandb-log-model", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--wandb-detailed-metrics", action=argparse.BooleanOptionalAction, default=None)
    return apply_config_defaults(parser.parse_args())


def apply_config_defaults(args: argparse.Namespace) -> argparse.Namespace:
    config = load_yaml_mapping(args.config)
    configured_loss_fields = {
        "ce_loss_weight": first_nested(config, ["llm_training.ce_loss_weight"]),
        "choice_ce_loss_weight": first_nested(config, ["llm_training.choice_ce_loss_weight"]),
        "ranking_loss_weight": first_nested(config, ["llm_training.ranking_loss_weight"]),
        "ranking_loss_margin": first_nested(config, ["llm_training.ranking_loss_margin"]),
        "matched_group_loss_weight": first_nested(config, ["llm_training.matched_group_loss_weight"]),
        "matched_group_loss_margin": first_nested(config, ["llm_training.matched_group_loss_margin"]),
    }
    reported_loss_fields = set(configured_loss_fields)
    if "alignment_adapter" in DIRECT_ALIGNMENT_ARCHITECTURES:
        reported_loss_fields = {
            "ce_loss_weight",
            "choice_ce_loss_weight",
            "ranking_loss_weight",
            "ranking_loss_margin",
            "swapped_question_loss_weight",
            "swapped_question_loss_margin",
            "matched_group_loss_weight",
            "matched_group_loss_margin",
        }
    defaulted_loss_fields = [
        field
        for field, configured_value in configured_loss_fields.items()
        if field in reported_loss_fields
        if args.config and getattr(args, field, None) is None and (configured_value is None)
    ]
    model_local_dir = environment_override(
        "FIELD_TO_LLM_MODEL_DIR", first_nested(config, ["model.local_dir"])
    )
    model_name = first_nested(config, ["model.name_or_path", "model.model_name_or_path"])
    if args.model_name_or_path is None:
        args.model_name_or_path = (
            resolve_path_string(model_local_dir, PROJECT_ROOT) if model_local_dir else model_name
        )
    configured_qa_dir = first_nested(config, ["patch_qa.qa_dir", "data.qa_dir"])
    path_defaults = {
        "qa_dir": environment_override("FIELD_TO_LLM_DIRECT_QA_DIR", configured_qa_dir),
        "latent_dir": environment_override(
            "FIELD_TO_LLM_LATENT_DIR",
            first_nested(config, ["patch_qa.latent_dir", "data.latent_dir", "latent_export.output_dir"]),
        ),
        "qa_alignment_checkpoint": first_nested(config, ["patch_qa.alignment_checkpoint"]),
        "adapter_init_checkpoint": first_nested(
            config, ["adapter.init_checkpoint", "patch_qa.alignment_checkpoint"]
        ),
        "output_root": environment_override(
            "FIELD_TO_LLM_RUNS_DIR", first_nested(config, ["llm_training.output_root", "storage.output_root"])
        ),
        "cache_dir": environment_override(
            "FIELD_TO_LLM_HF_HOME", first_nested(config, ["model.cache_dir", "storage.hf_home"])
        ),
        "hf_home": environment_override("FIELD_TO_LLM_HF_HOME", first_nested(config, ["storage.hf_home"])),
    }
    for attr, value in path_defaults.items():
        if getattr(args, attr, None) is None and value is not None:
            setattr(args, attr, resolve_path_string(value, PROJECT_ROOT))
    set_default(args, "run_name", first_nested(config, ["llm_training.run_name"]), "tensor_llm_adapter")
    set_default(args, "train_split", first_nested(config, ["llm_training.train_split"]), "train")
    set_default(args, "val_split", first_nested(config, ["llm_training.val_split"]), "val")
    set_default(args, "test_split", first_nested(config, ["llm_training.test_split"]), "test")
    set_default(args, "max_train_records", first_nested(config, ["llm_training.max_train_records"]), None)
    set_default(args, "max_val_records", first_nested(config, ["llm_training.max_val_records"]), None)
    set_default(args, "max_test_records", first_nested(config, ["llm_training.max_test_records"]), None)
    set_default(
        args, "initial_eval_records", first_nested(config, ["llm_training.initial_eval_records"]), 512
    )
    set_default(
        args, "require_disjoint_splits", first_nested(config, ["llm_training.require_disjoint_splits"]), True
    )
    set_default(
        args,
        "require_untruncated_prompts",
        first_nested(config, ["llm_training.require_untruncated_prompts"]),
        True,
    )
    set_default(
        args,
        "prefer_record_latent_ref",
        first_nested(config, ["llm_training.prefer_record_latent_ref"]),
        False,
    )
    set_default(args, "latent_cache_size", first_nested(config, ["llm_training.latent_cache_size"]), 32768)
    set_default(
        args, "latent_channel_policy", first_nested(config, ["llm_training.latent_channel_policy"]), "all"
    )
    set_default(args, "num_workers", first_nested(config, ["llm_training.num_workers"]), 0)
    set_default(
        args,
        "distributed_timeout_seconds",
        first_nested(config, ["llm_training.distributed_timeout_seconds"]),
        1800.0,
    )
    set_default(
        args, "serialize_llm_loading", first_nested(config, ["llm_training.serialize_llm_loading"]), True
    )
    set_default(
        args,
        "low_cpu_mem_usage",
        first_nested(config, ["llm_training.low_cpu_mem_usage", "model.low_cpu_mem_usage"]),
        True,
    )
    set_default(
        args,
        "min_host_memory_available_gib",
        first_nested(config, ["llm_training.min_host_memory_available_gib"]),
        16.0,
    )
    set_default(args, "device", first_nested(config, ["llm_training.device", "runtime.device"]), "auto")
    set_default(
        args, "torch_dtype", first_nested(config, ["llm_training.torch_dtype", "model.torch_dtype"]), "auto"
    )
    set_default(args, "trust_remote_code", first_nested(config, ["model.trust_remote_code"]), False)
    set_default(args, "seed", first_nested(config, ["llm_training.seed", "runtime.seed"]), 42)
    set_default(args, "shuffle_seed", first_nested(config, ["llm_training.shuffle_seed", "runtime.seed"]), 42)
    set_default(args, "epochs", first_nested(config, ["llm_training.epochs"]), 3)
    set_default(args, "batch_size", first_nested(config, ["llm_training.batch_size"]), 2)
    set_default(args, "eval_batch_size", first_nested(config, ["llm_training.eval_batch_size"]), 2)
    set_default(
        args, "eval_choice_batch_size", first_nested(config, ["llm_training.eval_choice_batch_size"]), 16
    )
    set_default(
        args, "train_choice_batch_size", first_nested(config, ["llm_training.train_choice_batch_size"]), 4
    )
    set_default(
        args,
        "gradient_accumulation_steps",
        first_nested(config, ["llm_training.gradient_accumulation_steps"]),
        1,
    )
    set_default(
        args,
        "llm_gradient_checkpointing",
        first_nested(config, ["llm_training.llm_gradient_checkpointing"]),
        True,
    )
    set_default(args, "lr", first_nested(config, ["llm_training.lr"]), 0.0001)
    set_default(args, "lr_scheduler", first_nested(config, ["llm_training.lr_scheduler"]), "constant")
    set_default(args, "warmup_ratio", first_nested(config, ["llm_training.warmup_ratio"]), 0.0)
    set_default(args, "min_lr_ratio", first_nested(config, ["llm_training.min_lr_ratio"]), 0.1)
    set_default(args, "weight_decay", first_nested(config, ["llm_training.weight_decay"]), 0.01)
    set_default(args, "grad_clip_norm", first_nested(config, ["llm_training.grad_clip_norm"]), 1.0)
    set_default(args, "ce_loss_weight", configured_loss_fields["ce_loss_weight"], 0.05)
    set_default(args, "choice_ce_loss_weight", configured_loss_fields["choice_ce_loss_weight"], 1.0)
    set_default(args, "ranking_loss_weight", configured_loss_fields["ranking_loss_weight"], 0.1)
    set_default(args, "ranking_loss_margin", configured_loss_fields["ranking_loss_margin"], 0.1)
    set_default(args, "matched_group_loss_weight", configured_loss_fields["matched_group_loss_weight"], 0.0)
    set_default(args, "matched_group_loss_margin", configured_loss_fields["matched_group_loss_margin"], 0.5)
    set_default(
        args,
        "ranking_loss_negative",
        first_nested(config, ["llm_training.ranking_loss_negative"]),
        "no_latent",
    )
    set_default(
        args, "adapter_architecture", first_nested(config, ["adapter.architecture"]), "alignment_adapter"
    )
    set_default(args, "soft_prompt_tokens", first_nested(config, ["adapter.soft_prompt_tokens"]), 32)
    set_default(args, "adapter_dim", first_nested(config, ["adapter.adapter_dim"]), 512)
    set_default(args, "adapter_layers", first_nested(config, ["adapter.adapter_layers"]), 2)
    set_default(args, "adapter_heads", first_nested(config, ["adapter.adapter_heads"]), 8)
    set_default(args, "dropout", first_nested(config, ["adapter.dropout"]), 0.1)
    set_default(args, "latent_pos_encoding", first_nested(config, ["adapter.latent_pos_encoding"]), "grid")
    set_default(args, "question_conditioning", first_nested(config, ["adapter.question_conditioning"]), False)
    set_default(
        args,
        "question_condition_gate_init",
        first_nested(config, ["adapter.question_condition_gate_init"]),
        1.0,
    )
    set_default(
        args,
        "structured_query_conditioning",
        first_nested(config, ["adapter.structured_query_conditioning"]),
        False,
    )
    set_default(args, "local_context_layer", first_nested(config, ["adapter.local_context_layer"]), 2)
    set_default(
        args,
        "freeze_conditioned_backbone",
        first_nested(config, ["adapter.freeze_conditioned_backbone"]),
        True,
    )
    set_default(args, "freeze_global_adapter", first_nested(config, ["adapter.freeze_global_adapter"]), True)
    set_default(args, "global_unfreeze_epoch", first_nested(config, ["adapter.global_unfreeze_epoch"]), 0)
    set_default(
        args, "record_subset_mode", first_nested(config, ["llm_training.record_subset_mode"]), "prefix"
    )
    set_default(
        args,
        "group_questions_by_state",
        first_nested(config, ["llm_training.group_questions_by_state"]),
        False,
    )
    set_default(
        args, "questions_per_state_group", first_nested(config, ["llm_training.questions_per_state_group"]), 2
    )
    set_default(args, "soft_prompt_scale", first_nested(config, ["adapter.soft_prompt_scale"]), 0.05)
    set_default(
        args,
        "prompt_template",
        first_nested(config, ["llm_training.prompt_template", "prompt.template"]),
        "task_specific",
    )
    set_default(args, "max_prompt_tokens", first_nested(config, ["llm_training.max_prompt_tokens"]), 256)
    set_default(args, "max_target_tokens", first_nested(config, ["llm_training.max_target_tokens"]), 8)
    set_default(args, "append_eos", first_nested(config, ["llm_training.append_eos"]), True)
    set_default(
        args,
        "eval_baselines",
        value_to_csv(first_nested(config, ["llm_training.eval_baselines"])),
        "correct,no_latent,zero_latent,shuffled",
    )
    set_default(
        args,
        "final_eval_baselines",
        value_to_csv(first_nested(config, ["llm_training.final_eval_baselines"])),
        args.eval_baselines,
    )
    set_default(args, "choice_score", first_nested(config, ["llm_training.choice_score"]), "mean")
    set_default(
        args, "choice_scoring_mode", first_nested(config, ["llm_training.choice_scoring_mode"]), "auto"
    )
    set_default(args, "log_interval", first_nested(config, ["llm_training.log_interval"]), 20)
    set_default(args, "console_progress", first_nested(config, ["llm_training.console_progress"]), False)
    set_default(args, "save_step_metrics", first_nested(config, ["llm_training.save_step_metrics"]), False)
    set_default(
        args,
        "checkpoint_updates",
        value_to_csv(first_nested(config, ["llm_training.checkpoint_updates"])),
        "",
    )
    set_default(
        args,
        "checkpoint_fractions",
        value_to_csv(first_nested(config, ["llm_training.checkpoint_fractions"])),
        "",
    )
    set_default(
        args,
        "checkpoint_screening_records",
        first_nested(config, ["llm_training.checkpoint_screening_records"]),
        0,
    )
    set_default(
        args,
        "checkpoint_full_eval_top_k",
        first_nested(config, ["llm_training.checkpoint_full_eval_top_k"]),
        1,
    )
    set_default(args, "evaluate_test", first_nested(config, ["llm_training.evaluate_test"]), True)
    set_default(
        args,
        "checkpoint_metric",
        first_nested(config, ["llm_training.checkpoint_metric"]),
        "correct_accuracy",
    )
    set_default(args, "wandb_enabled", first_nested(config, ["wandb.enabled"]), False)
    set_default(args, "wandb_api_key", first_nested(config, ["wandb.api_key"]), None)
    set_default(args, "wandb_project", first_nested(config, ["wandb.project"]), "tensor-compression")
    set_default(args, "wandb_entity", first_nested(config, ["wandb.entity"]), None)
    set_default(args, "wandb_group", first_nested(config, ["wandb.group"]), "adapter")
    set_default(args, "wandb_tags", value_to_csv(first_nested(config, ["wandb.tags"])), "adapter,tensor-llm")
    set_default(args, "wandb_mode", first_nested(config, ["wandb.mode"]), "offline")
    set_default(args, "wandb_log_model", first_nested(config, ["wandb.log_model"]), False)
    set_default(args, "wandb_detailed_metrics", first_nested(config, ["wandb.detailed_metrics"]), False)
    require_args(args, ["qa_dir", "latent_dir", "model_name_or_path", "output_root"])
    positive_integer_settings = (
        "epochs",
        "batch_size",
        "eval_batch_size",
        "eval_choice_batch_size",
        "train_choice_batch_size",
        "gradient_accumulation_steps",
        "max_prompt_tokens",
        "max_target_tokens",
        "log_interval",
    )
    for setting in positive_integer_settings:
        if int(getattr(args, setting)) <= 0:
            raise ValueError(f"llm_training.{setting} must be positive.")
    if args.adapter_architecture != "alignment_adapter":
        raise ValueError("Prefix initialization requires adapter.architecture=alignment_adapter.")
    if str(args.choice_scoring_mode) not in {"auto", "label", "sequence"}:
        raise ValueError(f"Unsupported llm_training.choice_scoring_mode: {args.choice_scoring_mode}")
    if str(args.adapter_init_checkpoint or "").strip().lower() in {"", "none", "null"}:
        raise ValueError(
            f"adapter.architecture={'alignment_adapter'} requires adapter.init_checkpoint from stage 1."
        )
    if int(args.initial_eval_records) < 0:
        raise ValueError("llm_training.initial_eval_records must be non-negative.")
    if str(args.record_subset_mode) not in {"prefix", "hash_state"}:
        raise ValueError("llm_training.record_subset_mode must be 'prefix' or 'hash_state'.")
    if int(args.latent_cache_size) < 0 or int(args.num_workers) < 0:
        raise ValueError("llm_training.latent_cache_size and num_workers must be non-negative.")
    if str(args.latent_channel_policy) not in LATENT_CHANNEL_POLICIES:
        raise ValueError(
            f"llm_training.latent_channel_policy must be one of {sorted(LATENT_CHANNEL_POLICIES)}."
        )
    if (
        not math.isfinite(float(args.distributed_timeout_seconds))
        or float(args.distributed_timeout_seconds) <= 0.0
    ):
        raise ValueError("llm_training.distributed_timeout_seconds must be finite and positive.")
    if float(args.min_host_memory_available_gib) < 0:
        raise ValueError("llm_training.min_host_memory_available_gib must be non-negative.")
    for setting in (
        "ce_loss_weight",
        "choice_ce_loss_weight",
        "ranking_loss_weight",
        "ranking_loss_margin",
        "matched_group_loss_weight",
        "matched_group_loss_margin",
    ):
        value = float(getattr(args, setting))
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"llm_training.{setting} must be non-negative.")
    for setting in ("lr",):
        value = float(getattr(args, setting))
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{setting} must be finite and positive.")
    for setting in ("weight_decay", "grad_clip_norm"):
        value = float(getattr(args, setting))
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"llm_training.{setting} must be finite and non-negative.")
    validate_adapter_loss_contract(args)
    if not 0.0 <= float(args.dropout) < 1.0:
        raise ValueError("adapter.dropout must be in [0, 1).")
    if int(args.local_context_layer) < 0:
        raise ValueError("adapter.local_context_layer must be non-negative.")
    if int(args.questions_per_state_group) <= 0:
        raise ValueError("llm_training.questions_per_state_group must be positive.")
    if bool(args.group_questions_by_state) and int(args.questions_per_state_group) > int(args.batch_size):
        raise ValueError("llm_training.questions_per_state_group cannot exceed llm_training.batch_size.")
    if float(args.matched_group_loss_weight) > 0.0:
        if not bool(args.group_questions_by_state):
            raise ValueError("matched_group_loss_weight requires explicit grouped batches.")
        if float(args.choice_ce_loss_weight) <= 0.0:
            raise ValueError("matched_group_loss_weight requires a positive choice_ce_loss_weight.")
    checkpoint_updates = [int(value) for value in parse_csv(args.checkpoint_updates)]
    if any((value <= 0 for value in checkpoint_updates)) or len(checkpoint_updates) != len(
        set(checkpoint_updates)
    ):
        raise ValueError("llm_training.checkpoint_updates must contain unique positive integers.")
    args.checkpoint_updates = ",".join((str(value) for value in sorted(checkpoint_updates)))
    checkpoint_fractions = [float(value) for value in parse_csv(args.checkpoint_fractions)]
    if checkpoint_fractions and (
        any((not math.isfinite(value) or value <= 0.0 or value > 1.0 for value in checkpoint_fractions))
        or len(checkpoint_fractions) != len(set(checkpoint_fractions))
    ):
        raise ValueError("llm_training.checkpoint_fractions must contain unique finite values in (0, 1].")
    if checkpoint_updates and checkpoint_fractions:
        raise ValueError("Configure checkpoint_updates or checkpoint_fractions, not both.")
    args.checkpoint_fractions = ",".join((f"{value:g}" for value in sorted(checkpoint_fractions)))
    if int(args.checkpoint_screening_records) < 0:
        raise ValueError("llm_training.checkpoint_screening_records must be non-negative.")
    if int(args.checkpoint_full_eval_top_k) <= 0:
        raise ValueError("llm_training.checkpoint_full_eval_top_k must be positive.")
    if not math.isfinite(float(args.warmup_ratio)) or not 0.0 <= float(args.warmup_ratio) < 1.0:
        raise ValueError("llm_training.warmup_ratio must be in [0, 1).")
    if not math.isfinite(float(args.min_lr_ratio)) or not 0.0 <= float(args.min_lr_ratio) <= 1.0:
        raise ValueError("llm_training.min_lr_ratio must be in [0, 1].")
    for setting in ("eval_baselines", "final_eval_baselines"):
        configured_baselines = parse_csv(getattr(args, setting))
        unknown_baselines = sorted(set(configured_baselines) - SUPPORTED_BASELINE_MODES)
        if unknown_baselines:
            raise ValueError(f"llm_training.{setting} contains unsupported modes: {unknown_baselines}")
        if "correct" not in configured_baselines:
            raise ValueError(f"llm_training.{setting} must include correct.")
    if defaulted_loss_fields:
        print(
            f"warning: config omits {','.join((f'llm_training.{field}' for field in defaulted_loss_fields))}; using built-in training defaults."
        )
    return args


def parse_csv(raw: str | Sequence[str] | None) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, Sequence) and (not isinstance(raw, str)):
        return [str(part).strip() for part in raw if str(part).strip()]
    return [part.strip() for part in str(raw).split(",") if part.strip()]


def checkpoint_updates_from_fractions(total_updates: int, fractions: Sequence[float]) -> list[int]:
    if int(total_updates) <= 0:
        raise ValueError("total_updates must be positive.")
    normalized = sorted({float(value) for value in fractions})
    if not normalized or any(
        (not math.isfinite(value) or value <= 0.0 or value > 1.0 for value in normalized)
    ):
        raise ValueError("Checkpoint fractions must be unique finite values in (0, 1].")
    updates = sorted(
        {min(int(total_updates), max(1, int(math.ceil(value * int(total_updates))))) for value in normalized}
    )
    if updates[-1] != int(total_updates):
        raise ValueError("Checkpoint fractions must include 1.0 so the final update is saved.")
    return updates


def gradient_l2_norm(parameters) -> float:
    norms = [
        parameter.grad.detach().norm(2).float() for parameter in parameters if parameter.grad is not None
    ]
    if not norms:
        return 0.0
    return float(torch.linalg.vector_norm(torch.stack(norms)).cpu().item())


def adamw_parameter_groups(
    module: nn.Module, learning_rate: float, weight_decay: float, name: str, include_frozen: bool = False
) -> list[dict[str, Any]]:
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for parameter_name, parameter in module.named_parameters():
        if not parameter.requires_grad and (not bool(include_frozen)):
            continue
        if parameter.ndim < 2 or parameter_name.endswith("bias"):
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    groups: list[dict[str, Any]] = []
    if decay:
        groups.append(
            {
                "params": decay,
                "lr": float(learning_rate),
                "weight_decay": float(weight_decay),
                "name": f"{name}_decay",
            }
        )
    if no_decay:
        groups.append(
            {"params": no_decay, "lr": float(learning_rate), "weight_decay": 0.0, "name": f"{name}_no_decay"}
        )
    return groups


def optimizer_group_lr(optimizer: torch.optim.Optimizer, prefix: str, default: float = 0.0) -> float:
    for group in optimizer.param_groups:
        if str(group.get("name", "")).startswith(str(prefix)):
            return float(group["lr"])
    return float(default)


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_name: str,
    total_updates: int,
    warmup_ratio: float,
    min_lr_ratio: float,
) -> tuple[torch.optim.lr_scheduler.LambdaLR, int]:
    total_updates = max(1, int(total_updates))
    warmup_updates = min(total_updates - 1, int(round(total_updates * float(warmup_ratio))))

    def lr_factor(step: int) -> float:
        if warmup_updates > 0 and int(step) < warmup_updates:
            return max(1.0 / warmup_updates, float(step + 1) / warmup_updates)
        if str(scheduler_name) == "constant":
            return 1.0
        decay_updates = max(1, total_updates - warmup_updates)
        progress = min(1.0, max(0.0, (float(step) - warmup_updates) / decay_updates))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * cosine

    return (torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor), warmup_updates)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_run_dir(output_root: str | Path, run_name: str) -> Path:
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = root / f"{timestamp}_{run_name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def resolve_model_dtype(raw: str, device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    if raw == "auto":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    mapping = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    return mapping[raw]


def set_frozen_llm_execution_mode(model: nn.Module, checkpoint_training: bool) -> None:
    checkpointing_active = bool(getattr(model, "is_gradient_checkpointing", False))
    model.eval()
    if checkpoint_training and checkpointing_active:
        decoder = getattr(model, "model", model)
        if not isinstance(decoder, nn.Module):
            raise TypeError("The frozen causal LLM exposes a non-module decoder backbone.")
        decoder.training = True


def frozen_llm_checkpoint_execution_active(model: nn.Module) -> bool:
    """Return whether the frozen decoder is in its checkpoint-enabled execution mode."""
    decoder = getattr(model, "model", model)
    if not isinstance(decoder, nn.Module):
        raise TypeError("The frozen causal LLM exposes a non-module decoder backbone.")
    return bool(getattr(model, "is_gradient_checkpointing", False) and decoder.training)


def load_tokenizer(args: argparse.Namespace):
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path, cache_dir=args.cache_dir, trust_remote_code=bool(args.trust_remote_code)
    )
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.unk_token is not None:
            tokenizer.pad_token = tokenizer.unk_token
        else:
            raise ValueError("Tokenizer has no pad/eos/unk token; cannot build padded batches.")
    return tokenizer


def load_llm(args: argparse.Namespace, device: torch.device):
    model_dtype = resolve_model_dtype(str(args.torch_dtype), device)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        cache_dir=args.cache_dir,
        dtype=model_dtype,
        trust_remote_code=bool(args.trust_remote_code),
        low_cpu_mem_usage=bool(getattr(args, "low_cpu_mem_usage", True)),
    )
    model.to(device)
    gc.collect()
    model.config.use_cache = False
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if bool(args.llm_gradient_checkpointing):
        enable_checkpointing = getattr(model, "gradient_checkpointing_enable", None)
        if not callable(enable_checkpointing):
            raise ValueError("The selected causal LLM does not support gradient checkpointing.")
        try:
            enable_checkpointing(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError as exc:
            raise RuntimeError(
                "Stage-2 soft-prefix training requires non-reentrant gradient checkpointing. Upgrade transformers or explicitly disable llm_training.llm_gradient_checkpointing for a memory-bounded smoke run."
            ) from exc
        if not bool(getattr(model, "is_gradient_checkpointing", False)):
            raise RuntimeError("The causal LLM did not report active gradient checkpointing.")
        set_frozen_llm_execution_mode(model, checkpoint_training=True)
    else:
        set_frozen_llm_execution_mode(model, checkpoint_training=False)
    return (model, model_dtype)


def load_llm_with_bounded_host_memory(args: argparse.Namespace, device: torch.device):
    """Load DDP replicas sequentially to bound concurrent CPU checkpoint copies."""
    serialize = bool(getattr(args, "serialize_llm_loading", True))
    minimum_available_gib = float(getattr(args, "min_host_memory_available_gib", 0.0))
    if not distributed_is_initialized() or not serialize:
        enforce_host_memory_floor(device, minimum_available_gib, "LLM loading")
        return load_llm(args, device)
    llm = None
    model_dtype = None
    for load_rank in range(distributed_world_size()):
        reports = enforce_host_memory_floor(
            device, minimum_available_gib, f"LLM loading for rank {load_rank}"
        )
        if is_main_process() and reports:
            print(
                f"startup=llm_load_rank rank={load_rank}/{distributed_world_size() - 1} host_available={min((item['available_gib'] for item in reports)):.2f}GiB rank_rss="
                + ",".join((f"r{int(item['rank'])}:{item['process_rss_gib']:.2f}GiB" for item in reports))
            )
        local_error: BaseException | None = None
        if distributed_rank() == load_rank:
            try:
                llm, model_dtype = load_llm(args, device)
            except BaseException as exc:
                local_error = exc
        error_payload = [
            None if local_error is None else f"{type(local_error).__name__}: {str(local_error)[:2000]}"
        ]
        dist.broadcast_object_list(error_payload, src=load_rank)
        if error_payload[0] is not None:
            raise RuntimeError(
                f"Distributed LLM loading failed on rank {load_rank}: {error_payload[0]}"
            ) from local_error
        distributed_barrier()
    if llm is None or model_dtype is None:
        raise RuntimeError("The local rank did not construct its frozen LLM replica.")
    return (llm, model_dtype)


def apply_runtime_environment(args: argparse.Namespace) -> None:
    if args.hf_home:
        os.environ.setdefault("HF_HOME", str(args.hf_home))
    if args.cache_dir:
        os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(Path(args.cache_dir) / "hub"))
        os.environ.setdefault("TRANSFORMERS_CACHE", str(args.cache_dir))
    if not bool(args.console_progress):
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        transformers_logging.disable_progress_bar()


def qa_path(qa_dir: str | Path, split: str) -> Path:
    path = Path(qa_dir) / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"QA split file not found: {path}")
    return path


def validate_qa_latent_contract(
    metadata: Mapping[str, Any],
    *,
    configured_alignment_checkpoint: str | Path | None,
    require_formal_contract: bool,
) -> dict[str, Any] | None:
    """Bind every formal latent payload to one immutable Stage-1 checkpoint."""
    metadata_format = str(metadata.get("format", ""))
    if metadata_format not in {PATCH_QA_FORMAT, PATCH_MATCHED_QA_FORMAT}:
        if require_formal_contract:
            raise ValueError(
                f"Formal patch QA requires a supported immutable QA format, got {metadata_format!r}. Regenerate QA and latent caches with src/tensor_compression/workflows/build_mcq.py."
            )
        return None
    latent_format = str(metadata.get("latent_format", ""))
    if latent_format != PATCH_LATENT_FORMAT:
        raise ValueError(
            f"Patch QA metadata requires latent_format={PATCH_LATENT_FORMAT!r}, got {latent_format!r}."
        )
    latent_audit_format = str(metadata.get("latent_audit_format", ""))
    if latent_audit_format != PATCH_LATENT_AUDIT_FORMAT:
        raise ValueError(
            "Patch QA metadata has a missing or stale latent_audit_format; regenerate the QA JSONL with src/tensor_compression/workflows/build_mcq.py."
        )
    raw_shape = metadata.get("latent_shape")
    if not isinstance(raw_shape, Sequence) or isinstance(raw_shape, (str, bytes)):
        raise ValueError("Patch QA metadata latent_shape must be a three-element integer sequence.")
    latent_shape = [int(value) for value in raw_shape]
    if len(latent_shape) != 3 or any((value <= 0 for value in latent_shape)):
        raise ValueError(f"Patch QA metadata has invalid latent_shape={latent_shape}.")
    storage_dtype = str(metadata.get("storage_dtype", ""))
    if storage_dtype not in {"float16", "float32"}:
        raise ValueError(f"Patch QA metadata has unsupported storage_dtype={storage_dtype!r}.")
    normalization = metadata.get("encoder_input_normalization")
    if not isinstance(normalization, Mapping):
        raise ValueError("Patch QA metadata is missing encoder_input_normalization.")
    normalized_config = canonical_normalization(normalization)
    mode = normalized_config["mode"]
    scope = normalized_config["scope"]
    if (
        mode != "zscore"
        or scope != "channel"
        or any((normalized_config[name] is not None for name in ("clip_min", "clip_max")))
    ):
        raise ValueError(
            f"Formal Stage 2 expects unclipped per-patch channel z-score latents; metadata reports {normalized_config}."
        )
    metadata_checkpoint = str(metadata.get("alignment_checkpoint", "")).strip()
    configured_checkpoint = str(configured_alignment_checkpoint or "").strip()
    checkpoint = configured_checkpoint or metadata_checkpoint
    if not checkpoint:
        raise ValueError("Patch QA metadata/config does not identify the Stage-1 alignment checkpoint.")
    if metadata_checkpoint and canonical_path(metadata_checkpoint) != canonical_path(checkpoint):
        raise ValueError(
            f"Patch QA latent contract points to a different Stage-1 checkpoint: metadata={canonical_path(metadata_checkpoint)}, configured={canonical_path(checkpoint)}."
        )
    metadata_sha256 = str(metadata.get("alignment_checkpoint_sha256", "")).lower()
    if len(metadata_sha256) != 64 or any(
        (character not in "0123456789abcdef" for character in metadata_sha256)
    ):
        raise ValueError("Patch QA metadata has a missing or invalid alignment_checkpoint_sha256.")
    actual_sha256 = sha256_file(checkpoint)
    if actual_sha256 != metadata_sha256:
        raise ValueError(
            f"The Stage-1 checkpoint file changed after patch latents were generated: path={canonical_path(checkpoint)}, metadata_sha256={metadata_sha256}, actual_sha256={actual_sha256}. Regenerate the latent cache."
        )
    return {
        "format": PATCH_LATENT_FORMAT,
        "latent_audit_format": PATCH_LATENT_AUDIT_FORMAT,
        "alignment_checkpoint": canonical_path(checkpoint),
        "alignment_checkpoint_sha256": actual_sha256,
        "encoder_input_normalization": normalized_config,
        "latent_shape": latent_shape,
        "storage_dtype": storage_dtype,
    }


def audit_qa_metadata(args: argparse.Namespace) -> dict[str, Any]:
    build_marker = Path(args.qa_dir) / PATCH_QA_BUILD_MARKER
    if build_marker.exists():
        raise RuntimeError(
            f"Patch QA assets are marked as an incomplete or active build: {build_marker}. Finish/rerun src/tensor_compression/workflows/build_mcq.py before Stage 2."
        )
    metadata_path = Path(args.qa_dir) / "metadata.json"
    if not metadata_path.exists():
        if bool(args.require_disjoint_splits):
            raise FileNotFoundError(
                f"Formal patch QA training requires metadata for provenance checks: {metadata_path}"
            )
        return {"available": False, "path": str(metadata_path), "evaluation_scope": "sanity_only"}
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    if not isinstance(metadata, Mapping):
        raise ValueError(f"Expected a JSON object in {metadata_path}.")
    metadata_format = str(metadata.get("format", ""))
    legacy_metadata_format = "tensor_patch_qa_v2"
    prompt_contract = str(metadata.get("prompt_contract", ""))
    coordinate_origin = int(metadata.get("natural_language_coordinate_origin", -1))
    supported_formal_formats = {PATCH_QA_FORMAT, PATCH_MATCHED_QA_FORMAT}
    if bool(args.require_disjoint_splits) and (
        metadata_format not in supported_formal_formats
        or prompt_contract != PATCH_QA_PROMPT_CONTRACT
        or coordinate_origin != 1
    ):
        raise ValueError(
            f"Formal patch QA training requires regenerated encoder-zscore, one-based natural-language prompts. Observed format={metadata_format!r}, prompt_contract={prompt_contract!r}, coordinate_origin={coordinate_origin}. Run src/tensor_compression/workflows/build_mcq.py with the current code; formal v3 caches must be regenerated or strictly revalidated."
        )
    if not bool(args.require_disjoint_splits) and metadata_format not in {
        PATCH_QA_FORMAT,
        PATCH_MATCHED_QA_FORMAT,
        legacy_metadata_format,
    }:
        raise ValueError(f"Unsupported patch QA metadata format={metadata_format!r}.")
    matched_group_format = str(metadata.get("matched_group_format", ""))
    if metadata_format == PATCH_MATCHED_QA_FORMAT:
        if matched_group_format != MATCHED_GROUP_FORMAT:
            raise ValueError(
                f"Matched Stage-2 QA metadata has an unsupported group contract: {matched_group_format!r}."
            )
        if not bool(metadata.get("requires_explicit_group_sampler", False)):
            raise ValueError("Matched Stage-2 QA must require the explicit group sampler.")
        if not bool(args.group_questions_by_state):
            raise ValueError(
                "tensor_patch_matched_qa_v1 cannot be trained without group_questions_by_state=true."
            )
        stage2b = metadata.get("stage2b")
        if not isinstance(stage2b, Mapping):
            raise ValueError("Matched Stage-2 QA metadata is missing its stage2b contract.")
        expected_batch_group_size = int(stage2b.get("batch_group_size", 0))
        expected_records_per_state = int(stage2b.get("records_per_train_state", 0))
        if expected_batch_group_size != 3 or expected_records_per_state != 9:
            raise ValueError(
                "Matched Stage-2 QA must declare three-record atomic groups and nine records per state."
            )
        if int(args.questions_per_state_group) != expected_batch_group_size:
            raise ValueError(
                f"The configured questions_per_state_group must equal the matched QA atomic group size: configured={args.questions_per_state_group}, group_size={expected_batch_group_size}."
            )
        validate_atomic_group_batch_size(
            int(args.batch_size), expected_batch_group_size, context="Matched Stage-2 QA"
        )
    qa_fields = [str(field) for field in metadata.get("fields", [])]
    alignment_fields = [str(field) for field in metadata.get("alignment_fields", [])]
    allow_unseen_alignment_fields = bool(metadata.get("allow_unseen_alignment_fields", False))
    unseen_alignment_fields = sorted(set(qa_fields) - set(alignment_fields))
    if bool(args.require_disjoint_splits) and (
        not alignment_fields or (unseen_alignment_fields and (not allow_unseen_alignment_fields))
    ):
        raise ValueError(
            f"Formal patch QA metadata does not prove that stage 1 covered every QA field: qa_fields={qa_fields}, alignment_fields={alignment_fields}, unseen={unseen_alignment_fields}, allow_unseen={allow_unseen_alignment_fields}. Regenerate with a matching multi-field stage-1 checkpoint."
        )
    observed_alignment = metadata.get("alignment_checkpoint")
    configured_alignment = getattr(args, "qa_alignment_checkpoint", None)
    adapter_init = str(args.adapter_init_checkpoint or "").strip()
    direct_alignment_provenance: dict[str, Any] | None = None
    if is_direct_alignment_architecture("alignment_adapter") or False:
        direct_alignment_provenance = validate_direct_alignment_provenance(
            metadata_checkpoint=observed_alignment,
            configured_checkpoint=configured_alignment,
            adapter_checkpoint=adapter_init,
            require_metadata_checkpoint=bool(args.require_disjoint_splits),
        )
    elif observed_alignment and configured_alignment:
        observed_path = _configured_checkpoint_path(observed_alignment)
        configured_path = _configured_checkpoint_path(configured_alignment)
        if observed_path != configured_path:
            raise ValueError(
                f"Patch QA metadata was generated with a different alignment checkpoint. metadata={observed_path}, config={configured_path}."
            )
    latent_contract = validate_qa_latent_contract(
        metadata,
        configured_alignment_checkpoint=configured_alignment,
        require_formal_contract=bool(args.require_disjoint_splits),
    )
    split_mode = str(metadata.get("split_mode", "unknown"))
    if bool(args.require_disjoint_splits) and split_mode != "sample":
        raise ValueError(f"Formal patch QA training requires metadata split_mode=sample, got {split_mode!r}.")
    question_seed_mode = str(metadata.get("question_seed_mode", "legacy_record_order"))
    supported_seed_modes = {
        "sha256(seed|patch_id)",
        "sha256(seed|patch_id|variant)",
        "sha256(seed|state_ref|namespace)",
    }
    if bool(args.require_disjoint_splits) and question_seed_mode not in supported_seed_modes:
        raise ValueError(
            "Formal patch QA training requires independently seeded questions. Regenerate the QA JSONL with src/tensor_compression/workflows/build_mcq.py; existing latent files will be reused."
        )
    question_variants = dict(metadata.get("question_variants", {}))
    if bool(args.group_questions_by_state) and metadata_format != PATCH_MATCHED_QA_FORMAT:
        train_variants = int(question_variants.get(str(args.train_split), 1))
        if train_variants < int(args.questions_per_state_group):
            raise ValueError(
                f"Grouped natural-language training requires at least {int(args.questions_per_state_group)} train question variants per tensor/task, but QA metadata reports {train_variants}. Run src/tensor_compression/workflows/build_mcq.py with the current config first."
            )
    return {
        "available": True,
        "path": str(metadata_path),
        "format": metadata_format,
        "matched_group_format": matched_group_format or None,
        "prompt_contract": prompt_contract,
        "natural_language_coordinate_origin": coordinate_origin,
        "alignment_checkpoint": str(observed_alignment or ""),
        "alignment_checkpoint_sha256": str(metadata.get("alignment_checkpoint_sha256", "")),
        "latent_contract": latent_contract,
        "direct_alignment_provenance": direct_alignment_provenance,
        "hdf5_path": str(metadata.get("hdf5_path", "")),
        "fields": qa_fields,
        "alignment_fields": alignment_fields,
        "allow_unseen_alignment_fields": allow_unseen_alignment_fields,
        "patch_size": int(metadata.get("patch_size", -1)),
        "split_mode": split_mode,
        "question_seed_mode": question_seed_mode,
        "question_variants": question_variants,
        "include_oracle_in_source": bool(metadata.get("include_oracle", False)),
    }


def build_local_conditioning_prompt(record: Mapping[str, Any], prompt_template: str) -> str:
    prompt = build_prompt(record, prompt_template=prompt_template)
    answer_anchor = "Answer:"
    if not prompt.endswith(answer_anchor):
        raise ValueError("The local conditioning prompt requires the main prompt to end with 'Answer:'.")
    return f"{prompt[:-len(answer_anchor)]}{LOCAL_QUESTION_ANCHOR_TEXT}"


def audit_prompt_tokenization(
    datasets: Mapping[str, TensorReadoutQADataset],
    tokenizer,
    max_prompt_tokens: int,
    prompt_template: str,
    audit_local_conditioning_prompt: bool = True,
) -> dict[str, Any]:
    limit = int(max_prompt_tokens)
    summary: dict[str, Any] = {
        "max_prompt_tokens": limit,
        "prompt_template": str(prompt_template),
        "local_conditioning_prompt_audited": bool(audit_local_conditioning_prompt),
        "splits": {},
        "truncated_records": 0,
        "local_truncated_records": 0,
        "truncated_examples": [],
    }
    for split, dataset in datasets.items():
        split_total_tokens = 0
        split_max_tokens = 0
        split_truncated = 0
        split_local_max_tokens = 0
        split_local_truncated = 0
        task_stats: dict[str, dict[str, int]] = defaultdict(
            lambda: {"records": 0, "max_tokens": 0, "truncated": 0}
        )
        batch_size = 256
        for start in range(0, len(dataset.records), batch_size):
            records = dataset.records[start : start + batch_size]
            prompts: list[str] = []
            for record in records:
                query = str(record.get("query") or record.get("question") or "").strip()
                choices = record.get("choices")
                if not query:
                    raise ValueError(
                        f"Prompt audit found an empty natural-language query: {record.get('qa_id')}"
                    )
                if not isinstance(choices, Sequence) or isinstance(choices, str) or (not choices):
                    raise ValueError(f"Prompt audit found empty choices: {record.get('qa_id')}")
                prompt = build_prompt(record, prompt_template=prompt_template)
                expected_choices = "Choices: " + ", ".join((str(choice) for choice in choices))
                if query not in prompt or expected_choices not in prompt:
                    raise ValueError(
                        f"Prompt audit found a query/choice rendering mismatch: {record.get('qa_id')}"
                    )
                prompts.append(prompt)
            encoded = tokenizer(prompts, add_special_tokens=True, truncation=False)["input_ids"]
            local_encoded: Sequence[Sequence[int] | None]
            if audit_local_conditioning_prompt:
                local_encoded = tokenizer(
                    [
                        build_local_conditioning_prompt(record, prompt_template=prompt_template)
                        for record in records
                    ],
                    add_special_tokens=True,
                    truncation=False,
                )["input_ids"]
            else:
                local_encoded = [None] * len(records)
            for record, token_ids, local_token_ids in zip(records, encoded, local_encoded):
                token_count = len(token_ids)
                local_token_count = len(local_token_ids) if local_token_ids is not None else 0
                task = str(record.get("task_type", "unknown"))
                task_stat = task_stats[task]
                task_stat["records"] += 1
                task_stat["max_tokens"] = max(task_stat["max_tokens"], token_count)
                split_total_tokens += token_count
                split_max_tokens = max(split_max_tokens, token_count)
                split_local_max_tokens = max(split_local_max_tokens, local_token_count)
                if token_count > limit:
                    split_truncated += 1
                    task_stat["truncated"] += 1
                    if len(summary["truncated_examples"]) < 8:
                        summary["truncated_examples"].append(
                            {
                                "split": split,
                                "qa_id": str(record.get("qa_id", "")),
                                "task_type": task,
                                "tokens": token_count,
                            }
                        )
                if audit_local_conditioning_prompt and local_token_count > limit:
                    split_local_truncated += 1
                    if len(summary["truncated_examples"]) < 8:
                        summary["truncated_examples"].append(
                            {
                                "split": split,
                                "qa_id": str(record.get("qa_id", "")),
                                "task_type": task,
                                "tokens": local_token_count,
                                "path": "local_conditioning_prompt",
                            }
                        )
        summary["splits"][split] = {
            "records": len(dataset),
            "mean_tokens": split_total_tokens / max(1, len(dataset)),
            "max_tokens": split_max_tokens,
            "truncated_records": split_truncated,
            "local_max_tokens": split_local_max_tokens,
            "local_truncated_records": split_local_truncated,
            "by_task": dict(sorted(task_stats.items())),
        }
        summary["truncated_records"] += split_truncated
        summary["local_truncated_records"] += split_local_truncated
    summary["all_prompts_fit"] = int(summary["truncated_records"]) == 0 and (
        not bool(audit_local_conditioning_prompt) or int(summary["local_truncated_records"]) == 0
    )
    return summary


def audit_choice_tokenization(datasets: Mapping[str, TensorReadoutQADataset], tokenizer) -> dict[str, Any]:
    labels = sorted(
        {
            str(choice)
            for dataset in datasets.values()
            for record in dataset.records
            for choice in (
                record.get("choices")
                if isinstance(record.get("choices"), Sequence)
                and (not isinstance(record.get("choices"), str))
                else [str(record.get("answer", ""))]
            )
        }
    )
    token_ids: dict[str, list[int]] = {
        label: [
            int(value)
            for value in tokenizer(" " + label, add_special_tokens=False, truncation=False)["input_ids"]
        ]
        for label in labels
    }
    single_token_ids = [values[0] for values in token_ids.values() if len(values) == 1]
    all_single_token = all((len(values) == 1 for values in token_ids.values())) and len(
        set(single_token_ids)
    ) == len(labels)
    return {
        "labels": labels,
        "token_ids": token_ids,
        "all_labels_single_token": bool(all_single_token),
        "training_path": (
            "single_forward_restricted_logits" if all_single_token else "sequence_likelihood_fallback"
        ),
        "evaluation_path": (
            "prompt_only_restricted_logits" if all_single_token else "sequence_likelihood_fallback"
        ),
    }


def encode_example(
    record: Mapping[str, Any],
    answer: str,
    tokenizer,
    max_prompt_tokens: int,
    max_target_tokens: int,
    append_eos: bool,
    prompt_template: str,
) -> tuple[list[int], list[int]]:
    prompt_ids = tokenizer(
        build_prompt(record, prompt_template=prompt_template), add_special_tokens=True, truncation=False
    )["input_ids"]
    if len(prompt_ids) > max_prompt_tokens:
        prompt_ids = prompt_ids[-max_prompt_tokens:]
    answer_ids = tokenizer(" " + str(answer), add_special_tokens=False, truncation=False)["input_ids"]
    if append_eos and tokenizer.eos_token_id is not None:
        answer_ids = list(answer_ids) + [int(tokenizer.eos_token_id)]
    if len(answer_ids) > max_target_tokens:
        answer_ids = answer_ids[:max_target_tokens]
    if not answer_ids:
        raise ValueError(f"Answer tokenized to an empty sequence: {answer!r}")
    return (list(prompt_ids), list(answer_ids))


def build_text_tensors(
    records: Sequence[Mapping[str, Any]],
    answers: Sequence[str],
    tokenizer,
    max_prompt_tokens: int,
    max_target_tokens: int,
    append_eos: bool,
    prompt_template: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    encoded = [
        encode_example(
            record=record,
            answer=answer,
            tokenizer=tokenizer,
            max_prompt_tokens=max_prompt_tokens,
            max_target_tokens=max_target_tokens,
            append_eos=append_eos,
            prompt_template=prompt_template,
        )
        for record, answer in zip(records, answers)
    ]
    total_lengths = [len(prompt_ids) + len(answer_ids) for prompt_ids, answer_ids in encoded]
    max_length = max(total_lengths)
    pad_id = int(tokenizer.pad_token_id)
    input_ids = torch.full((len(encoded), max_length), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(encoded), max_length), dtype=torch.long)
    labels = torch.full((len(encoded), max_length), IGNORE_INDEX, dtype=torch.long)
    for row, (prompt_ids, answer_ids) in enumerate(encoded):
        ids = prompt_ids + answer_ids
        input_ids[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        attention_mask[row, : len(ids)] = 1
        labels[row, len(prompt_ids) : len(ids)] = torch.tensor(answer_ids, dtype=torch.long)
    return (input_ids, attention_mask, labels)


def adapter_soft_embeds(
    adapter,
    latent_map,
    text_embeds,
    question_embeds=None,
    question_mask=None,
    records=None,
    mode="correct",
    detach_global_for_local=False,
):
    """Project the spatial field prefix into the language-model embedding space."""
    if mode == "no_latent":
        return text_embeds.new_zeros((latent_map.shape[0], adapter.soft_prompt_tokens, text_embeds.shape[-1]))
    if mode in {"correct", "shuffled", "zero_latent"}:
        return adapter.forward_soft_prompts(latent_map).to(dtype=text_embeds.dtype)
    raise ValueError(f"Unknown prefix mode: {mode}")


def selective_answer_statistics(
    llm,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    return_first_logits: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    decoder = None
    get_decoder = getattr(llm, "get_decoder", None)
    if callable(get_decoder):
        decoder = get_decoder()
    if decoder is None or decoder is llm:
        base_model_prefix = str(getattr(llm, "base_model_prefix", ""))
        decoder = getattr(llm, base_model_prefix, None) if base_model_prefix else None
    if decoder is None or decoder is llm:
        raise ValueError("The causal LLM does not expose a decoder for memory-efficient answer scoring.")
    output_embeddings = llm.get_output_embeddings()
    if output_embeddings is None:
        raise ValueError("The causal LLM does not expose output embeddings for answer scoring.")
    decoder_outputs = decoder(
        inputs_embeds=inputs_embeds, attention_mask=attention_mask, use_cache=False, return_dict=True
    )
    shift_hidden = decoder_outputs.last_hidden_state[:, :-1, :]
    shift_labels = labels[:, 1:]
    target_mask = shift_labels.ne(IGNORE_INDEX)
    if not bool(target_mask.any()):
        raise ValueError("Answer scoring received a batch without target tokens.")
    first_logits: torch.Tensor | None = None
    if return_first_logits:
        first_positions = target_mask.long().argmax(dim=1)
        batch_positions = torch.arange(labels.shape[0], device=labels.device)
        first_hidden = shift_hidden[batch_positions, first_positions]
        first_logits = output_embeddings(first_hidden).float()
    target_hidden = shift_hidden[target_mask]
    target_labels = shift_labels[target_mask]
    target_logits = output_embeddings(target_hidden).float()
    token_nll = F.cross_entropy(target_logits, target_labels, reduction="none")
    sequence_indices = (
        torch.arange(labels.shape[0], device=labels.device).unsqueeze(1).expand_as(target_mask)[target_mask]
    )
    sequence_nll = token_nll.new_zeros(labels.shape[0]).scatter_add(0, sequence_indices, token_nll)
    target_counts = target_mask.sum(dim=1)
    return (sequence_nll, target_counts, first_logits)


def selective_answer_nll(
    llm, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    sequence_nll, target_counts, _first_logits = selective_answer_statistics(
        llm=llm,
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        labels=labels,
        return_first_logits=False,
    )
    return (sequence_nll, target_counts)


def forward_answer_nll(
    llm,
    adapter: TensorPatchAlignmentAdapter,
    tokenizer,
    records: Sequence[Mapping[str, Any]],
    answers: Sequence[str],
    latent_map: torch.Tensor,
    device: torch.device,
    max_prompt_tokens: int,
    max_target_tokens: int,
    append_eos: bool,
    prompt_template: str,
    soft_prompt_mode: str = "correct",
    reduction: str = "mean",
    return_target_counts: bool = False,
    local_context_layer: int = 2,
    precomputed_soft_embeds: torch.Tensor | None = None,
    precomputed_soft_attention_mask: torch.Tensor | None = None,
    precomputed_question_context: tuple[torch.Tensor, torch.Tensor] | None = None,
    detach_global_for_local: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    validate_prefix_mask(adapter, precomputed_soft_embeds, precomputed_soft_attention_mask)
    input_ids, text_attention_mask, text_labels = build_text_tensors(
        records=records,
        answers=answers,
        tokenizer=tokenizer,
        max_prompt_tokens=max_prompt_tokens,
        max_target_tokens=max_target_tokens,
        append_eos=append_eos,
        prompt_template=prompt_template,
    )
    input_ids = input_ids.to(device)
    text_attention_mask = text_attention_mask.to(device)
    text_labels = text_labels.to(device)
    latent_map = latent_map.to(device, non_blocking=True)
    text_embeds = llm.get_input_embeddings()(input_ids)
    prompt_mask = text_labels.eq(IGNORE_INDEX) & text_attention_mask.bool()
    soft_embeds = precomputed_soft_embeds
    if soft_embeds is None:
        soft_embeds = adapter_soft_embeds(
            adapter,
            latent_map,
            text_embeds,
            question_embeds=text_embeds,
            question_mask=prompt_mask,
            records=records,
            mode=soft_prompt_mode,
            detach_global_for_local=detach_global_for_local,
        )
    soft_embeds = soft_embeds.to(device=device, dtype=text_embeds.dtype)
    inputs_embeds = torch.cat([soft_embeds, text_embeds], dim=1)
    soft_attention = prefix_attention_mask(
        adapter,
        soft_embeds,
        mode=soft_prompt_mode,
        dtype=text_attention_mask.dtype,
        precomputed=precomputed_soft_attention_mask,
    )
    attention_mask = torch.cat([soft_attention, text_attention_mask], dim=1)
    soft_labels = torch.full(
        (input_ids.shape[0], soft_embeds.shape[1]), IGNORE_INDEX, dtype=text_labels.dtype, device=device
    )
    labels = torch.cat([soft_labels, text_labels], dim=1)
    nll, target_counts = selective_answer_nll(
        llm=llm, inputs_embeds=inputs_embeds, attention_mask=attention_mask, labels=labels
    )
    if reduction == "mean":
        nll = nll / target_counts.clamp_min(1)
    elif reduction != "sum":
        raise ValueError(f"Unsupported NLL reduction: {reduction}")
    if return_target_counts:
        return (nll, target_counts)
    return nll


def single_token_choice_ids(
    records: Sequence[Mapping[str, Any]], tokenizer
) -> tuple[list[list[int]], list[int]] | None:
    token_ids_by_record: list[list[int]] = []
    target_indices: list[int] = []
    for record in records:
        choices = record.get("choices")
        if not isinstance(choices, Sequence) or isinstance(choices, str) or (not choices):
            choices = [str(record["answer"])]
        string_choices = [str(choice) for choice in choices]
        answer = str(record["answer"])
        if answer not in string_choices:
            string_choices = [answer] + string_choices
        encoded_choices: list[int] = []
        for choice in string_choices:
            encoded = tokenizer(" " + choice, add_special_tokens=False, truncation=False)["input_ids"]
            if len(encoded) != 1:
                return None
            encoded_choices.append(int(encoded[0]))
        if len(set(encoded_choices)) != len(encoded_choices):
            return None
        token_ids_by_record.append(encoded_choices)
        target_indices.append(string_choices.index(answer))
    return (token_ids_by_record, target_indices)


def single_token_choice_ce_loss(
    llm,
    adapter: TensorPatchAlignmentAdapter,
    tokenizer,
    records: Sequence[Mapping[str, Any]],
    latent_map: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
    soft_prompt_mode: str = "correct",
    choice_token_spec: tuple[list[list[int]], list[int]] | None = None,
    precomputed_question_context: tuple[torch.Tensor, torch.Tensor] | None = None,
    precomputed_soft_embeds: torch.Tensor | None = None,
    precomputed_soft_attention_mask: torch.Tensor | None = None,
    detach_global_for_local: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, dict[str, Any]]:
    validate_prefix_mask(adapter, precomputed_soft_embeds, precomputed_soft_attention_mask)
    answers = [str(record["answer"]) for record in records]
    input_ids, text_attention_mask, text_labels = build_text_tensors(
        records=records,
        answers=answers,
        tokenizer=tokenizer,
        max_prompt_tokens=int(args.max_prompt_tokens),
        max_target_tokens=int(args.max_target_tokens),
        append_eos=bool(args.append_eos),
        prompt_template=str(args.prompt_template),
    )
    input_ids = input_ids.to(device)
    text_attention_mask = text_attention_mask.to(device)
    text_labels = text_labels.to(device)
    latent_map = latent_map.to(device, non_blocking=True)
    text_embeds = llm.get_input_embeddings()(input_ids)
    prompt_mask = text_labels.eq(IGNORE_INDEX) & text_attention_mask.bool()
    soft_embeds = precomputed_soft_embeds
    if soft_embeds is None:
        soft_embeds = adapter_soft_embeds(
            adapter=adapter,
            latent_map=latent_map,
            text_embeds=text_embeds,
            question_embeds=text_embeds,
            question_mask=prompt_mask,
            records=records,
            mode=soft_prompt_mode,
            detach_global_for_local=detach_global_for_local,
        )
    soft_embeds = soft_embeds.to(device=device, dtype=text_embeds.dtype)
    inputs_embeds = torch.cat([soft_embeds, text_embeds], dim=1)
    soft_attention = prefix_attention_mask(
        adapter,
        soft_embeds,
        mode=soft_prompt_mode,
        dtype=text_attention_mask.dtype,
        precomputed=precomputed_soft_attention_mask,
    )
    attention_mask = torch.cat([soft_attention, text_attention_mask], dim=1)
    soft_labels = torch.full(
        (input_ids.shape[0], soft_embeds.shape[1]), IGNORE_INDEX, dtype=text_labels.dtype, device=device
    )
    labels = torch.cat([soft_labels, text_labels], dim=1)
    sequence_nll, target_counts, first_logits = selective_answer_statistics(
        llm=llm,
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        labels=labels,
        return_first_logits=True,
    )
    if first_logits is None:
        raise RuntimeError("Single-token choice scoring did not produce first-answer logits.")
    if choice_token_spec is None:
        choice_token_spec = single_token_choice_ids(records, tokenizer)
    if choice_token_spec is None:
        raise ValueError("Single-token choice scoring received a non-single-token choice set.")
    token_ids_by_record, target_indices = choice_token_spec
    losses: list[torch.Tensor] = []
    candidate_log_probs: list[torch.Tensor] = []
    hard_correct = 0
    for row, (candidate_ids, target_index) in enumerate(zip(token_ids_by_record, target_indices)):
        candidate_logits = first_logits[row, torch.tensor(candidate_ids, device=device)]
        candidate_log_probs.append(F.log_softmax(candidate_logits.float(), dim=-1))
        losses.append(
            F.cross_entropy(candidate_logits.unsqueeze(0), torch.tensor([target_index], device=device))
        )
        hard_correct += int(int(torch.argmax(candidate_logits.detach()).item()) == int(target_index))
    if not losses:
        raise ValueError("single_token_choice_ce_loss received an empty record batch.")
    return (
        torch.stack(losses).mean(),
        sequence_nll.sum() / target_counts.sum().clamp_min(1),
        torch.stack(losses),
        soft_embeds,
        {
            "choice_accuracy": hard_correct / max(1, len(losses)),
            "choice_01_loss": 1.0 - hard_correct / max(1, len(losses)),
            "choice_single_token_path": 1.0,
            "candidate_log_probs": candidate_log_probs,
            "candidate_target_indices": [int(value) for value in target_indices],
            "soft_attention_mask": soft_attention,
        },
    )


def _sequence_choice_ce_loss(
    llm,
    adapter: TensorPatchAlignmentAdapter,
    tokenizer,
    records: Sequence[Mapping[str, Any]],
    latent_map: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
    soft_prompt_mode: str = "correct",
    precomputed_question_context: tuple[torch.Tensor, torch.Tensor] | None = None,
    precomputed_soft_embeds: torch.Tensor | None = None,
    precomputed_soft_attention_mask: torch.Tensor | None = None,
    detach_global_for_local: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, dict[str, Any]]:
    validate_prefix_mask(adapter, precomputed_soft_embeds, precomputed_soft_attention_mask)
    candidate_records: list[Mapping[str, Any]] = []
    candidate_answers: list[str] = []
    candidate_latents: list[torch.Tensor] = []
    candidate_counts: list[int] = []
    target_indices: list[int] = []
    candidate_owners: list[int] = []
    for record_index, record in enumerate(records):
        choices = record.get("choices")
        if not isinstance(choices, Sequence) or isinstance(choices, str) or (not choices):
            choices = [str(record["answer"])]
        string_choices = [str(choice) for choice in choices]
        answer = str(record["answer"])
        if answer not in string_choices:
            string_choices = [answer] + string_choices
        candidate_counts.append(len(string_choices))
        target_indices.append(string_choices.index(answer))
        for choice in string_choices:
            candidate_records.append(record)
            candidate_answers.append(choice)
            candidate_latents.append(latent_map[record_index])
            candidate_owners.append(record_index)
    base_soft_embeds = precomputed_soft_embeds
    base_soft_attention_mask = None
    if base_soft_embeds is not None:
        base_soft_attention_mask = prefix_attention_mask(
            adapter, base_soft_embeds, mode=soft_prompt_mode, precomputed=precomputed_soft_attention_mask
        )
    candidate_soft_embeds = (
        torch.stack([base_soft_embeds[index] for index in candidate_owners], dim=0)
        if base_soft_embeds is not None
        else None
    )
    candidate_soft_attention_masks = (
        torch.stack([base_soft_attention_mask[index] for index in candidate_owners], dim=0)
        if base_soft_attention_mask is not None
        else None
    )
    nll_chunks: list[torch.Tensor] = []
    count_chunks: list[torch.Tensor] = []
    candidate_batch_size = max(1, int(args.train_choice_batch_size))
    for start in range(0, len(candidate_records), candidate_batch_size):
        end = min(len(candidate_records), start + candidate_batch_size)
        chunk_nll, chunk_counts = forward_answer_nll(
            llm=llm,
            adapter=adapter,
            tokenizer=tokenizer,
            records=candidate_records[start:end],
            answers=candidate_answers[start:end],
            latent_map=torch.stack(candidate_latents[start:end], dim=0),
            device=device,
            max_prompt_tokens=int(args.max_prompt_tokens),
            max_target_tokens=int(args.max_target_tokens),
            append_eos=bool(args.append_eos),
            prompt_template=str(args.prompt_template),
            soft_prompt_mode=soft_prompt_mode,
            reduction="sum",
            return_target_counts=True,
            local_context_layer=int(args.local_context_layer),
            precomputed_soft_embeds=(
                candidate_soft_embeds[start:end] if candidate_soft_embeds is not None else None
            ),
            precomputed_soft_attention_mask=(
                candidate_soft_attention_masks[start:end]
                if candidate_soft_attention_masks is not None
                else None
            ),
            detach_global_for_local=detach_global_for_local,
        )
        nll_chunks.append(chunk_nll)
        count_chunks.append(chunk_counts)
    flat_nll_sum = torch.cat(nll_chunks, dim=0)
    flat_target_counts = torch.cat(count_chunks, dim=0)
    if str(args.choice_score) == "mean":
        flat_nll = flat_nll_sum / flat_target_counts.clamp_min(1)
    elif str(args.choice_score) == "sum":
        flat_nll = flat_nll_sum
    else:
        raise ValueError(f"Unsupported choice_score: {args.choice_score}")
    losses: list[torch.Tensor] = []
    candidate_log_probs: list[torch.Tensor] = []
    correct_nll_sums: list[torch.Tensor] = []
    correct_target_counts: list[torch.Tensor] = []
    hard_correct = 0
    start = 0
    for count, target_index in zip(candidate_counts, target_indices):
        scores = -flat_nll[start : start + count]
        candidate_log_probs.append(F.log_softmax(scores.float(), dim=-1))
        target = torch.tensor([int(target_index)], dtype=torch.long, device=device)
        losses.append(F.cross_entropy(scores.unsqueeze(0), target))
        correct_flat_index = start + int(target_index)
        correct_nll_sums.append(flat_nll_sum[correct_flat_index])
        correct_target_counts.append(flat_target_counts[correct_flat_index])
        prediction = int(torch.argmax(scores.detach()).item())
        hard_correct += int(prediction == int(target_index))
        start += count
    if not losses:
        raise ValueError("choice_ce_loss received an empty record batch.")
    loss = torch.stack(losses).mean()
    correct_answer_ce = torch.stack(correct_nll_sums).sum() / torch.stack(
        correct_target_counts
    ).sum().clamp_min(1)
    accuracy = hard_correct / max(1, len(losses))
    return (
        loss,
        correct_answer_ce,
        torch.stack(losses),
        base_soft_embeds,
        {
            "choice_accuracy": float(accuracy),
            "choice_01_loss": float(1.0 - accuracy),
            "choice_single_token_path": 0.0,
            "candidate_log_probs": candidate_log_probs,
            "candidate_target_indices": [int(value) for value in target_indices],
            "soft_attention_mask": base_soft_attention_mask,
        },
    )


def choice_ce_loss(
    llm,
    adapter: TensorPatchAlignmentAdapter,
    tokenizer,
    records: Sequence[Mapping[str, Any]],
    latent_map: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
    soft_prompt_mode: str = "correct",
    precomputed_question_context: tuple[torch.Tensor, torch.Tensor] | None = None,
    precomputed_soft_embeds: torch.Tensor | None = None,
    precomputed_soft_attention_mask: torch.Tensor | None = None,
    detach_global_for_local: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, dict[str, Any]]:
    choice_token_spec = single_token_choice_ids(records, tokenizer)
    scoring_mode = str(args.choice_scoring_mode)
    if scoring_mode == "sequence":
        choice_token_spec = None
    elif choice_token_spec is not None:
        return single_token_choice_ce_loss(
            llm=llm,
            adapter=adapter,
            tokenizer=tokenizer,
            records=records,
            latent_map=latent_map,
            device=device,
            args=args,
            soft_prompt_mode=soft_prompt_mode,
            choice_token_spec=choice_token_spec,
            precomputed_question_context=precomputed_question_context,
            precomputed_soft_embeds=precomputed_soft_embeds,
            precomputed_soft_attention_mask=precomputed_soft_attention_mask,
            detach_global_for_local=detach_global_for_local,
        )
    elif scoring_mode == "label":
        raise ValueError(
            "choice_scoring_mode=label requires every choice label to tokenize as one unique token."
        )
    return _sequence_choice_ce_loss(
        llm=llm,
        adapter=adapter,
        tokenizer=tokenizer,
        records=records,
        latent_map=latent_map,
        device=device,
        args=args,
        soft_prompt_mode=soft_prompt_mode,
        precomputed_question_context=precomputed_question_context,
        precomputed_soft_embeds=precomputed_soft_embeds,
        precomputed_soft_attention_mask=precomputed_soft_attention_mask,
        detach_global_for_local=detach_global_for_local,
    )


def matched_coordinate_group_loss(
    records: Sequence[Mapping[str, Any]],
    candidate_log_probs: Sequence[torch.Tensor],
    margin: float,
    task_weights: Mapping[str, float] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    if len(candidate_log_probs) != len(records) or not records:
        raise ValueError("Matched-coordinate loss requires one candidate distribution per record.")
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        spec = record.get("matched_group")
        if not isinstance(spec, Mapping):
            continue
        group_id = str(spec.get("margin_group_id") or "")
        if group_id:
            grouped[group_id].append(index)
    terms: list[torch.Tensor] = []
    gaps: list[torch.Tensor] = []
    group_exact = 0
    eligible_records = 0
    for group_id, indices in grouped.items():
        members = sorted(
            indices, key=lambda index: int(records[index]["matched_group"].get("margin_member_index", -1))
        )
        specs = [records[index]["matched_group"] for index in members]
        declared_sizes = {int(spec.get("margin_group_size", 0)) for spec in specs}
        observed_members = [int(spec.get("margin_member_index", -1)) for spec in specs]
        if declared_sizes != {len(members)} or observed_members != list(range(len(members))):
            raise ValueError(
                f"Margin group {group_id} is incomplete: sizes={declared_sizes}, members={observed_members}."
            )
        if len(members) < 2:
            raise ValueError(f"Margin group {group_id} must contain at least two records.")
        states = {str(records[index].get("state_ref", "")) for index in members}
        tasks = {str(records[index].get("task_type", "")) for index in members}
        identities = {
            json.dumps(latent_identity_from_record(records[index]), sort_keys=True, separators=(",", ":"))
            for index in members
        }
        choices = [tuple((str(value) for value in records[index].get("choices", ()))) for index in members]
        option_hashes = {
            str(records[index]["matched_group"].get("option_set_sha256", "")) for index in members
        }
        coordinate_sets = {
            str(records[index]["matched_group"].get("coordinate_set_id", "")) for index in members
        }
        margin_kinds = {str(records[index]["matched_group"].get("margin_kind", "")) for index in members}
        if (
            len(states) != 1
            or len(tasks) != 1
            or len(identities) != 1
            or (len(set(choices)) != 1)
            or (len(option_hashes) != 1)
            or ("" in option_hashes)
            or (len(coordinate_sets) != 1)
            or ("" in coordinate_sets)
            or (len(margin_kinds) != 1)
        ):
            raise ValueError(
                f"Margin group {group_id} must share state, latent, task, choices, coordinate set, margin kind, and option-set identity."
            )
        margin_kind = next(iter(margin_kinds))
        expected_size = 3 if margin_kind == "coordinate_choice" else 2 if margin_kind == "role_swap" else 0
        if len(members) != expected_size:
            raise ValueError(
                f"Margin group {group_id} kind={margin_kind!r} requires size {expected_size}, got {len(members)}."
            )
        labels = choices[0]
        answers = [str(records[index].get("answer", "")) for index in members]
        if len(set(answers)) != len(answers) or any((answer not in labels for answer in answers)):
            raise ValueError(f"Margin group {group_id} requires distinct valid answers.")
        group_correct = True
        for owner in members:
            owner_probs = candidate_log_probs[owner]
            if int(owner_probs.numel()) != len(labels):
                raise ValueError(f"Margin group {group_id} candidate width does not match its choices.")
            answer_index = labels.index(str(records[owner]["answer"]))
            owner_gaps: list[torch.Tensor] = []
            for counterfactual in members:
                if counterfactual == owner:
                    continue
                other_probs = candidate_log_probs[counterfactual]
                gap = owner_probs[answer_index] - other_probs[answer_index]
                gaps.append(gap)
                owner_gaps.append(gap)
            owner_term = torch.stack([F.relu(float(margin) - gap) for gap in owner_gaps]).mean()
            if task_weights:
                owner_task = str(records[owner].get("task_type", "unknown"))
                if owner_task not in task_weights:
                    raise ValueError(f"No matched-group task weight was configured for {owner_task!r}.")
                owner_term = owner_term * float(task_weights[owner_task])
            terms.append(owner_term)
            group_correct = group_correct and int(torch.argmax(owner_probs.detach()).item()) == int(
                answer_index
            )
        eligible_records += len(members)
        group_exact += int(group_correct)
    reference = candidate_log_probs[0]
    loss = torch.stack(terms).sum() / float(len(records)) if terms else reference.new_zeros(())
    detached_gaps = torch.stack([gap.detach().float() for gap in gaps]) if gaps else None
    return (
        loss,
        {
            "matched_group_count": float(len(grouped)),
            "matched_group_records": float(eligible_records),
            "matched_group_pairs": float(len(gaps)),
            "matched_group_gap_mean": (
                float(detached_gaps.mean().cpu().item()) if detached_gaps is not None else 0.0
            ),
            "matched_group_satisfaction": (
                float((detached_gaps >= float(margin)).float().mean().cpu().item())
                if detached_gaps is not None
                else 0.0
            ),
            "matched_group_exact_accuracy": group_exact / max(1, len(grouped)),
        },
    )


def training_loss(llm, adapter, tokenizer, dataset, batch, device, args, **unused):
    """Optimize answer CE, candidate likelihood and field-prefix ranking."""
    records = batch["records"]
    choice_loss, ce_loss, positive_nll, _, metrics = choice_ce_loss(
        llm=llm,
        adapter=adapter,
        tokenizer=tokenizer,
        records=records,
        latent_map=batch["latent_map"],
        device=device,
        args=args,
        soft_prompt_mode="correct",
    )
    choice_loss = positive_nll.mean()
    group_loss, group_metrics = matched_coordinate_group_loss(
        records=records,
        candidate_log_probs=metrics["candidate_log_probs"],
        margin=float(args.matched_group_loss_margin),
        task_weights=None,
    )
    ranking_loss = positive_nll.new_zeros(())
    ranking_margin = 0.0
    if float(args.ranking_loss_weight) > 0:
        _, _, negative_nll, _, _ = choice_ce_loss(
            llm=llm,
            adapter=adapter,
            tokenizer=tokenizer,
            records=records,
            latent_map=batch["latent_map"],
            device=device,
            args=args,
            soft_prompt_mode="no_latent",
        )
        ranking_loss = F.relu(float(args.ranking_loss_margin) + positive_nll - negative_nll).mean()
        ranking_margin = float((negative_nll.detach() - positive_nll.detach()).mean().item())
    terms = {
        "ce_loss": ce_loss,
        "choice_ce_loss": choice_loss,
        "ranking_loss": ranking_loss,
        "matched_group_loss": group_loss,
    }
    weights = {name: float(getattr(args, name.replace("_loss", "_loss_weight"))) for name in terms}
    weighted = {name: weights[name] * value for name, value in terms.items()}
    loss = sum(weighted.values())
    result = {name: float(value.detach().item()) for name, value in terms.items()}
    result.update({f"weighted_{name}": float(value.detach().item()) for name, value in weighted.items()})
    result.update(
        loss=float(loss.detach().item()),
        ranking_margin_mean=ranking_margin,
        choice_accuracy=float(metrics["choice_accuracy"]),
        choice_01_loss=float(metrics["choice_01_loss"]),
        choice_single_token_path=float(metrics.get("choice_single_token_path", 0)),
    )
    result.update(group_metrics)
    return (loss, result)


@torch.no_grad()
def score_candidate_batch(
    llm,
    adapter: TensorPatchAlignmentAdapter,
    tokenizer,
    records: Sequence[Mapping[str, Any]],
    answers: Sequence[str],
    latent_map: torch.Tensor,
    device: torch.device,
    max_prompt_tokens: int,
    max_target_tokens: int,
    append_eos: bool,
    prompt_template: str,
    soft_prompt_mode: str,
    choice_score: str,
    local_context_layer: int = 2,
    precomputed_soft_embeds: torch.Tensor | None = None,
    precomputed_soft_attention_mask: torch.Tensor | None = None,
) -> list[float]:
    validate_prefix_mask(adapter, precomputed_soft_embeds, precomputed_soft_attention_mask)
    input_ids, text_attention_mask, text_labels = build_text_tensors(
        records=records,
        answers=answers,
        tokenizer=tokenizer,
        max_prompt_tokens=max_prompt_tokens,
        max_target_tokens=max_target_tokens,
        append_eos=append_eos,
        prompt_template=prompt_template,
    )
    input_ids = input_ids.to(device)
    text_attention_mask = text_attention_mask.to(device)
    text_labels = text_labels.to(device)
    latent_map = latent_map.to(device, non_blocking=True)
    text_embeds = llm.get_input_embeddings()(input_ids)
    prompt_mask = text_labels.eq(IGNORE_INDEX) & text_attention_mask.bool()
    soft_embeds = precomputed_soft_embeds
    if soft_embeds is None:
        soft_embeds = adapter_soft_embeds(
            adapter,
            latent_map,
            text_embeds,
            question_embeds=text_embeds,
            question_mask=prompt_mask,
            records=records,
            mode=soft_prompt_mode,
        )
    soft_embeds = soft_embeds.to(device=device, dtype=text_embeds.dtype)
    inputs_embeds = torch.cat([soft_embeds, text_embeds], dim=1)
    soft_attention = prefix_attention_mask(
        adapter,
        soft_embeds,
        mode=soft_prompt_mode,
        dtype=text_attention_mask.dtype,
        precomputed=precomputed_soft_attention_mask,
    )
    attention_mask = torch.cat([soft_attention, text_attention_mask], dim=1)
    soft_labels = torch.full(
        (input_ids.shape[0], soft_embeds.shape[1]), IGNORE_INDEX, dtype=text_labels.dtype, device=device
    )
    labels = torch.cat([soft_labels, text_labels], dim=1)
    nll, target_counts = selective_answer_nll(
        llm=llm, inputs_embeds=inputs_embeds, attention_mask=attention_mask, labels=labels
    )
    if choice_score == "mean":
        nll = nll / target_counts.clamp_min(1)
    return [float(value) for value in nll.detach().cpu()]


@torch.no_grad()
def prompt_choice_label_logits(
    llm,
    adapter: TensorPatchAlignmentAdapter,
    tokenizer,
    records: Sequence[Mapping[str, Any]],
    latent_map: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
    mode: str,
) -> torch.Tensor:
    prompts = [build_prompt(record, prompt_template=str(args.prompt_template)) for record in records]
    encoded = tokenizer(prompts, padding=True, truncation=False, return_tensors="pt", add_special_tokens=True)
    if int(encoded["input_ids"].shape[1]) > int(args.max_prompt_tokens):
        raise ValueError(
            f"A choice prompt uses {int(encoded['input_ids'].shape[1])} tokens, exceeding max_prompt_tokens={int(args.max_prompt_tokens)}."
        )
    input_ids = encoded["input_ids"].to(device)
    text_attention_mask = encoded["attention_mask"].to(device)
    text_embeds = llm.get_input_embeddings()(input_ids)
    prompt_mask = text_attention_mask.bool()
    soft_embeds = None
    if soft_embeds is None:
        soft_embeds = adapter_soft_embeds(
            adapter=adapter,
            latent_map=latent_map.to(device, non_blocking=True),
            text_embeds=text_embeds,
            question_embeds=text_embeds,
            question_mask=prompt_mask,
            records=records,
            mode=mode,
        )
    soft_embeds = soft_embeds.to(device=device, dtype=text_embeds.dtype)
    inputs_embeds = torch.cat([soft_embeds, text_embeds], dim=1)
    soft_attention = prefix_attention_mask(adapter, soft_embeds, mode=mode, dtype=text_attention_mask.dtype)
    attention_mask = torch.cat([soft_attention, text_attention_mask], dim=1)
    decoder = _decoder_for_diagnostics(llm)
    output_embeddings = llm.get_output_embeddings()
    if output_embeddings is None:
        raise ValueError("The causal LLM does not expose output embeddings for choice scoring.")
    outputs = decoder(
        inputs_embeds=inputs_embeds, attention_mask=attention_mask, use_cache=False, return_dict=True
    )
    last_indices = last_nonpadding_indices(text_attention_mask) + int(soft_embeds.shape[1])
    batch_indices = torch.arange(input_ids.shape[0], device=device)
    next_hidden = outputs.last_hidden_state[batch_indices, last_indices]
    return output_embeddings(next_hidden).float()


def collect_candidate_scores(
    llm,
    adapter: TensorPatchAlignmentAdapter,
    tokenizer,
    records: Sequence[Mapping[str, Any]],
    latent_map: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
    mode: str,
) -> list[str]:
    single_token_spec = single_token_choice_ids(records, tokenizer)
    if str(args.choice_scoring_mode) == "sequence":
        single_token_spec = None
    elif single_token_spec is None and str(args.choice_scoring_mode) == "label":
        raise ValueError(
            "choice_scoring_mode=label requires every choice label to tokenize as one unique token."
        )
    if single_token_spec is not None:
        token_ids_by_record, _target_indices = single_token_spec
        logits = prompt_choice_label_logits(
            llm=llm,
            adapter=adapter,
            tokenizer=tokenizer,
            records=records,
            latent_map=latent_map,
            device=device,
            args=args,
            mode=mode,
        )
        predictions: list[str] = []
        for row, record in enumerate(records):
            choices = record.get("choices")
            if not isinstance(choices, Sequence) or isinstance(choices, str) or (not choices):
                choices = [str(record["answer"])]
            string_choices = [str(choice) for choice in choices]
            answer = str(record["answer"])
            if answer not in string_choices:
                string_choices = [answer] + string_choices
            candidate_logits = logits[row, torch.tensor(token_ids_by_record[row], device=device)]
            predictions.append(string_choices[int(torch.argmax(candidate_logits).item())])
        return predictions
    candidate_records: list[Mapping[str, Any]] = []
    candidate_answers: list[str] = []
    candidate_latents: list[torch.Tensor] = []
    candidate_owner: list[int] = []
    choice_lists: list[list[str]] = []
    for record_index, record in enumerate(records):
        choices = record.get("choices")
        if not isinstance(choices, Sequence) or isinstance(choices, str) or (not choices):
            choices = [str(record["answer"])]
        string_choices = [str(choice) for choice in choices]
        choice_lists.append(string_choices)
        for choice in string_choices:
            candidate_records.append(record)
            candidate_answers.append(choice)
            candidate_latents.append(latent_map[record_index].detach().cpu())
            candidate_owner.append(record_index)
    base_soft_embeds = None
    base_soft_attention_mask = (
        prefix_attention_mask(adapter, base_soft_embeds, mode=mode) if base_soft_embeds is not None else None
    )
    candidate_soft_embeds = (
        [base_soft_embeds[index] for index in candidate_owner] if base_soft_embeds is not None else None
    )
    candidate_soft_attention_masks = (
        [base_soft_attention_mask[index] for index in candidate_owner]
        if base_soft_attention_mask is not None
        else None
    )
    scores_by_record: list[list[float]] = [[] for _ in records]
    batch_size = max(1, int(args.eval_choice_batch_size))
    for start in range(0, len(candidate_records), batch_size):
        end = start + batch_size
        scores = score_candidate_batch(
            llm=llm,
            adapter=adapter,
            tokenizer=tokenizer,
            records=candidate_records[start:end],
            answers=candidate_answers[start:end],
            latent_map=torch.stack(candidate_latents[start:end], dim=0),
            device=device,
            max_prompt_tokens=int(args.max_prompt_tokens),
            max_target_tokens=int(args.max_target_tokens),
            append_eos=bool(args.append_eos),
            prompt_template=str(args.prompt_template),
            soft_prompt_mode=mode,
            choice_score=str(args.choice_score),
            local_context_layer=int(args.local_context_layer),
            precomputed_soft_embeds=(
                torch.stack(candidate_soft_embeds[start:end], dim=0)
                if candidate_soft_embeds is not None
                else None
            ),
            precomputed_soft_attention_mask=(
                torch.stack(candidate_soft_attention_masks[start:end], dim=0)
                if candidate_soft_attention_masks is not None
                else None
            ),
        )
        for owner, score in zip(candidate_owner[start:end], scores):
            scores_by_record[owner].append(score)
    predictions: list[str] = []
    for choices, scores in zip(choice_lists, scores_by_record):
        best_index = min(range(len(scores)), key=lambda index: scores[index])
        predictions.append(choices[best_index])
    return predictions


def baseline_latents(mode: str, batch: Mapping[str, Any], dataset: TensorReadoutQADataset) -> torch.Tensor:
    latents = batch["latent_map"]
    if mode in {"correct", "no_latent", "shuffled_stats"}:
        return latents
    if mode == "zero_latent":
        return torch.zeros_like(latents)
    if mode == "random":
        return torch.randn_like(latents)
    if mode == "shuffled":
        return torch.stack([dataset.load_shuffled_latent(index) for index in batch["indices"]], dim=0)
    raise ValueError(f"Unsupported baseline mode: {mode}")


def records_for_baseline(
    mode: str, batch: Mapping[str, Any], dataset: TensorReadoutQADataset
) -> list[Mapping[str, Any]]:
    records = list(batch["records"])
    if mode != "shuffled_stats":
        return records
    updated: list[Mapping[str, Any]] = []
    for index, record in zip(batch["indices"], records):
        if str(record.get("task_type")) != "raw_point_value_with_stats":
            updated.append(record)
            continue
        prompt_data = record.get("prompt_data")
        shuffled = dataset.shuffled_record_for_index(index)
        shuffled_data = shuffled.get("prompt_data") if isinstance(shuffled, Mapping) else None
        if not isinstance(prompt_data, Mapping) or not isinstance(shuffled_data, Mapping):
            updated.append(record)
            continue
        digits = int(prompt_data.get("significant_digits", 6))
        patch_size = int(prompt_data.get("patch_size", 16))
        mean = float(shuffled_data.get("mean", prompt_data["mean"]))
        scale = float(
            shuffled_data.get("scale", shuffled_data.get("std", prompt_data.get("scale", prompt_data["std"])))
        )
        question = f"The tensor soft tokens encode the per-patch standardized {patch_size} by {patch_size} matrix z of {prompt_data['field']}. Recover an original value with x = mean + scale * z, where mean is {mean:.{digits}g} and scale is {scale:.{digits}g}. Which option is closest to the original value x at row {int(prompt_data['row'])}, column {int(prompt_data['col'])}? Options: {prompt_data['option_text']}."
        changed = dict(record)
        changed["question"] = question
        changed["query"] = question
        changed_prompt_data = dict(prompt_data)
        changed_prompt_data["mean"] = mean
        changed_prompt_data["scale"] = scale
        changed["prompt_data"] = changed_prompt_data
        updated.append(changed)
    return updated


def aggregate_evaluation_counts(
    *,
    total: int,
    correct: int,
    task_total: Mapping[str, int],
    task_correct: Mapping[str, int],
    field_total: Mapping[str, int],
    field_correct: Mapping[str, int],
    task_field_total: Mapping[str, int],
    task_field_correct: Mapping[str, int],
) -> tuple[
    int, int, dict[str, int], dict[str, int], dict[str, int], dict[str, int], dict[str, int], dict[str, int]
]:
    local_payload = {
        "total": int(total),
        "correct": int(correct),
        "task_total": dict(task_total),
        "task_correct": dict(task_correct),
        "field_total": dict(field_total),
        "field_correct": dict(field_correct),
        "task_field_total": dict(task_field_total),
        "task_field_correct": dict(task_field_correct),
    }
    gathered: list[Mapping[str, Any] | None]
    if distributed_is_initialized():
        gathered = [None] * distributed_world_size()
        dist.all_gather_object(gathered, local_payload)
    else:
        gathered = [local_payload]
    merged_total = 0
    merged_correct = 0
    merged_maps = {
        "task_total": defaultdict(int),
        "task_correct": defaultdict(int),
        "field_total": defaultdict(int),
        "field_correct": defaultdict(int),
        "task_field_total": defaultdict(int),
        "task_field_correct": defaultdict(int),
    }
    for payload in gathered:
        if payload is None:
            continue
        merged_total += int(payload["total"])
        merged_correct += int(payload["correct"])
        for name, target in merged_maps.items():
            values = payload.get(name, {})
            if not isinstance(values, Mapping):
                continue
            for key, value in values.items():
                target[str(key)] += int(value)
    return (
        merged_total,
        merged_correct,
        dict(merged_maps["task_total"]),
        dict(merged_maps["task_correct"]),
        dict(merged_maps["field_total"]),
        dict(merged_maps["field_correct"]),
        dict(merged_maps["task_field_total"]),
        dict(merged_maps["task_field_correct"]),
    )


@torch.no_grad()
def evaluate_choice_accuracy(
    llm,
    adapter: nn.Module,
    tokenizer,
    dataset: TensorReadoutQADataset,
    device: torch.device,
    args: argparse.Namespace,
    baseline_modes: Sequence[str],
    routing_only: bool = False,
) -> dict[str, Any]:
    adapter_was_training = bool(adapter.training)
    llm_checkpoint_training = frozen_llm_checkpoint_execution_active(llm)
    llm.eval()
    eval_sampler = (
        ExactDistributedEvalSampler(dataset, rank=distributed_rank(), num_replicas=distributed_world_size())
        if distributed_is_initialized()
        else None
    )
    loader = DataLoader(
        dataset,
        batch_size=max(1, int(args.eval_batch_size)),
        shuffle=False,
        sampler=eval_sampler,
        num_workers=int(args.num_workers),
        persistent_workers=False,
        prefetch_factor=1 if int(args.num_workers) > 0 else None,
        pin_memory=device.type == "cuda",
        collate_fn=collate_tensor_readout,
    )
    adapter.eval()
    metrics: dict[str, Any] = {}
    for mode in baseline_modes:
        total = 0
        correct = 0
        task_total: dict[str, int] = defaultdict(int)
        task_correct: dict[str, int] = defaultdict(int)
        field_total: dict[str, int] = defaultdict(int)
        field_correct: dict[str, int] = defaultdict(int)
        task_field_total: dict[str, int] = defaultdict(int)
        task_field_correct: dict[str, int] = defaultdict(int)
        for batch in tqdm(
            loader, desc=f"Eval [{mode}]", leave=False, disable=not bool(args.console_progress)
        ):
            records = records_for_baseline(mode, batch, dataset)
            latents = baseline_latents(mode, batch, dataset)
            predictions = collect_candidate_scores(
                llm=llm,
                adapter=adapter,
                tokenizer=tokenizer,
                records=records,
                latent_map=latents,
                device=device,
                args=args,
                mode="correct" if mode == "shuffled_stats" else mode,
            )
            for record, prediction in zip(records, predictions):
                answer = str(record["answer"])
                task_type = str(record.get("task_type", "unknown"))
                field = str(record.get("field") or record.get("metadata", {}).get("field") or "unknown")
                task_field = f"{task_type}/{field}"
                hit = int(prediction == answer)
                total += 1
                correct += hit
                task_total[task_type] += 1
                task_correct[task_type] += hit
                field_total[field] += 1
                field_correct[field] += hit
                task_field_total[task_field] += 1
                task_field_correct[task_field] += hit
        (
            total,
            correct,
            task_total,
            task_correct,
            field_total,
            field_correct,
            task_field_total,
            task_field_correct,
        ) = aggregate_evaluation_counts(
            total=total,
            correct=correct,
            task_total=task_total,
            task_correct=task_correct,
            field_total=field_total,
            field_correct=field_correct,
            task_field_total=task_field_total,
            task_field_correct=task_field_correct,
        )
        metrics[mode] = {
            "accuracy": correct / max(1, total),
            "correct": correct,
            "total": total,
            "by_task": {
                task: {
                    "accuracy": task_correct[task] / max(1, count),
                    "correct": task_correct[task],
                    "total": count,
                }
                for task, count in sorted(task_total.items())
            },
            "by_field": {
                field: {
                    "accuracy": field_correct[field] / max(1, count),
                    "correct": field_correct[field],
                    "total": count,
                }
                for field, count in sorted(field_total.items())
            },
            "by_task_field": {
                key: {
                    "accuracy": task_field_correct[key] / max(1, count),
                    "correct": task_field_correct[key],
                    "total": count,
                }
                for key, count in sorted(task_field_total.items())
            },
        }
    adapter.train(adapter_was_training)
    set_frozen_llm_execution_mode(llm, checkpoint_training=llm_checkpoint_training)
    return metrics


def print_evaluation_summary(stage: str, metrics: Mapping[str, Any], detail_path: str | Path) -> None:
    print(f"{stage}: detailed metrics saved to {detail_path}")
    for mode, raw_mode_metrics in metrics.items():
        if not isinstance(raw_mode_metrics, Mapping):
            continue
        accuracy = float(raw_mode_metrics.get("accuracy", 0.0))
        correct = int(raw_mode_metrics.get("correct", 0))
        total = int(raw_mode_metrics.get("total", 0))
        by_task = raw_mode_metrics.get("by_task")
        task_parts: list[str] = []
        if isinstance(by_task, Mapping):
            for task, raw_task_metrics in sorted(by_task.items()):
                if isinstance(raw_task_metrics, Mapping):
                    task_parts.append(f"{task}={float(raw_task_metrics.get('accuracy', 0.0)):.3f}")
        task_suffix = f" tasks[{', '.join(task_parts)}]" if task_parts else ""
        print(f"  {mode}: accuracy={accuracy:.4f} ({correct}/{total}){task_suffix}")


def _decoder_for_diagnostics(llm) -> nn.Module:
    get_decoder = getattr(llm, "get_decoder", None)
    decoder = get_decoder() if callable(get_decoder) else None
    if decoder is None or decoder is llm:
        prefix = str(getattr(llm, "base_model_prefix", ""))
        decoder = getattr(llm, prefix, None) if prefix else None
    if decoder is None or decoder is llm:
        raise ValueError("The causal LLM does not expose decoder hidden states for diagnostics.")
    return decoder


def save_adapter_checkpoint(
    path: str | Path,
    adapter: nn.Module,
    args: argparse.Namespace,
    latent_shape: Sequence[int],
    llm_hidden_size: int,
    latent_contract: Mapping[str, Any],
    metrics: Mapping[str, Any] | None = None,
) -> None:
    payload = {
        "checkpoint_type": "tensor_llm_adapter",
        "checkpoint_version": 2,
        "adapter_state_dict": adapter.state_dict(),
        "args": redacted_args(args),
        "latent_shape_chw": list((int(dim) for dim in latent_shape)),
        "llm_hidden_size": int(llm_hidden_size),
        "latent_contract": dict(latent_contract),
        "lineage": {
            "stage2_warm_start_sha256": getattr(args, "stage2_warm_start_sha256", None),
            "stage2b_resume_sha256": getattr(args, "stage2b_resume_sha256", None),
        },
        "metrics": dict(metrics or {}),
    }
    atomic_torch_save(path, payload)


def normalized_latent_contract_identity(contract: Mapping[str, Any]) -> dict[str, Any]:
    """Return the immutable latent identity without host-specific path aliases."""
    identity = copy.deepcopy(dict(contract))
    checkpoint_path = str(identity.pop("alignment_checkpoint", "")).strip()
    if not checkpoint_path:
        raise ValueError("Latent contract is missing alignment_checkpoint provenance.")
    checkpoint_sha = str(identity.get("alignment_checkpoint_sha256", "")).lower()
    if len(checkpoint_sha) != 64 or any(
        (character not in "0123456789abcdef" for character in checkpoint_sha)
    ):
        raise ValueError("Latent contract has an invalid alignment_checkpoint_sha256.")
    identity["alignment_checkpoint_sha256"] = checkpoint_sha
    normalization = identity.get("encoder_input_normalization")
    if isinstance(normalization, Mapping):
        identity["encoder_input_normalization"] = canonical_normalization(normalization)
    latent_shape = identity.get("latent_shape")
    if isinstance(latent_shape, Sequence) and (not isinstance(latent_shape, (str, bytes))):
        identity["latent_shape"] = [int(value) for value in latent_shape]
    return identity


def validate_latent_contract_compatibility(
    observed_contract: Mapping[str, Any], expected_contract: Mapping[str, Any]
) -> None:
    observed_identity = normalized_latent_contract_identity(observed_contract)
    expected_identity = normalized_latent_contract_identity(expected_contract)
    missing = object()
    differing_keys = sorted(
        (
            key
            for key in set(observed_identity) | set(expected_identity)
            if observed_identity.get(key, missing) != expected_identity.get(key, missing)
        )
    )
    if differing_keys:

        def display(mapping: Mapping[str, Any], key: str) -> Any:
            return mapping[key] if key in mapping else "<missing>"

        differences = "; ".join(
            (
                f"{key}: checkpoint={display(observed_identity, key)!r}, active={display(expected_identity, key)!r}"
                for key in differing_keys
            )
        )
        raise ValueError(
            f"Stage-2 adapter checkpoint was trained against a different latent/Stage-1 contract; differing_keys={differing_keys}; {differences}."
        )


def validate_adapter_checkpoint_payload(
    checkpoint: Any,
    *,
    expected_latent_shape: Sequence[int],
    expected_llm_hidden_size: int,
    expected_architecture: str,
    expected_latent_contract: Mapping[str, Any],
    expected_latent_channel_policy: str = "all",
) -> Mapping[str, torch.Tensor]:
    """Validate that a saved Stage-2 checkpoint is standalone and belongs to this run."""
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Stage-2 adapter checkpoint must contain a mapping payload.")
    if str(checkpoint.get("checkpoint_type", "")) != "tensor_llm_adapter":
        raise ValueError("Stage-2 adapter checkpoint has an invalid checkpoint_type.")
    try:
        checkpoint_version = int(checkpoint.get("checkpoint_version", 0))
    except (TypeError, ValueError) as exc:
        raise ValueError("Stage-2 adapter checkpoint_version must be an integer.") from exc
    if checkpoint_version < 2:
        raise ValueError("Stage-2 adapter checkpoint lacks the version-2 latent provenance envelope.")
    state_dict = checkpoint.get("adapter_state_dict")
    checkpoint_args = checkpoint.get("args")
    if not isinstance(state_dict, Mapping) or not state_dict:
        raise ValueError("Stage-2 adapter checkpoint has no adapter_state_dict.")
    if not isinstance(checkpoint_args, Mapping):
        raise ValueError("Stage-2 adapter checkpoint has no args mapping.")
    non_tensor_keys = [str(key) for key, value in state_dict.items() if not torch.is_tensor(value)]
    if non_tensor_keys:
        raise ValueError(f"Stage-2 adapter state_dict contains non-tensor values: {non_tensor_keys[:8]}.")
    non_finite_keys = [
        str(key)
        for key, value in state_dict.items()
        if value.is_floating_point() and (not bool(torch.isfinite(value).all()))
    ]
    if non_finite_keys:
        raise FloatingPointError(
            f"Stage-2 adapter checkpoint contains NaN or infinity: {non_finite_keys[:8]}."
        )
    observed_shape = checkpoint.get("latent_shape_chw")
    if not isinstance(observed_shape, Sequence) or isinstance(observed_shape, (str, bytes)):
        raise ValueError("Stage-2 adapter checkpoint has no valid latent_shape_chw.")
    observed_shape_values = tuple((int(value) for value in observed_shape))
    expected_shape_values = tuple((int(value) for value in expected_latent_shape))
    if observed_shape_values != expected_shape_values:
        raise ValueError(
            f"Stage-2 adapter checkpoint latent shape mismatch: observed={observed_shape_values}, expected={expected_shape_values}."
        )
    if int(checkpoint.get("llm_hidden_size", -1)) != int(expected_llm_hidden_size):
        raise ValueError("Stage-2 adapter checkpoint LLM hidden width does not match the active model.")
    observed_architecture = str(checkpoint_args.get("adapter_architecture", ""))
    if observed_architecture != str(expected_architecture):
        raise ValueError(
            f"Stage-2 adapter checkpoint architecture mismatch: observed={observed_architecture!r}, expected={str(expected_architecture)!r}."
        )
    observed_latent_channel_policy = str(checkpoint_args.get("latent_channel_policy", "all"))
    if observed_latent_channel_policy != str(expected_latent_channel_policy):
        raise ValueError(
            f"Stage-2 adapter checkpoint latent channel policy mismatch: observed={observed_latent_channel_policy!r}, expected={str(expected_latent_channel_policy)!r}."
        )
    observed_contract = checkpoint.get("latent_contract")
    if not isinstance(observed_contract, Mapping):
        raise ValueError("Stage-2 adapter checkpoint is missing latent_contract provenance.")
    validate_latent_contract_compatibility(observed_contract, expected_latent_contract)
    return state_dict


def redacted_args(args: argparse.Namespace) -> dict[str, Any]:
    payload = dict(vars(args))
    if payload.get("wandb_api_key"):
        payload["wandb_api_key"] = "***REDACTED***"
    return payload


def redacted_config_snapshot(config: Mapping[str, Any]) -> dict[str, Any]:
    payload = json.loads(json.dumps(dict(config)))
    wandb_config = payload.get("wandb")
    if isinstance(wandb_config, dict) and wandb_config.get("api_key"):
        wandb_config["api_key"] = "***REDACTED***"
    return payload


def adapter_from_checkpoint(checkpoint, latent_shape, llm_hidden_size):
    """Restore the grid-aligned spatial prefix used for MCQ initialization."""
    args, state = (checkpoint["args"], checkpoint["adapter_state_dict"])
    adapter = TensorPatchAlignmentAdapter(
        latent_channels=int(latent_shape[0]),
        latent_grid=tuple(latent_shape[-2:]),
        adapter_dim=int(args.get("adapter_dim", 512)),
        projection_dim=llm_hidden_size,
        dropout=float(args.get("dropout", 0)),
        adapter_type="spatial_transformer",
        query_tokens=int(latent_shape[-2]) * int(latent_shape[-1]),
        adapter_layers=int(args.get("adapter_layers", 2)),
        adapter_heads=int(args.get("adapter_heads", 8)),
        soft_prompt_scale=float(args.get("soft_prompt_scale", 0.05)),
    )
    adapter.load_state_dict(state, strict=True)
    return adapter


def flatten_numeric_metrics(prefix: str, metrics: Mapping[str, Any]) -> dict[str, float]:
    flattened: dict[str, float] = {}
    for key, value in metrics.items():
        metric_key = f"{prefix}/{key}"
        if isinstance(value, Mapping):
            flattened.update(flatten_numeric_metrics(metric_key, value))
        elif isinstance(value, bool):
            continue
        elif isinstance(value, (int, float)) and math.isfinite(float(value)):
            flattened[metric_key] = float(value)
    return flattened


def add_accuracy_deltas(prefix: str, metrics: Mapping[str, Any], payload: dict[str, float]) -> None:
    correct = metrics.get("correct")
    if not isinstance(correct, Mapping) or not isinstance(correct.get("accuracy"), (int, float)):
        return
    correct_accuracy = float(correct["accuracy"])
    for baseline in (
        "global_only",
        "zero_local",
        "local_only",
        "no_latent",
        "zero_latent",
        "shuffled",
        "shuffled_stats",
        "random",
    ):
        baseline_metrics = metrics.get(baseline)
        if isinstance(baseline_metrics, Mapping) and isinstance(
            baseline_metrics.get("accuracy"), (int, float)
        ):
            payload[f"{prefix}/correct_minus_{baseline}_accuracy"] = correct_accuracy - float(
                baseline_metrics["accuracy"]
            )


def compact_accuracy_metrics(prefix: str, metrics: Mapping[str, Any]) -> dict[str, float]:
    """Keep W&B readable while detailed field/task matrices remain in local JSON files."""
    payload: dict[str, float] = {}
    for mode, raw_metrics in metrics.items():
        if not isinstance(raw_metrics, Mapping):
            continue
        accuracy = raw_metrics.get("accuracy")
        if isinstance(accuracy, (int, float)):
            payload[f"{prefix}/{mode}/accuracy"] = float(accuracy)
        by_task = raw_metrics.get("by_task")
        if mode == "correct" and isinstance(by_task, Mapping):
            for task, task_metrics in by_task.items():
                if isinstance(task_metrics, Mapping) and isinstance(
                    task_metrics.get("accuracy"), (int, float)
                ):
                    payload[f"{prefix}/task/{task}/accuracy"] = float(task_metrics["accuracy"])
    correct = metrics.get("correct")
    shuffled = metrics.get("shuffled")
    if isinstance(correct, Mapping) and isinstance(correct.get("routing"), Mapping):
        for key, value in correct["routing"].items():
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                payload[f"{prefix}/routing/{key}"] = float(value)
    if isinstance(correct, Mapping) and isinstance(shuffled, Mapping):
        correct_tasks = correct.get("by_task")
        shuffled_tasks = shuffled.get("by_task")
        if isinstance(correct_tasks, Mapping) and isinstance(shuffled_tasks, Mapping):
            for task, correct_task in correct_tasks.items():
                shuffled_task = shuffled_tasks.get(task)
                if (
                    isinstance(correct_task, Mapping)
                    and isinstance(shuffled_task, Mapping)
                    and isinstance(correct_task.get("accuracy"), (int, float))
                    and isinstance(shuffled_task.get("accuracy"), (int, float))
                ):
                    payload[f"{prefix}/task/{task}/latent_gain"] = float(correct_task["accuracy"]) - float(
                        shuffled_task["accuracy"]
                    )
    if isinstance(correct, Mapping) and isinstance(correct.get("by_task"), Mapping):
        correct_tasks = correct["by_task"]
        for baseline in ("zero_local", "global_only", "shuffled"):
            baseline_metrics = metrics.get(baseline)
            baseline_tasks = (
                baseline_metrics.get("by_task") if isinstance(baseline_metrics, Mapping) else None
            )
            if not isinstance(baseline_tasks, Mapping):
                continue
            for task, correct_task in correct_tasks.items():
                baseline_task = baseline_tasks.get(task)
                if (
                    isinstance(correct_task, Mapping)
                    and isinstance(baseline_task, Mapping)
                    and isinstance(correct_task.get("accuracy"), (int, float))
                    and isinstance(baseline_task.get("accuracy"), (int, float))
                ):
                    payload[f"{prefix}/task/{task}/correct_minus_{baseline}_accuracy"] = float(
                        correct_task["accuracy"]
                    ) - float(baseline_task["accuracy"])
    add_accuracy_deltas(prefix, metrics, payload)
    return payload


def macro_latent_gain(metrics: Mapping[str, Any], baseline: str = "shuffled") -> float:
    correct = metrics.get("correct")
    baseline_metrics = metrics.get(baseline)
    if not isinstance(correct, Mapping) or not isinstance(baseline_metrics, Mapping):
        return -math.inf
    correct_by_task = correct.get("by_task")
    baseline_by_task = baseline_metrics.get("by_task")
    if not isinstance(correct_by_task, Mapping) or not isinstance(baseline_by_task, Mapping):
        return -math.inf
    gains: list[float] = []
    for task, task_metrics in correct_by_task.items():
        baseline_task_metrics = baseline_by_task.get(task)
        if not isinstance(task_metrics, Mapping) or not isinstance(baseline_task_metrics, Mapping):
            continue
        correct_accuracy = task_metrics.get("accuracy")
        baseline_accuracy = baseline_task_metrics.get("accuracy")
        if isinstance(correct_accuracy, (int, float)) and isinstance(baseline_accuracy, (int, float)):
            gains.append(float(correct_accuracy) - float(baseline_accuracy))
    return sum(gains) / len(gains) if gains else -math.inf


def resolve_test_evaluation_policy(*, requested, **unused):
    """Evaluate the selected checkpoint when test evaluation is requested."""
    return (True, None) if requested else (False, "evaluate_test_disabled")


def checkpoint_score(metrics, metric_name, reference_metrics=None):
    """Select a prefix initializer using its configured validation metric."""
    if metric_name == "macro_latent_gain":
        return macro_latent_gain(metrics)
    if metric_name == "correct_accuracy":
        return float(metrics["correct"]["accuracy"])
    raise ValueError(f"Unknown checkpoint metric: {metric_name}")


def build_wandb_config(args: argparse.Namespace, summary: Mapping[str, Any] | None = None) -> dict[str, Any]:
    raw_summary = dict(summary or {})
    compact_summary = {
        key: raw_summary[key]
        for key in (
            "device",
            "distributed",
            "model_dtype",
            "train_records",
            "val_records",
            "test_records",
            "adapter_initialization",
            "adapter_parameters_total",
            "trainable_adapter_parameters",
            "frozen_llm_parameters",
            "total_optimizer_updates",
            "checkpoint_updates",
            "checkpoint_fractions",
            "task_loss_weights",
        )
        if key in raw_summary
    }
    return {
        "experiment": {"name": str(args.run_name)},
        "data": {
            "qa_dir": str(args.qa_dir),
            "latent_dir": str(args.latent_dir),
            "train_split": str(args.train_split),
            "val_split": str(args.val_split),
            "test_split": str(args.test_split),
            "max_train_records": args.max_train_records,
            "max_val_records": args.max_val_records,
            "max_test_records": args.max_test_records,
            "record_subset_mode": str(args.record_subset_mode),
            "initial_eval_records": int(args.initial_eval_records),
            "require_disjoint_splits": bool(args.require_disjoint_splits),
            "require_untruncated_prompts": bool(args.require_untruncated_prompts),
            "shuffle_seed": int(args.shuffle_seed),
        },
        "model": {
            "name_or_path": str(args.model_name_or_path),
            "torch_dtype": str(args.torch_dtype),
            "trust_remote_code": bool(args.trust_remote_code),
        },
        "adapter": {
            "architecture": "alignment_adapter",
            "init_checkpoint": args.adapter_init_checkpoint,
            "soft_prompt_tokens": int(args.soft_prompt_tokens),
            "adapter_dim": int(args.adapter_dim),
            "adapter_layers": int(args.adapter_layers),
            "adapter_heads": int(args.adapter_heads),
            "dropout": float(args.dropout),
            "latent_pos_encoding": str(args.latent_pos_encoding),
            "question_conditioning": False,
            "question_condition_gate_init": float(args.question_condition_gate_init),
            "structured_query_conditioning": False,
            "local_context_layer": int(args.local_context_layer),
            "freeze_conditioned_backbone": bool(args.freeze_conditioned_backbone),
            "freeze_global_adapter": bool(args.freeze_global_adapter),
            "global_unfreeze_epoch": int(args.global_unfreeze_epoch),
            "global_dropout": float(getattr(args, "global_dropout", args.dropout)),
            "global_soft_prompt_scale": float(
                getattr(args, "global_soft_prompt_scale", args.soft_prompt_scale)
            ),
            "soft_prompt_scale": float(args.soft_prompt_scale),
        },
        "llm_training": {
            "prompt_template": str(args.prompt_template),
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "eval_batch_size": int(args.eval_batch_size),
            "eval_choice_batch_size": int(args.eval_choice_batch_size),
            "gradient_accumulation_steps": int(args.gradient_accumulation_steps),
            "lr": float(args.lr),
            "lr_scheduler": str(args.lr_scheduler),
            "warmup_ratio": float(args.warmup_ratio),
            "min_lr_ratio": float(args.min_lr_ratio),
            "weight_decay": float(args.weight_decay),
            "grad_clip_norm": float(args.grad_clip_norm),
            "ce_loss_weight": float(args.ce_loss_weight),
            "choice_ce_loss_weight": float(args.choice_ce_loss_weight),
            "ranking_loss_weight": float(args.ranking_loss_weight),
            "ranking_loss_margin": float(args.ranking_loss_margin),
            "ranking_loss_negative": str(args.ranking_loss_negative),
            "matched_group_loss_weight": float(args.matched_group_loss_weight),
            "matched_group_loss_margin": float(args.matched_group_loss_margin),
            "max_prompt_tokens": int(args.max_prompt_tokens),
            "max_target_tokens": int(args.max_target_tokens),
            "append_eos": bool(args.append_eos),
            "checkpoint_metric": str(args.checkpoint_metric),
            "eval_baselines": parse_csv(args.eval_baselines),
            "final_eval_baselines": parse_csv(args.final_eval_baselines),
            "choice_score": str(args.choice_score),
            "log_interval": int(args.log_interval),
            "console_progress": bool(args.console_progress),
            "save_step_metrics": bool(args.save_step_metrics),
            "checkpoint_updates": parse_csv(args.checkpoint_updates),
            "checkpoint_fractions": parse_csv(args.checkpoint_fractions),
            "checkpoint_screening_records": int(args.checkpoint_screening_records),
            "checkpoint_full_eval_top_k": int(args.checkpoint_full_eval_top_k),
            "task_loss_weights": dict(getattr(args, "task_loss_weights", {})),
            "evaluate_test": bool(args.evaluate_test),
            "group_questions_by_state": bool(args.group_questions_by_state),
            "questions_per_state_group": int(args.questions_per_state_group),
        },
        "run_summary": compact_summary,
        "wandb": {
            "enabled": bool(args.wandb_enabled),
            "api_key": args.wandb_api_key,
            "project": str(args.wandb_project),
            "entity": args.wandb_entity,
            "group": args.wandb_group,
            "tags": parse_csv(args.wandb_tags),
            "mode": str(args.wandb_mode),
            "log_model": bool(args.wandb_log_model),
            "detailed_metrics": bool(args.wandb_detailed_metrics),
        },
    }


def log_adapter_artifact(wandb_logger: WandbLogger, path: Path, name: str) -> None:
    if wandb_logger.run is None or wandb_logger._wandb is None or (not path.exists()):
        return
    artifact = wandb_logger._wandb.Artifact(name=name, type="adapter-checkpoint")
    artifact.add_file(str(path))
    wandb_logger.run.log_artifact(artifact)


def log_wandb_on_rank_zero(
    wandb_logger: WandbLogger, payload: Mapping[str, Any], step: int, stage: str
) -> None:
    """Log once while propagating a rank-0 W&B failure to every worker."""
    run_on_rank_zero_and_broadcast(lambda: wandb_logger.log(dict(payload), step=int(step)), stage)


def main() -> None:
    global _ACTIVE_RUN_LIFECYCLE
    args = parse_args()
    validate_stage2_warm_start_file(args)
    apply_runtime_environment(args)
    device = initialize_distributed_device(str(args.device), float(args.distributed_timeout_seconds))
    seed_everything(int(args.seed))
    run_dir = build_distributed_run_dir(args.output_root, args.run_name)
    lifecycle: RunLifecycle | None = None

    def initialize_lifecycle() -> dict[str, str]:
        nonlocal lifecycle
        lifecycle = RunLifecycle(run_dir)
        return {"started_at": lifecycle.started_at}

    lifecycle_metadata = run_on_rank_zero_and_broadcast(initialize_lifecycle, "run lifecycle initialization")
    _ACTIVE_RUN_LIFECYCLE = lifecycle

    def write_startup_snapshots() -> None:
        atomic_dump_json(run_dir / "args_requested.json", redacted_args(args))
        if args.config:
            atomic_dump_json(
                run_dir / "config_snapshot.json", redacted_config_snapshot(load_yaml_mapping(args.config))
            )

    run_on_rank_zero_and_broadcast(write_startup_snapshots, "startup snapshot write")
    if is_main_process():
        print(f"run={run_dir.name} started_at={lifecycle_metadata['started_at']} startup=metadata_audit")
    qa_metadata_audit = run_on_rank_zero_and_broadcast(lambda: audit_qa_metadata(args), "QA metadata audit")
    raw_latent_contract = qa_metadata_audit.get("latent_contract")
    latent_contract = dict(raw_latent_contract) if isinstance(raw_latent_contract, Mapping) else None
    run_on_rank_zero_and_broadcast(
        lambda: atomic_dump_json(run_dir / "qa_metadata_audit.json", qa_metadata_audit),
        "QA metadata audit write",
    )
    if is_main_process():
        print("startup=dataset_index")
    train_dataset = TensorReadoutQADataset(
        qa_path(args.qa_dir, args.train_split),
        latent_dir=args.latent_dir,
        max_records=args.max_train_records,
        subset_mode=str(args.record_subset_mode),
        subset_seed=int(args.shuffle_seed),
        prefer_record_latent_ref=bool(args.prefer_record_latent_ref),
        shuffle_seed=int(args.shuffle_seed),
        latent_cache_size=int(args.latent_cache_size),
        latent_contract=latent_contract,
        latent_channel_policy=str(args.latent_channel_policy),
    )
    args.task_loss_weights = {}
    val_dataset = TensorReadoutQADataset(
        qa_path(args.qa_dir, args.val_split),
        latent_dir=args.latent_dir,
        max_records=args.max_val_records,
        subset_mode=str(args.record_subset_mode),
        subset_seed=int(args.shuffle_seed) + 1,
        prefer_record_latent_ref=bool(args.prefer_record_latent_ref),
        shuffle_seed=int(args.shuffle_seed),
        latent_cache_size=int(args.latent_cache_size),
        latent_contract=latent_contract,
        latent_channel_policy=str(args.latent_channel_policy),
    )
    test_dataset = TensorReadoutQADataset(
        qa_path(args.qa_dir, args.test_split),
        latent_dir=args.latent_dir,
        max_records=args.max_test_records,
        subset_mode=str(args.record_subset_mode),
        subset_seed=int(args.shuffle_seed) + 2,
        prefer_record_latent_ref=bool(args.prefer_record_latent_ref),
        shuffle_seed=int(args.shuffle_seed),
        latent_cache_size=int(args.latent_cache_size),
        latent_contract=latent_contract,
        latent_channel_policy=str(args.latent_channel_policy),
    )
    first_latent = train_dataset[0]["latent_map"]
    latent_shape = tuple((int(dim) for dim in first_latent.shape))
    latent_channels = int(latent_shape[0])
    datasets = {"train": train_dataset, "val": val_dataset, "test": test_dataset}
    if is_main_process():
        print(
            f"startup=data_audit train/val/test={len(train_dataset)}/{len(val_dataset)}/{len(test_dataset)}"
        )
    data_audit = run_on_rank_zero_and_broadcast(
        lambda: audit_qa_datasets(
            datasets,
            require_disjoint_splits=bool(args.require_disjoint_splits),
            require_complete_split_coverage=not any(
                (
                    value is not None
                    for value in (args.max_train_records, args.max_val_records, args.max_test_records)
                )
            ),
        ),
        "QA dataset audit",
    )
    run_on_rank_zero_and_broadcast(
        lambda: atomic_dump_json(run_dir / "data_audit.json", data_audit), "QA dataset audit write"
    )
    if is_main_process():
        print("startup=tokenizer_and_prompt_audit")
    tokenizer = load_tokenizer(args)
    prompt_audit = run_on_rank_zero_and_broadcast(
        lambda: audit_prompt_tokenization(
            datasets=datasets,
            tokenizer=tokenizer,
            max_prompt_tokens=int(args.max_prompt_tokens),
            prompt_template=str(args.prompt_template),
            audit_local_conditioning_prompt=False,
        ),
        "prompt tokenization audit",
    )
    choice_tokenization_audit = run_on_rank_zero_and_broadcast(
        lambda: audit_choice_tokenization(datasets, tokenizer), "choice tokenization audit"
    )
    choice_tokenization_audit = dict(choice_tokenization_audit)
    configured_choice_mode = str(args.choice_scoring_mode)
    choice_tokenization_audit["configured_mode"] = configured_choice_mode
    choice_tokenization_audit["effective_training_path"] = (
        "sequence_likelihood"
        if configured_choice_mode == "sequence"
        else str(choice_tokenization_audit["training_path"])
    )
    choice_tokenization_audit["effective_evaluation_path"] = (
        "sequence_likelihood"
        if configured_choice_mode == "sequence"
        else str(choice_tokenization_audit["evaluation_path"])
    )

    def write_prompt_audits() -> None:
        atomic_dump_json(run_dir / "prompt_audit.json", prompt_audit)
        atomic_dump_json(run_dir / "choice_tokenization_audit.json", choice_tokenization_audit)

    run_on_rank_zero_and_broadcast(write_prompt_audits, "prompt audit write")
    if configured_choice_mode == "label" and (not bool(choice_tokenization_audit["all_labels_single_token"])):
        raise ValueError(
            "choice_scoring_mode=label requires all labels to tokenize as one unique token; see choice_tokenization_audit.json."
        )
    if bool(args.require_untruncated_prompts) and (not bool(prompt_audit["all_prompts_fit"])):
        raise ValueError(
            f"Prompt audit found an active prompt path longer than max_prompt_tokens={int(args.max_prompt_tokens)}. Increase the limit so formal runs do not silently remove natural-language instructions. See prompt_audit.json."
        )
    pre_load_memory = gather_cuda_memory(device)
    pre_load_host_memory = gather_host_memory(device)
    if is_main_process():
        memory_suffix = ""
        if pre_load_memory:
            memory_suffix = " gpu_memory=" + ",".join(
                (
                    f"r{int(item['rank'])}:{item['free_gib']:.2f}/{item['total_gib']:.2f}GiB"
                    for item in pre_load_memory
                )
            )
            if any((item["free_gib"] < 0.95 * item["total_gib"] for item in pre_load_memory)):
                memory_suffix += " warning=visible_gpu_not_empty"
        if pre_load_host_memory:
            memory_suffix += f" host_available={min((item['available_gib'] for item in pre_load_host_memory)):.2f}GiB host_total={min((item['total_gib'] for item in pre_load_host_memory)):.2f}GiB"
        print(
            f"startup=llm_load visible_cuda={os.environ.get('CUDA_VISIBLE_DEVICES', '<all>')}{memory_suffix}"
        )
    llm, model_dtype = load_llm_with_bounded_host_memory(args, device)
    post_load_memory = gather_cuda_memory(device)
    post_load_host_memory = enforce_host_memory_floor(
        device, float(args.min_host_memory_available_gib), "post-LLM startup"
    )
    if is_main_process() and post_load_memory:
        host_suffix = ""
        if post_load_host_memory:
            host_suffix = (
                f" host_available={min((item['available_gib'] for item in post_load_host_memory)):.2f}GiB rank_rss="
                + ",".join(
                    (
                        f"r{int(item['rank'])}:{item['process_rss_gib']:.2f}GiB"
                        for item in post_load_host_memory
                    )
                )
            )
        print(
            "startup=llm_loaded gpu_memory="
            + ",".join(
                (
                    f"r{int(item['rank'])}:allocated={item['allocated_gib']:.2f}GiB,free={item['free_gib']:.2f}/{item['total_gib']:.2f}GiB"
                    for item in post_load_memory
                )
            )
            + f" gradient_checkpointing={int(bool(args.llm_gradient_checkpointing))}"
            + host_suffix
        )
    llm_hidden_size = int(llm.get_input_embeddings().embedding_dim)
    initialization = "random"
    checkpoint_load_report: dict[str, Any] = {"mode": "random"}
    global_checkpoint_load_report: dict[str, Any] | None = None
    stage1_teacher_supervision: dict[str, Any] | None = None
    stage1_checkpoint_version = 0
    stage1_checkpoint_phase: str | None = None
    stage1_checkpoint_validation_mode: str | None = None
    parent_validation_metrics: dict[str, Any] | None = None
    checkpoint: Mapping[str, Any] | None = None
    checkpoint_args: Mapping[str, Any] = {}
    hybrid_state_dict: Mapping[str, Any] | None = None
    init_checkpoint = str(args.adapter_init_checkpoint or "").strip()
    if init_checkpoint.lower() in {"", "none", "null"}:
        init_checkpoint = ""
    if init_checkpoint:
        loaded = torch.load(Path(init_checkpoint).expanduser(), map_location="cpu", weights_only=True)
        if not isinstance(loaded, Mapping):
            raise ValueError(f"Unsupported alignment checkpoint: {args.adapter_init_checkpoint}")
        checkpoint = loaded
        checkpoint_args = loaded.get("args", {}) if isinstance(loaded.get("args"), Mapping) else {}
        if is_direct_alignment_architecture("alignment_adapter") or False:
            checkpoint_validation = validate_stage1_alignment_checkpoint_payload(loaded, path=init_checkpoint)
            if "adapter_architecture" in checkpoint_args:
                raise ValueError(
                    "Direct Stage 2 must start from a Stage-1 alignment checkpoint, not a previous downstream adapter checkpoint. Use alignment_best.pt from Stage 1."
                )
            validate_stage1_model_identity(checkpoint_args, args.model_name_or_path)
            stage1_checkpoint_phase = str(checkpoint_validation["checkpoint_phase"])
            stage1_checkpoint_validation_mode = str(checkpoint_validation["validation_mode"])
            stage1_teacher_supervision = validate_stage1_teacher_supervision(loaded)
            stage1_checkpoint_version = int(checkpoint_validation["checkpoint_version"])
    raw_checkpoint_state = checkpoint.get("adapter_state_dict") if checkpoint is not None else None
    hybrid_checkpoint = isinstance(raw_checkpoint_state, Mapping) and any(
        (str(key).startswith("global_adapter.") for key in raw_checkpoint_state)
    )
    if hybrid_checkpoint:
        global_adapter_type = str(checkpoint_args.get("global_adapter_type", "")).lower()
        if not global_adapter_type:
            global_adapter_type = (
                "qformer"
                if isinstance(raw_checkpoint_state.get("global_adapter.query_tokens"), torch.Tensor)
                else (
                    "spatial_transformer"
                    if "global_adapter.spatial_pos_encoding" in raw_checkpoint_state
                    else ""
                )
            )
        if global_adapter_type == "qformer":
            global_query = raw_checkpoint_state.get("global_adapter.query_tokens")
            if not isinstance(global_query, torch.Tensor):
                raise ValueError("Hybrid Q-Former checkpoint is missing global_adapter.query_tokens.")
            query_tokens = int(global_query.shape[1])
        elif global_adapter_type == "spatial_transformer":
            query_tokens = int(latent_shape[-2]) * int(latent_shape[-1])
        else:
            raise ValueError("Could not infer the global adapter type from the hybrid checkpoint.")
        inferred_global_layers = [
            int(str(key).split(".")[2]) + 1
            for key in raw_checkpoint_state
            if str(key).startswith("global_adapter.blocks.") and str(key).split(".")[2].isdigit()
        ]
        adapter_layers = max(inferred_global_layers or [int(args.adapter_layers)])
    else:
        global_adapter_type = str(checkpoint_args.get("adapter_type", "qformer")).lower()
        query_tokens = (
            int(latent_shape[-2]) * int(latent_shape[-1])
            if global_adapter_type == "spatial_transformer"
            else int(checkpoint_args.get("query_tokens", args.soft_prompt_tokens))
        )
        adapter_layers = int(checkpoint_args.get("adapter_layers", args.adapter_layers))
    adapter_heads = int(checkpoint_args.get("adapter_heads", args.adapter_heads))
    adapter_dim = int(checkpoint_args.get("adapter_dim", args.adapter_dim))
    checkpoint_projection_dim = int(checkpoint_args.get("projection_dim") or llm_hidden_size)
    if checkpoint_projection_dim != llm_hidden_size:
        raise ValueError(
            f"Alignment adapter soft-prompt dimension must equal the downstream LLM hidden size. Got checkpoint projection_dim={checkpoint_projection_dim}, llm_hidden_size={llm_hidden_size}."
        )
    latent_grid = tuple((int(dim) for dim in latent_shape[-2:]))
    global_dropout = float(
        checkpoint_args.get("global_dropout", checkpoint_args.get("dropout", args.dropout))
    )
    global_soft_prompt_scale = float(
        checkpoint_args.get(
            "global_soft_prompt_scale", checkpoint_args.get("soft_prompt_scale", args.soft_prompt_scale)
        )
    )
    adapter = TensorPatchAlignmentAdapter(
        latent_channels=latent_channels,
        latent_grid=latent_grid,
        adapter_dim=adapter_dim,
        projection_dim=checkpoint_projection_dim,
        dropout=global_dropout,
        adapter_type=global_adapter_type,
        query_tokens=query_tokens,
        adapter_layers=adapter_layers,
        adapter_heads=adapter_heads,
        soft_prompt_scale=global_soft_prompt_scale,
    ).to(device)
    if checkpoint is not None:
        state_dict = checkpoint.get("adapter_state_dict")
        if not isinstance(state_dict, Mapping):
            raise ValueError("Alignment checkpoint does not contain adapter_state_dict.")
        adapter.load_state_dict(state_dict, strict=True)
        global_loaded_parameter_tensors = sum(
            (1 for value in state_dict.values() if isinstance(value, torch.Tensor))
        )
        global_loaded_parameters = sum(
            (int(value.numel()) for value in state_dict.values() if isinstance(value, torch.Tensor))
        )
        if global_loaded_parameter_tensors <= 0:
            raise ValueError("The adapter checkpoint did not provide any global adapter tensors.")
        global_checkpoint_load_report = {
            "global_loaded_parameter_tensors": global_loaded_parameter_tensors,
            "global_loaded_parameters": global_loaded_parameters,
            "global_strict_load": True,
        }
        checkpoint_load_report = {
            "mode": "strict_global_checkpoint",
            "loaded_parameter_tensors": global_loaded_parameter_tensors,
            "local_loaded_parameter_tensors": 0,
            "stage1_checkpoint_version": int(stage1_checkpoint_version),
            "stage1_checkpoint_phase": stage1_checkpoint_phase,
            "stage1_checkpoint_validation_mode": stage1_checkpoint_validation_mode,
            "stage1_teacher_supervision": stage1_teacher_supervision,
            "stage1_loss_feature_transform_loaded": False,
            **global_checkpoint_load_report,
        }
        initialization = "alignment_checkpoint"
        args.adapter_init_checkpoint = init_checkpoint
    else:
        args.adapter_init_checkpoint = None
    args.soft_prompt_tokens = query_tokens
    args.adapter_layers = adapter_layers
    args.adapter_heads = adapter_heads
    args.adapter_dim = adapter_dim
    args.global_adapter_type = global_adapter_type
    args.global_dropout = global_dropout
    args.global_soft_prompt_scale = global_soft_prompt_scale
    args.question_conditioning = False
    args.structured_query_conditioning = False
    checkpoint = None
    checkpoint_args = {}
    raw_checkpoint_state = None
    state_dict = None
    if init_checkpoint:
        loaded = None
    evidence_only_boundary: dict[str, Any] | None = None
    synchronize_module_from_rank_zero(adapter)
    seed_everything(int(args.seed) + distributed_rank())
    train_epoch_sampler: Any = None
    if bool(args.group_questions_by_state):
        train_epoch_sampler = StateTaskGroupedBatchSampler(
            dataset=train_dataset,
            batch_size=int(args.batch_size),
            questions_per_group=int(args.questions_per_state_group),
            seed=int(args.shuffle_seed),
            rank=distributed_rank(),
            num_replicas=distributed_world_size(),
        )
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=train_epoch_sampler,
            num_workers=int(args.num_workers),
            persistent_workers=int(args.num_workers) > 0,
            prefetch_factor=1 if int(args.num_workers) > 0 else None,
            pin_memory=device.type == "cuda",
            collate_fn=collate_tensor_readout,
        )
    else:
        if distributed_is_initialized():
            train_epoch_sampler = DistributedSampler(
                train_dataset,
                num_replicas=distributed_world_size(),
                rank=distributed_rank(),
                shuffle=True,
                seed=int(args.shuffle_seed),
                drop_last=False,
            )
        train_loader = DataLoader(
            train_dataset,
            batch_size=max(1, int(args.batch_size)),
            shuffle=train_epoch_sampler is None,
            sampler=train_epoch_sampler,
            num_workers=int(args.num_workers),
            persistent_workers=int(args.num_workers) > 0,
            prefetch_factor=1 if int(args.num_workers) > 0 else None,
            pin_memory=device.type == "cuda",
            collate_fn=collate_tensor_readout,
        )
    optimizer = torch.optim.AdamW(
        adamw_parameter_groups(
            adapter, learning_rate=float(args.lr), weight_decay=float(args.weight_decay), name="adapter"
        )
    )
    optimizer_audit = optimizer_parameter_audit(optimizer, adapter, allow_frozen_parameters=False)
    evidence_only_optimizer_audit = None
    local_groups = None
    global_groups = None
    accumulation_steps = max(1, int(args.gradient_accumulation_steps))
    updates_per_epoch = math.ceil(len(train_loader) / accumulation_steps)
    total_optimizer_updates = max(1, updates_per_epoch * int(args.epochs))
    checkpoint_updates = [int(value) for value in parse_csv(args.checkpoint_updates)]
    checkpoint_fractions = [float(value) for value in parse_csv(args.checkpoint_fractions)]
    if checkpoint_fractions:
        checkpoint_updates = checkpoint_updates_from_fractions(total_optimizer_updates, checkpoint_fractions)
    if checkpoint_updates and max(checkpoint_updates) > total_optimizer_updates:
        raise ValueError(
            f"A requested checkpoint update exceeds the configured training budget: updates={checkpoint_updates}, total_optimizer_updates={total_optimizer_updates}."
        )
    lr_scheduler, warmup_updates = build_lr_scheduler(
        optimizer=optimizer,
        scheduler_name=str(args.lr_scheduler),
        total_updates=total_optimizer_updates,
        warmup_ratio=float(args.warmup_ratio),
        min_lr_ratio=float(args.min_lr_ratio),
    )
    baseline_modes = parse_csv(args.eval_baselines)
    if not baseline_modes:
        baseline_modes = ["correct"]
    final_baseline_modes = parse_csv(args.final_eval_baselines)
    if not final_baseline_modes:
        final_baseline_modes = list(baseline_modes)
    optimizer_lr_prefix = "adapter" if is_direct_alignment_architecture("alignment_adapter") else "local"
    summary = {
        "device": str(device),
        "distributed": {
            "enabled": distributed_is_initialized(),
            "backend": dist.get_backend() if distributed_is_initialized() else None,
            "world_size": distributed_world_size(),
            "rank": distributed_rank(),
            "local_rank": int(os.environ.get("LOCAL_RANK", "0")),
            "per_rank_batch_size": int(args.batch_size),
            "atomic_group_size": None,
            "atomic_groups_per_rank_batch": None,
            "train_choice_batch_size": int(args.train_choice_batch_size),
            "gradient_accumulation_steps": int(args.gradient_accumulation_steps),
            "effective_train_batch_size": int(args.batch_size)
            * distributed_world_size()
            * int(args.gradient_accumulation_steps),
            "gradient_sync": "manual_all_reduce_adapter_only",
            "gradient_normalization": "record_weighted_manual_ddp",
            "evaluation_sharding": "exact_nonpadding",
            "timeout_seconds": float(args.distributed_timeout_seconds),
        },
        "grouped_batch_size_epoch_zero": (
            {
                "configured_max": int(args.batch_size),
                "minimum": int(train_epoch_sampler.initial_batch_size_min),
                "maximum": int(train_epoch_sampler.initial_batch_size_max),
                "mean": float(train_epoch_sampler.initial_batch_size_mean),
                "global_batches": int(train_epoch_sampler.initial_global_batch_count),
                "ddp_padding_batches": int(train_epoch_sampler.initial_padding_batch_count),
                "ddp_padding_records": int(train_epoch_sampler.initial_padding_record_count),
            }
            if isinstance(train_epoch_sampler, StateTaskGroupedBatchSampler)
            else None
        ),
        "model_dtype": str(model_dtype).replace("torch.", ""),
        "llm_gradient_checkpointing": bool(args.llm_gradient_checkpointing),
        "llm_hidden_size": llm_hidden_size,
        "latent_shape_chw": list(latent_shape),
        "train_records": len(train_dataset),
        "val_records": len(val_dataset),
        "test_records": len(test_dataset),
        "latent_cache_size": int(args.latent_cache_size),
        "latent_channel_policy": str(args.latent_channel_policy),
        "num_workers": int(args.num_workers),
        "train_update_metrics": {
            "enabled": bool(args.save_step_metrics),
            "format": "tensor_stage2_train_update_v1",
            "path": "train_updates.jsonl" if bool(args.save_step_metrics) else None,
            "aggregation": "one globally reduced record-weighted row per optimizer update",
        },
        "host_memory": {
            "serialize_llm_loading": bool(args.serialize_llm_loading),
            "low_cpu_mem_usage": bool(args.low_cpu_mem_usage),
            "minimum_available_gib": float(args.min_host_memory_available_gib),
            "post_load_available_gib": (
                min((item["available_gib"] for item in post_load_host_memory))
                if post_load_host_memory
                else None
            ),
            "post_load_rank_rss_gib": [item["process_rss_gib"] for item in post_load_host_memory],
            "latent_cache_budget_scope": "per_rank_shared_across_workers",
        },
        "shuffle_seed": int(args.shuffle_seed),
        "record_subset_mode": str(args.record_subset_mode),
        "shuffled_baseline_policy": "same_field_task_different_sample_then_fallback",
        "ce_loss_weight": float(args.ce_loss_weight),
        "choice_ce_loss_weight": float(args.choice_ce_loss_weight),
        "ranking_loss_weight": float(args.ranking_loss_weight),
        "ranking_loss_margin": float(args.ranking_loss_margin),
        "ranking_loss_negative": str(args.ranking_loss_negative),
        "matched_group_loss_weight": float(args.matched_group_loss_weight),
        "matched_group_loss_margin": float(args.matched_group_loss_margin),
        "soft_prompt_tokens": int(args.soft_prompt_tokens),
        "adapter_layers": int(args.adapter_layers),
        "latent_pos_encoding": str(args.latent_pos_encoding),
        "question_conditioning": False,
        "question_condition_gate_init": float(args.question_condition_gate_init),
        "structured_query_conditioning": False,
        "question_input_mode": "direct_tensor_prefix_then_natural_language_prompt",
        "local_context_layer": int(args.local_context_layer),
        "soft_prompt_scale": float(args.soft_prompt_scale),
        "adapter_architecture": "alignment_adapter",
        "global_adapter_type": str(getattr(args, "global_adapter_type", "legacy")),
        "adapter_initialization": initialization,
        "adapter_init_checkpoint": (
            str(args.adapter_init_checkpoint) if args.adapter_init_checkpoint else None
        ),
        "stage2_warm_start_sha256": getattr(args, "stage2_warm_start_sha256", None),
        "stage2b_resume_sha256": getattr(args, "stage2b_resume_sha256", None),
        "freeze_conditioned_backbone": bool(args.freeze_conditioned_backbone),
        "freeze_global_adapter": bool(args.freeze_global_adapter),
        "global_unfreeze_epoch": int(args.global_unfreeze_epoch),
        "group_questions_by_state": bool(args.group_questions_by_state),
        "questions_per_state_group": int(args.questions_per_state_group),
        "lr_scheduler": str(args.lr_scheduler),
        "warmup_updates": int(warmup_updates),
        "total_optimizer_updates": int(total_optimizer_updates),
        "checkpoint_updates": list(checkpoint_updates),
        "checkpoint_fractions": list(checkpoint_fractions),
        "checkpoint_screening_records": int(args.checkpoint_screening_records),
        "checkpoint_full_eval_top_k": int(args.checkpoint_full_eval_top_k),
        "task_loss_weights": dict(getattr(args, "task_loss_weights", {})),
        "min_lr_ratio": float(args.min_lr_ratio),
        "global_dropout": float(getattr(args, "global_dropout", args.dropout)),
        "global_soft_prompt_scale": float(getattr(args, "global_soft_prompt_scale", args.soft_prompt_scale)),
        "checkpoint_metric": str(args.checkpoint_metric),
        "evaluate_test": bool(args.evaluate_test),
        "checkpoint_load_report": checkpoint_load_report,
        "optimizer_parameter_audit": optimizer_audit,
        "evidence_only_training_boundary": evidence_only_boundary,
        "evidence_only_optimizer_audit": evidence_only_optimizer_audit,
        "qa_metadata_audit": qa_metadata_audit,
        "data_audit": data_audit,
        "prompt_audit": prompt_audit,
        "choice_tokenization_audit": choice_tokenization_audit,
        "choice_scoring_mode": str(args.choice_scoring_mode),
        "adapter_parameters_total": sum((p.numel() for p in adapter.parameters())),
        "trainable_adapter_parameters": sum((p.numel() for p in adapter.parameters() if p.requires_grad)),
        "local_adapter_parameters": None,
        "global_adapter_parameters": None,
        "frozen_llm_parameters": sum((p.numel() for p in llm.parameters())),
    }

    def write_run_manifest() -> None:
        if lifecycle is None:
            raise RuntimeError("Rank 0 did not create a run lifecycle.")
        atomic_dump_json(run_dir / "args.json", redacted_args(args))
        atomic_dump_json(run_dir / "run_summary.json", summary)
        lifecycle._write("running")

    run_on_rank_zero_and_broadcast(write_run_manifest, "run manifest write")
    if is_main_process():
        if lifecycle is None:
            raise RuntimeError("Rank 0 did not create a run lifecycle.")
        print(
            f"run={run_dir.name} device={device} ranks={distributed_world_size()} train={len(train_dataset)} val={len(val_dataset)} test={len(test_dataset)} batch_per_rank={args.batch_size} trainable_parameters={summary['trainable_adapter_parameters']:,} choice_path={choice_tokenization_audit['effective_training_path']}"
        )
    wandb_config = build_wandb_config(args, summary)
    if not is_main_process():
        wandb_config["wandb"]["enabled"] = False
    wandb_logger = WandbLogger(config=wandb_config, run_dir=run_dir)
    best_val_score = -math.inf
    best_epoch = 0
    selected_checkpoint_path = run_dir / "adapter_best.pt"
    history: dict[str, Any] = {}
    global_step = 0
    screening_dataset: TensorReadoutQADataset | None = None
    screening_parent_metrics: dict[str, Any] | None = None
    try:
        initial_count = min(max(0, int(args.initial_eval_records)), len(val_dataset))
        if initial_count > 0:
            initial_dataset = TensorReadoutQADataset(
                qa_path(args.qa_dir, args.val_split),
                latent_dir=args.latent_dir,
                max_records=initial_count,
                subset_mode=str(args.record_subset_mode),
                subset_seed=int(args.shuffle_seed) + 1,
                prefer_record_latent_ref=bool(args.prefer_record_latent_ref),
                shuffle_seed=int(args.shuffle_seed),
                latent_cache_size=int(args.latent_cache_size),
                latent_contract=latent_contract,
                latent_channel_policy=str(args.latent_channel_policy),
            )
            initial_metrics = evaluate_choice_accuracy(
                llm=llm,
                adapter=adapter,
                tokenizer=tokenizer,
                dataset=initial_dataset,
                device=device,
                args=args,
                baseline_modes=baseline_modes,
            )
            history["initial_eval"] = initial_metrics
            metrics_path = run_dir / "metrics_latest.json"
            run_on_rank_zero_and_broadcast(
                lambda: atomic_dump_json(metrics_path, history), "initial evaluation metrics write"
            )
            initial_payload = (
                flatten_numeric_metrics("initial_eval", initial_metrics)
                if bool(args.wandb_detailed_metrics)
                else compact_accuracy_metrics("initial_eval", initial_metrics)
            )
            log_wandb_on_rank_zero(wandb_logger, initial_payload, step=0, stage="initial evaluation W&B log")
            if is_main_process():
                print_evaluation_summary("initial_eval", initial_metrics, metrics_path)
            distributed_barrier()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        for epoch in range(1, int(args.epochs) + 1):
            training_phase = "prefix_qa"
            if train_epoch_sampler is not None and hasattr(train_epoch_sampler, "set_epoch"):
                train_epoch_sampler.set_epoch(epoch - 1)
            adapter.train()
            running_loss = 0.0
            running_ce_loss = 0.0
            running_weighted_ce_loss = 0.0
            running_choice_ce_loss = 0.0
            running_weighted_choice_ce_loss = 0.0
            running_choice_accuracy = 0.0
            running_choice_01_loss = 0.0
            running_ranking_loss = 0.0
            running_weighted_ranking_loss = 0.0
            running_ranking_margin = 0.0
            running_matched_group_loss = 0.0
            running_weighted_matched_group_loss = 0.0
            running_matched_group_count = 0.0
            running_matched_group_exact = 0.0
            running_matched_group_pairs = 0.0
            running_matched_group_gap_sum = 0.0
            running_matched_group_satisfied = 0.0
            running_record_count = 0
            running_total_grad_norm = 0.0
            running_post_clip_grad_norm = 0.0
            running_clipped_updates = 0
            pre_clip_grad_norms: list[float] = []
            post_clip_grad_norms: list[float] = []
            optimizer_update_count = 0
            update_record_metric_names = (
                "loss",
                "ce_loss",
                "weighted_ce_loss",
                "choice_ce_loss",
                "weighted_choice_ce_loss",
                "choice_accuracy",
                "choice_01_loss",
                "ranking_loss",
                "weighted_ranking_loss",
                "ranking_margin_mean",
                "matched_group_loss",
                "weighted_matched_group_loss",
            )
            update_sums = {
                **{name: 0.0 for name in update_record_metric_names},
                "record_count": 0.0,
                "batch_count": 0.0,
                "matched_group_count": 0.0,
                "matched_group_exact": 0.0,
                "matched_group_pairs": 0.0,
                "matched_group_gap_sum": 0.0,
                "matched_group_satisfied": 0.0,
            }
            optimizer.zero_grad(set_to_none=True)
            progress = tqdm(
                train_loader,
                desc=f"Epoch {epoch:03d} [{training_phase}]",
                disable=not bool(args.console_progress) or not is_main_process(),
            )
            accumulated_local_records = 0
            for step, batch in enumerate(progress, start=1):
                batch_record_count = len(batch.get("records", ()))
                if batch_record_count <= 0:
                    raise RuntimeError(f"Training batch {step} contains no records.")
                backward_complete = False
                loss, loss_parts = training_loss(
                    llm=llm,
                    adapter=adapter,
                    tokenizer=tokenizer,
                    dataset=train_dataset,
                    batch=batch,
                    device=device,
                    args=args,
                )
                if not backward_complete:
                    (loss * float(batch_record_count)).backward()
                accumulated_local_records += int(batch_record_count)
                current_loss = float(loss_parts["loss"])
                running_loss += current_loss * batch_record_count
                running_ce_loss += float(loss_parts["ce_loss"]) * batch_record_count
                running_weighted_ce_loss += float(loss_parts["weighted_ce_loss"]) * batch_record_count
                running_choice_ce_loss += float(loss_parts["choice_ce_loss"]) * batch_record_count
                running_weighted_choice_ce_loss += (
                    float(loss_parts["weighted_choice_ce_loss"]) * batch_record_count
                )
                running_choice_accuracy += float(loss_parts["choice_accuracy"]) * batch_record_count
                running_choice_01_loss += float(loss_parts["choice_01_loss"]) * batch_record_count
                running_ranking_loss += float(loss_parts["ranking_loss"]) * batch_record_count
                running_weighted_ranking_loss += (
                    float(loss_parts["weighted_ranking_loss"]) * batch_record_count
                )
                running_ranking_margin += float(loss_parts["ranking_margin_mean"]) * batch_record_count
                running_matched_group_loss += float(loss_parts["matched_group_loss"]) * batch_record_count
                running_weighted_matched_group_loss += (
                    float(loss_parts["weighted_matched_group_loss"]) * batch_record_count
                )
                matched_groups = float(loss_parts["matched_group_count"])
                matched_pairs = float(loss_parts["matched_group_pairs"])
                running_matched_group_count += matched_groups
                running_matched_group_exact += (
                    float(loss_parts["matched_group_exact_accuracy"]) * matched_groups
                )
                running_matched_group_pairs += matched_pairs
                running_matched_group_gap_sum += float(loss_parts["matched_group_gap_mean"]) * matched_pairs
                running_matched_group_satisfied += (
                    float(loss_parts["matched_group_satisfaction"]) * matched_pairs
                )
                running_record_count += int(batch_record_count)
                for name in update_record_metric_names:
                    update_sums[name] += float(loss_parts.get(name, 0.0)) * batch_record_count
                update_sums["record_count"] += float(batch_record_count)
                update_sums["batch_count"] += 1.0
                update_sums["matched_group_count"] += matched_groups
                update_sums["matched_group_exact"] += (
                    float(loss_parts["matched_group_exact_accuracy"]) * matched_groups
                )
                update_sums["matched_group_pairs"] += matched_pairs
                update_sums["matched_group_gap_sum"] += (
                    float(loss_parts["matched_group_gap_mean"]) * matched_pairs
                )
                update_sums["matched_group_satisfied"] += (
                    float(loss_parts["matched_group_satisfaction"]) * matched_pairs
                )
                if step % accumulation_steps == 0 or step == len(train_loader):
                    update_global_record_count = average_trainable_gradients_by_record_count(
                        adapter, accumulated_local_records, device
                    )
                    assert_finite_gradients(adapter, f"epoch {epoch} step {step}")
                    total_grad_norm = gradient_l2_norm(adapter.parameters())
                    post_clip_grad_norm = total_grad_norm
                    if float(args.grad_clip_norm) > 0:
                        torch.nn.utils.clip_grad_norm_(
                            adapter.parameters(), float(args.grad_clip_norm), error_if_nonfinite=True
                        )
                        post_clip_grad_norm = gradient_l2_norm(adapter.parameters())
                    pre_clip_grad_norms.append(float(total_grad_norm))
                    post_clip_grad_norms.append(float(post_clip_grad_norm))
                    running_clipped_updates += int(
                        float(args.grad_clip_norm) > 0 and total_grad_norm > float(args.grad_clip_norm)
                    )
                    running_total_grad_norm += total_grad_norm
                    running_post_clip_grad_norm += post_clip_grad_norm
                    optimizer_update_count += 1
                    update_learning_rate = optimizer_group_lr(optimizer, optimizer_lr_prefix, float(args.lr))
                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    accumulated_local_records = 0
                    global_step += 1
                    update_totals = distributed_sum_scalars(
                        {
                            **update_sums,
                            "grad_norm_pre_clip_sum": total_grad_norm,
                            "grad_norm_post_clip_sum": post_clip_grad_norm,
                            "clipped_ranks": float(
                                float(args.grad_clip_norm) > 0
                                and total_grad_norm > float(args.grad_clip_norm)
                            ),
                            "contributing_ranks": 1.0,
                        },
                        device=device,
                    )
                    observed_update_records = int(round(update_totals["record_count"]))
                    if observed_update_records != int(update_global_record_count):
                        raise RuntimeError(
                            f"Optimizer-update metric reduction disagrees with gradient normalization: metrics={observed_update_records}, gradients={update_global_record_count}."
                        )
                    update_records = max(1.0, update_totals["record_count"])
                    update_groups = max(1.0, update_totals["matched_group_count"])
                    update_pairs = max(1.0, update_totals["matched_group_pairs"])
                    update_ranks = max(1.0, update_totals["contributing_ranks"])
                    update_payload = {
                        "format": "tensor_stage2_train_update_v1",
                        "timestamp": local_timestamp(),
                        "epoch": int(epoch),
                        "training_phase": training_phase,
                        "batch_step": int(step),
                        "optimizer_update_in_epoch": int(optimizer_update_count),
                        "global_step": int(global_step),
                        "global_record_count": int(round(update_totals["record_count"])),
                        "global_batch_count": int(round(update_totals["batch_count"])),
                        "train_loss": update_totals["loss"] / update_records,
                        "train_ce_loss": update_totals["ce_loss"] / update_records,
                        "train_weighted_ce_loss": update_totals["weighted_ce_loss"] / update_records,
                        "train_choice_ce_loss": update_totals["choice_ce_loss"] / update_records,
                        "train_weighted_choice_ce_loss": update_totals["weighted_choice_ce_loss"]
                        / update_records,
                        "train_choice_accuracy": update_totals["choice_accuracy"] / update_records,
                        "train_choice_01_loss": update_totals["choice_01_loss"] / update_records,
                        "train_ranking_loss": update_totals["ranking_loss"] / update_records,
                        "train_weighted_ranking_loss": update_totals["weighted_ranking_loss"]
                        / update_records,
                        "train_ranking_margin": update_totals["ranking_margin_mean"] / update_records,
                        "train_matched_group_loss": update_totals["matched_group_loss"] / update_records,
                        "train_weighted_matched_group_loss": update_totals["weighted_matched_group_loss"]
                        / update_records,
                        "train_matched_group_exact_accuracy": update_totals["matched_group_exact"]
                        / update_groups,
                        "train_matched_group_gap_mean": update_totals["matched_group_gap_sum"] / update_pairs,
                        "train_matched_group_satisfaction": update_totals["matched_group_satisfied"]
                        / update_pairs,
                        **{f"train_{name}": update_totals[name] / update_records for name in ()},
                        "train_total_grad_norm": update_totals["grad_norm_pre_clip_sum"] / update_ranks,
                        "train_post_clip_grad_norm": update_totals["grad_norm_post_clip_sum"] / update_ranks,
                        "train_clip_fraction": update_totals["clipped_ranks"] / update_ranks,
                        "lr": update_learning_rate,
                    }
                    host_memory_reports: list[dict[str, float]] = []
                    if global_step % max(1, int(args.log_interval)) == 0:
                        host_memory_reports = enforce_host_memory_floor(
                            device,
                            float(args.min_host_memory_available_gib),
                            f"epoch {epoch} update {global_step}",
                        )
                        if host_memory_reports:
                            update_payload["host_memory_available_gib"] = min(
                                (item["available_gib"] for item in host_memory_reports)
                            )
                            update_payload["host_process_rss_gib"] = host_memory_reports[distributed_rank()][
                                "process_rss_gib"
                            ]
                    if bool(args.save_step_metrics):
                        run_on_rank_zero_and_broadcast(
                            lambda payload=dict(update_payload): append_jsonl(
                                run_dir / "train_updates.jsonl", payload
                            ),
                            f"epoch {epoch} update {global_step} metrics append",
                        )
                    if global_step % max(1, int(args.log_interval)) == 0:
                        log_wandb_on_rank_zero(
                            wandb_logger,
                            {
                                "train_step/loss": update_payload["train_loss"],
                                "train_step/choice_ce_loss": update_payload["train_choice_ce_loss"],
                                "train_step/choice_accuracy": update_payload["train_choice_accuracy"],
                                "train_step/ranking_loss": update_payload["train_ranking_loss"],
                                "train_step/ranking_margin": update_payload["train_ranking_margin"],
                                "train_step/matched_group_loss": update_payload["train_matched_group_loss"],
                                "train_step/matched_group_exact_accuracy": update_payload[
                                    "train_matched_group_exact_accuracy"
                                ],
                                "train_step/grad_norm_pre_clip": update_payload["train_total_grad_norm"],
                                "train_step/grad_norm_post_clip": update_payload["train_post_clip_grad_norm"],
                                "train_step/clip_fraction": update_payload["train_clip_fraction"],
                                "train_step/lr": update_payload["lr"],
                                **(
                                    {
                                        "system/host_memory_available_gib": update_payload[
                                            "host_memory_available_gib"
                                        ]
                                    }
                                    if "host_memory_available_gib" in update_payload
                                    else {}
                                ),
                            },
                            step=global_step,
                            stage=f"epoch {epoch} update {global_step} W&B log",
                        )
                    for name in update_sums:
                        update_sums[name] = 0.0
                average_loss = running_loss / max(1, running_record_count)
                average_ce_loss = running_ce_loss / max(1, running_record_count)
                average_choice_ce_loss = running_choice_ce_loss / max(1, running_record_count)
                average_choice_accuracy = running_choice_accuracy / max(1, running_record_count)
                average_ranking_loss = running_ranking_loss / max(1, running_record_count)
                average_matched_group_exact = running_matched_group_exact / max(
                    1.0, running_matched_group_count
                )
                progress.set_postfix(
                    loss=f"{average_loss:.4f}",
                    ce=f"{average_ce_loss:.4f}",
                    choice=f"{average_choice_ce_loss:.4f}",
                    acc=f"{average_choice_accuracy:.3f}",
                    rank=f"{average_ranking_loss:.4f}",
                    group=f"{average_matched_group_exact:.3f}",
                )
            train_totals = distributed_sum_scalars(
                {
                    "loss": running_loss,
                    "ce_loss": running_ce_loss,
                    "weighted_ce_loss": running_weighted_ce_loss,
                    "choice_ce_loss": running_choice_ce_loss,
                    "weighted_choice_ce_loss": running_weighted_choice_ce_loss,
                    "choice_accuracy": running_choice_accuracy,
                    "choice_01_loss": running_choice_01_loss,
                    "ranking_loss": running_ranking_loss,
                    "weighted_ranking_loss": running_weighted_ranking_loss,
                    "ranking_margin": running_ranking_margin,
                    "matched_group_loss": running_matched_group_loss,
                    "weighted_matched_group_loss": running_weighted_matched_group_loss,
                    "matched_group_count": running_matched_group_count,
                    "matched_group_exact": running_matched_group_exact,
                    "matched_group_pairs": running_matched_group_pairs,
                    "matched_group_gap_sum": running_matched_group_gap_sum,
                    "matched_group_satisfied": running_matched_group_satisfied,
                    "total_grad_norm": running_total_grad_norm,
                    "post_clip_grad_norm": running_post_clip_grad_norm,
                    "clipped_updates": float(running_clipped_updates),
                    "batch_count": float(len(train_loader)),
                    "record_count": float(running_record_count),
                    "optimizer_update_count": float(optimizer_update_count),
                },
                device=device,
            )
            global_record_count = max(1.0, train_totals["record_count"])
            global_update_count = max(1.0, train_totals["optimizer_update_count"])
            train_loss = train_totals["loss"] / global_record_count
            train_ce_loss = train_totals["ce_loss"] / global_record_count
            train_weighted_ce_loss = train_totals["weighted_ce_loss"] / global_record_count
            train_choice_ce_loss = train_totals["choice_ce_loss"] / global_record_count
            train_weighted_choice_ce_loss = train_totals["weighted_choice_ce_loss"] / global_record_count
            train_choice_accuracy = train_totals["choice_accuracy"] / global_record_count
            train_choice_01_loss = train_totals["choice_01_loss"] / global_record_count
            train_ranking_loss = train_totals["ranking_loss"] / global_record_count
            train_weighted_ranking_loss = train_totals["weighted_ranking_loss"] / global_record_count
            train_ranking_margin = train_totals["ranking_margin"] / global_record_count
            train_matched_group_loss = train_totals["matched_group_loss"] / global_record_count
            train_weighted_matched_group_loss = (
                train_totals["weighted_matched_group_loss"] / global_record_count
            )
            train_matched_group_exact_accuracy = train_totals["matched_group_exact"] / max(
                1.0, train_totals["matched_group_count"]
            )
            train_matched_group_gap_mean = train_totals["matched_group_gap_sum"] / max(
                1.0, train_totals["matched_group_pairs"]
            )
            train_matched_group_satisfaction = train_totals["matched_group_satisfied"] / max(
                1.0, train_totals["matched_group_pairs"]
            )
            train_total_grad_norm = train_totals["total_grad_norm"] / global_update_count
            train_post_clip_grad_norm = train_totals["post_clip_grad_norm"] / global_update_count
            train_clip_fraction = train_totals["clipped_updates"] / global_update_count
            val_metrics = evaluate_choice_accuracy(
                llm=llm,
                adapter=adapter,
                tokenizer=tokenizer,
                dataset=val_dataset,
                device=device,
                args=args,
                baseline_modes=baseline_modes,
            )
            validation_scope = "full"
            epoch_payload = {
                "epoch": epoch,
                "training_phase": training_phase,
                "train_loss": train_loss,
                "train_ce_loss": train_ce_loss,
                "train_weighted_ce_loss": train_weighted_ce_loss,
                "train_choice_ce_loss": train_choice_ce_loss,
                "train_weighted_choice_ce_loss": train_weighted_choice_ce_loss,
                "train_choice_accuracy": train_choice_accuracy,
                "train_choice_01_loss": train_choice_01_loss,
                "train_ranking_loss": train_ranking_loss,
                "train_weighted_ranking_loss": train_weighted_ranking_loss,
                "train_ranking_margin": train_ranking_margin,
                "train_matched_group_loss": train_matched_group_loss,
                "train_weighted_matched_group_loss": train_weighted_matched_group_loss,
                "train_matched_group_exact_accuracy": train_matched_group_exact_accuracy,
                "train_matched_group_gap_mean": train_matched_group_gap_mean,
                "train_matched_group_satisfaction": train_matched_group_satisfaction,
                "train_total_grad_norm": train_total_grad_norm,
                "train_post_clip_grad_norm": train_post_clip_grad_norm,
                "train_clip_fraction": train_clip_fraction,
                "train_pre_clip_grad_norm_p50": numeric_quantile(pre_clip_grad_norms, 0.5),
                "train_pre_clip_grad_norm_p95": numeric_quantile(pre_clip_grad_norms, 0.95),
                "train_pre_clip_grad_norm_max": max(pre_clip_grad_norms, default=0.0),
                "train_post_clip_grad_norm_p50": numeric_quantile(post_clip_grad_norms, 0.5),
                "train_post_clip_grad_norm_p95": numeric_quantile(post_clip_grad_norms, 0.95),
                "train_post_clip_grad_norm_max": max(post_clip_grad_norms, default=0.0),
                "validation_scope": validation_scope,
            }
            if validation_scope == "screening":
                epoch_payload["screening_val"] = val_metrics
            else:
                epoch_payload["val"] = val_metrics
            history[f"epoch_{epoch:04d}"] = epoch_payload

            def write_epoch_outputs() -> None:
                atomic_dump_json(run_dir / "metrics_latest.json", history)
                save_adapter_checkpoint(
                    run_dir / "adapter_last.pt",
                    adapter=adapter,
                    args=args,
                    latent_shape=latent_shape,
                    llm_hidden_size=llm_hidden_size,
                    latent_contract=latent_contract or {},
                    metrics=epoch_payload,
                )

            run_on_rank_zero_and_broadcast(
                write_epoch_outputs, f"epoch {epoch} metrics and last-checkpoint write"
            )
            val_accuracy = float(val_metrics.get("correct", {}).get("accuracy", 0.0))
            val_macro_latent_gain = macro_latent_gain(val_metrics)
            val_score = checkpoint_score(val_metrics, str(args.checkpoint_metric), reference_metrics=None)
            wandb_payload = {
                "epoch": float(epoch),
                "train/loss": float(train_loss),
                "train/ce_loss": float(train_ce_loss),
                "train/weighted_ce_loss": float(train_weighted_ce_loss),
                "train/choice_ce_loss": float(train_choice_ce_loss),
                "train/weighted_choice_ce_loss": float(train_weighted_choice_ce_loss),
                "train/choice_accuracy": float(train_choice_accuracy),
                "train/choice_01_loss": float(train_choice_01_loss),
                "train/ranking_loss": float(train_ranking_loss),
                "train/weighted_ranking_loss": float(train_weighted_ranking_loss),
                "train/ranking_margin": float(train_ranking_margin),
                "train/matched_group_loss": float(train_matched_group_loss),
                "train/weighted_matched_group_loss": float(train_weighted_matched_group_loss),
                "train/matched_group_exact_accuracy": float(train_matched_group_exact_accuracy),
                "train/matched_group_gap_mean": float(train_matched_group_gap_mean),
                "train/matched_group_satisfaction": float(train_matched_group_satisfaction),
                "train/total_grad_norm": float(train_total_grad_norm),
                "train/post_clip_grad_norm": float(train_post_clip_grad_norm),
                "train/clip_fraction": float(train_clip_fraction),
                "train/pre_clip_grad_norm_p50": float(epoch_payload["train_pre_clip_grad_norm_p50"]),
                "train/pre_clip_grad_norm_p95": float(epoch_payload["train_pre_clip_grad_norm_p95"]),
                "train/pre_clip_grad_norm_max": float(epoch_payload["train_pre_clip_grad_norm_max"]),
                "train/post_clip_grad_norm_p50": float(epoch_payload["train_post_clip_grad_norm_p50"]),
                "train/post_clip_grad_norm_p95": float(epoch_payload["train_post_clip_grad_norm_p95"]),
                "train/post_clip_grad_norm_max": float(epoch_payload["train_post_clip_grad_norm_max"]),
                "adapter/local_gate": 0.0,
                "lr": optimizer_group_lr(optimizer, optimizer_lr_prefix, float(args.lr)),
                f"{validation_scope}_val/macro_latent_gain": float(val_macro_latent_gain),
            }
            wandb_payload["best_val/checkpoint_score"] = float(max(best_val_score, val_score))
            wandb_payload.update(
                flatten_numeric_metrics(f"{validation_scope}_val", val_metrics)
                if bool(args.wandb_detailed_metrics)
                else compact_accuracy_metrics(f"{validation_scope}_val", val_metrics)
            )
            if val_score > best_val_score:
                best_val_score = val_score
                best_epoch = epoch
                run_on_rank_zero_and_broadcast(
                    lambda: save_adapter_checkpoint(
                        run_dir / "adapter_best.pt",
                        adapter=adapter,
                        args=args,
                        latent_shape=latent_shape,
                        llm_hidden_size=llm_hidden_size,
                        latent_contract=latent_contract or {},
                        metrics=epoch_payload,
                    ),
                    f"epoch {epoch} best-checkpoint write",
                )
            diagnostic_suffix = ""
            distributed_barrier()
            log_wandb_on_rank_zero(
                wandb_logger, wandb_payload, step=global_step, stage=f"epoch {epoch} W&B log"
            )
            if is_main_process():
                print(
                    f"epoch={epoch:03d}/{int(args.epochs):03d} phase={training_phase} loss={train_loss:.4f} train_acc={train_choice_accuracy:.4f} {validation_scope}_val={val_accuracy:.4f} shuffled={float(val_metrics.get('shuffled', {}).get('accuracy', 0.0)):.4f} macro_gain={val_macro_latent_gain:.4f} best_epoch={best_epoch}{diagnostic_suffix}"
                )
        distributed_barrier()
        best_checkpoint_path = selected_checkpoint_path
        if not best_checkpoint_path.exists():
            raise FileNotFoundError(f"Training completed without producing {best_checkpoint_path.name}.")
        best_checkpoint = torch.load(best_checkpoint_path, map_location="cpu", weights_only=True)
        validate_adapter_checkpoint_payload(
            best_checkpoint,
            expected_latent_shape=latent_shape,
            expected_llm_hidden_size=llm_hidden_size,
            expected_architecture="alignment_adapter",
            expected_latent_contract=latent_contract or {},
            expected_latent_channel_policy=str(args.latent_channel_policy),
        )
        reloaded_adapter = adapter_from_checkpoint(
            best_checkpoint, latent_shape=latent_shape, llm_hidden_size=llm_hidden_size
        )
        loss = None
        loss_parts = None
        batch = None
        progress = None
        del optimizer, lr_scheduler, best_checkpoint
        del adapter
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        adapter = reloaded_adapter.to(device)
        del reloaded_adapter
        test_metrics: dict[str, Any] = {}
        test_evaluated, test_skip_reason = resolve_test_evaluation_policy(requested=bool(args.evaluate_test))
        if test_evaluated:
            if is_main_process():
                print(
                    f"testing best checkpoint: epoch={best_epoch} {args.checkpoint_metric}={best_val_score:.6f}"
                )
            test_metrics = evaluate_choice_accuracy(
                llm=llm,
                adapter=adapter,
                tokenizer=tokenizer,
                dataset=test_dataset,
                device=device,
                args=args,
                baseline_modes=final_baseline_modes,
            )
            run_on_rank_zero_and_broadcast(
                lambda: atomic_dump_json(run_dir / "test_metrics.json", test_metrics), "test metrics write"
            )
            test_payload = (
                flatten_numeric_metrics("test", test_metrics)
                if bool(args.wandb_detailed_metrics)
                else compact_accuracy_metrics("test", test_metrics)
            )
            log_wandb_on_rank_zero(
                wandb_logger, test_payload, step=global_step + 1, stage="test evaluation W&B log"
            )
        elif is_main_process():
            print(f"test evaluation skipped: {test_skip_reason}")

        def write_final_outputs() -> None:
            summary["result"] = {
                "best_epoch": int(best_epoch),
                "best_val_score": float(best_val_score),
                "checkpoint_metric": str(args.checkpoint_metric),
                "selected_checkpoint": selected_checkpoint_path.name,
                "promotion_checkpoint": selected_checkpoint_path.name,
                "rejected_diagnostic_checkpoint": None,
                "test_requested": bool(args.evaluate_test),
                "test_evaluated": bool(test_evaluated),
                "test_skip_reason": test_skip_reason,
                "test_correct_accuracy": (
                    float(test_metrics.get("correct", {}).get("accuracy", 0.0)) if test_evaluated else None
                ),
                "test_shuffled_accuracy": (
                    float(test_metrics.get("shuffled", {}).get("accuracy", 0.0)) if test_evaluated else None
                ),
                "test_correct_by_task": dict(test_metrics.get("correct", {}).get("by_task", {})),
            }
            atomic_dump_json(run_dir / "run_summary.json", summary)
            if bool(args.wandb_log_model):
                log_adapter_artifact(wandb_logger, selected_checkpoint_path, f"{args.run_name}-best")
                log_adapter_artifact(wandb_logger, run_dir / "adapter_last.pt", f"{args.run_name}-last")

        run_on_rank_zero_and_broadcast(write_final_outputs, "final run outputs write")
        if is_main_process():
            print(f"run_dir: {run_dir}")
            if test_evaluated:
                print_evaluation_summary("test", test_metrics, run_dir / "test_metrics.json")
    finally:
        wandb_logger.finish()
    distributed_barrier()

    def finish_lifecycle() -> dict[str, Any]:
        if lifecycle is None:
            raise RuntimeError("Rank 0 lost its run lifecycle before completion.")
        return lifecycle.finish("completed")

    timing = run_on_rank_zero_and_broadcast(finish_lifecycle, "run lifecycle completion")
    if is_main_process():
        print(
            f"completed_at={timing['ended_at']} duration_seconds={timing['duration_seconds']} timing_file={run_dir / 'run_timing.json'}"
        )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt as exc:
        if _ACTIVE_RUN_LIFECYCLE is not None:
            _ACTIVE_RUN_LIFECYCLE.finish("interrupted", exc)
        raise
    except BaseException as exc:
        if _ACTIVE_RUN_LIFECYCLE is not None:
            _ACTIVE_RUN_LIFECYCLE.finish("failed", exc)
        raise
    finally:
        if distributed_is_initialized():
            dist.destroy_process_group()
