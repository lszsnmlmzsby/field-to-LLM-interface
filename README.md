# A Spatially Structured Field-to-LLM Interface for Scientific Numerical Reasoning

Code for the AAAI 2027 manuscript by Yixuan Wang, Yujie Tang, and Guannan He.

The interface gives a frozen Qwen2.5-14B-Instruct model access to numerical fields through grid-aligned cross-attention. A field encoder and spatial adapter represent the field's context, a numerical encoder represents its values, and gated attention connects this memory to decoder layers 8, 20, and 32. Questions enter through the model's native text interface. The `1×1` and `2×2` variants control the spatial resolution of field memory.

## Results

The manuscript evaluates numerical generation over fourteen tasks and multiple-choice reasoning over five tasks. Accuracy is the unweighted mean across tasks.

| Experiment | Split | Native Qwen with serialized fields | `1×1` interface | `2×2` interface |
| --- | --- | ---: | ---: | ---: |
| Numerical generation | Test, 21,369 questions | 14.42% | **76.31%** | 74.35% |
| Multiple choice | Validation, 10,010 questions | 52.42% | **92.54%** | — |

The generative baseline's full-test accuracy counts context overflow and execution failures as incorrect. Evaluation also reports completion rates and accuracy on questions completed by both methods.

## Installation

Use Python 3.10–3.12. The Linux installer creates `.venv`, installs CUDA PyTorch and the dependencies in `requirements.txt`, and writes an environment report.

```bash
bash setup.sh
source .venv/bin/activate

export FIELD_TO_LLM_ROOT=/absolute/path/to/field_assets
export FIELD_TO_LLM_MODEL_DIR=/absolute/path/to/Qwen2.5-14B-Instruct
export FIELD_TO_LLM_HF_HOME="$FIELD_TO_LLM_ROOT/hf_cache"
mkdir -p "$FIELD_TO_LLM_ROOT"/{raw,data,runs}
```

The commands below run from the repository root. `FIELD_TO_LLM_MODEL_DIR` points to a complete Hugging Face model directory, including tokenizer files. Omit this override to load `Qwen/Qwen2.5-14B-Instruct` by model ID. Run `python field.py --help` to list commands and `python field.py COMMAND --help` for their arguments.

## Data

The generative experiment uses complete INS-Tracer, Acoustic Scattering Inclusions, Euler OpenBC, and Gray–Scott sources. The pinned HDF5 manifests are in `configs/source_manifests/`; file sizes, fields, and integrity checks are described in [Data sources](docs/sources.md).

```bash
python field.py download-ins --output-dir "$FIELD_TO_LLM_ROOT/raw/ins_tracer"
python field.py download-well \
  --output-dir "$FIELD_TO_LLM_ROOT/raw/the_well" \
  --manifest-dir configs/source_manifests \
  --datasets acoustic_scattering_inclusions euler_multi_quadrants_openBC gray_scott_reaction_diffusion \
  --workers 2

export CONFIG=configs/field_to_llm_multisource_v2.yaml
python field.py data --config "$CONFIG" --profile full
```

QA generation samples 425,984 training crops from the complete sources: 32,768 INS-Tracer, 65,536 Acoustic, 262,144 Euler, and 65,536 Gray–Scott crops. Heights and widths range from 1 to 128. The shape partition assigns 80% of shapes to training and 20% to held-out evaluation; trajectory partitions remain disjoint. The generated split contains 4,685,677 training, 22,483 validation, and 21,369 test questions.

Prepare the training arrays and token cache once:

```bash
export CACHE="$FIELD_TO_LLM_ROOT/data/multisource_openbc_v2/training_cache"
python field.py prepare --config "$CONFIG" --profile full --output-dir "$CACHE"
```

The prepared cache stores field arrays, question indices, and token IDs for memory-mapped reads. Its manifest binds the cache to the QA split, tokenizer, and training limits. Worker count, queued updates, and prefetch memory are bounded independently.

## Training

Both interface variants use the same QA split, global batch limit of 48 questions, and two training epochs. The full generative schedule contains 208,570 optimizer updates. Validation selects the checkpoint; `best.pt` and `last.pt` contain model and training state.

```bash
export RUN1="$FIELD_TO_LLM_ROOT/runs/generative_1x1"
export RUN2="$FIELD_TO_LLM_ROOT/runs/generative_2x2"

python -m torch.distributed.run --standalone --nproc_per_node=3 field.py train \
  --config "$CONFIG" --profile full --block-shape 1 1 \
  --training-cache "$CACHE" --input-workers 2 --prefetch-updates 2 --prefetch-mib 512 \
  --output-dir "$RUN1"

python -m torch.distributed.run --standalone --nproc_per_node=3 field.py train \
  --config "$CONFIG" --profile full --block-shape 2 2 \
  --training-cache "$CACHE" --input-workers 2 --prefetch-updates 2 --prefetch-mib 512 \
  --output-dir "$RUN2"
```

Resume a run with its original arguments plus `--resume "$RUN1/last.pt"`. `--stop-after-updates N` saves the training state after N additional updates. The `smoke` and `pilot` profiles define separate datasets and development budgets; `full` selects the paper experiment.

The five-task MCQ experiment and the supplementary alignment/prefix initialization comparison have their own data and objectives. Their commands are in [MCQ experiments](docs/reproduction.md).

## Accuracy evaluation

Evaluate both checkpoints on the full test split:

```bash
python field.py evaluate --config "$CONFIG" --profile full --block-shape 1 1 \
  --resume "$RUN1/best.pt" --split test --output-dir "$RUN1/test"
python field.py evaluate --config "$CONFIG" --profile full --block-shape 2 2 \
  --resume "$RUN2/best.pt" --split test --output-dir "$RUN2/test"

python field.py compare-blocks --reference "$RUN1/test" --compressed "$RUN2/test" --split test
```

Each evaluation writes `contract.json`, `test_predictions.jsonl`, and `test_metrics.json`. Metrics include per-task accuracy, seen/held-out shapes, source groups, and answer-unit accuracy. Numerical answers use the dataset's tolerance; localization answers accept coordinates satisfying its tie rule.

Run the original frozen Qwen on the same test questions:

```bash
python field.py baseline --config "$CONFIG" --profile full --split test \
  --compare-predictions "$RUN1/test/test_predictions.jsonl" \
  --output-dir "$FIELD_TO_LLM_ROOT/runs/native_qwen_test"
```

The baseline serializes the complete field and uses native chat formatting and greedy EOS-stopped generation. It records context overflow, OOM, and generation-limit failures per question, then continues through the remaining test set. Reports contain completion rates, full-test accuracy with failures counted as wrong, and paired accuracy on the common completed questions. Paired comparison checks question IDs, model/tokenizer identity, and scoring settings.

## Inference cost

Compare serialized-field Qwen, the `1×1` interface, and the `2×2` interface on one GPU:

```bash
CUDA_VISIBLE_DEVICES=0 python field.py benchmark \
  --run-dir "$RUN1" --compare-run-dir "$RUN2" \
  --checkpoint-name best.pt --compare-checkpoint-name best.pt \
  --training-status completed --split test \
  --area-edges 64 256 1024 4096 16384 --per-bin 24 \
  --warmup 2 --repeats 3 --decode-modes fixed natural --fixed-tokens 32 \
  --output-dir "$FIELD_TO_LLM_ROOT/runs/inference_cost"
```

`fixed` generates exactly 32 tokens for the primary compute comparison. `natural` stops at EOS and records output length alongside latency. Each method runs in its own process with the same GPU, precision, batch size of one, fields, and questions. Timing starts from the raw field in CPU memory, includes preprocessing and model execution, and uses CUDA synchronization. Every measured query includes its first field encoding.

Outputs include individual measurements, summaries, and `comparison.md`:

| Metric | Definition |
| --- | --- |
| End-to-end latency | Raw in-memory field to completed generation; mean, P50, and P95 |
| First-token latency | Raw in-memory field to the first output token |
| Total peak memory | Peak CUDA allocated memory for the inference |
| Peak above Qwen | Total peak allocated memory minus resident Qwen allocated memory |
| Input size | Text tokens and field-memory positions M |
| Completion | Completed/planned counts and individual failure reasons |
| Components | Preprocessing, field encoding including K/V projection, and subsequent decoding |

Model loading is recorded separately. Speed ratios use the same questions completed by all three methods; completion rates cover the entire planned set. Accuracy evaluation uses the full test split independently of this timing sample.

## Inference

Ask a question about one field from the dataset:

```bash
python field.py infer --config "$CONFIG" --profile full --split test \
  --checkpoint "$RUN1/best.pt" --block-shape 1 1 --mode interface \
  --field-index 0 --single-turn \
  --question 'What is the standardized value at row 1, column 1? Return a JSON array.'
```

Omit `--question` for an interactive session. `/field N` selects a field, `/grid` displays its standardized values, and `/examples` lists its benchmark questions. `--mode both` also generates a serialized-field Qwen response.

## Repository structure

```text
field.py                         Command-line entry point
setup.sh                         Linux environment setup
requirements.txt                 Python dependencies
configs/                         Paper experiment settings and source manifests
docs/                            Source details and MCQ commands
src/tensor_compression/
  workflows/                     Data preparation, training, evaluation, inference
  downstream/                    Field loading, question programs, scoring, caches
  models/                        Field encoder
  data/                          Normalization
  integrations/                  Experiment logging
  utils/                         Configuration and output utilities
tests/                           Regression checks and small test fixtures
```

Checkpoints, downloaded sources, generated QA, and run outputs live under `FIELD_TO_LLM_ROOT`. Numerical generation and MCQ training share the field-memory components and model-loading utilities.

## Tests

```bash
PYTHONPATH=src python -m pytest tests -q
```

The tests cover data identity, splits, scoring, checkpoint loading, field memory, generation caches, input prefetching, and measurement accounting. CUDA and distributed tests report their platform requirements through pytest skips.

## Citation

```bibtex
@unpublished{wang2027spatial,
  title  = {A Spatially Structured Field-to-LLM Interface for Scientific Numerical Reasoning},
  author = {Wang, Yixuan and Tang, Yujie and He, Guannan},
  year   = {2027},
  note   = {Manuscript}
}
```
