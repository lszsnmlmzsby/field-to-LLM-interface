# Multiple-choice experiments

The five-task experiment uses `16×16` crops from PDEBench CFD and scores the candidate answer letters. The main result trains the field interface from random initialization. The supplementary comparison initializes spatial memory with field–text alignment and prefix QA. Both QA-training configurations use two epochs, three questions per GPU on three GPUs, and a maximum of 31,938 updates.

## Source and QA preparation

Start with the environment variables from the [README](../README.md#installation).

```bash
python field.py download-pdebench --output-dir "$FIELD_TO_LLM_ROOT/raw/pdebench"
export PDEBENCH_HDF5="$FIELD_TO_LLM_ROOT/raw/pdebench/2D_CFD_Turb_M0.1_Eta1e-08_Zeta1e-08_periodic_512_Train.hdf5"
echo "844555000d342d2947162c6cf46798e7  $PDEBENCH_HDF5" | md5sum -c -
```

The downloader retrieves the complete official HDF5 and checks its published MD5. QA generation partitions trajectories before sampling crops. Its cache contains normalized field values, encoder features, and source coordinates for raw-field replay.

The alignment configuration loads the pretrained field-encoder checkpoint used by the supplementary experiment. Set its path and run alignment:

```bash
export FIELD_TO_LLM_ENCODER_CHECKPOINT=/absolute/path/to/pretrained_field_encoder.pt

python -m torch.distributed.run --standalone --nproc_per_node=2 field.py align \
  --config configs/field_to_llm_stage1.yaml \
  --model-name-or-path "$FIELD_TO_LLM_MODEL_DIR"

export FIELD_TO_LLM_ALIGNMENT_CHECKPOINT="$FIELD_TO_LLM_ROOT/runs/<alignment-run>/alignment_best.pt"

python field.py mcq-data --config configs/field_to_llm_stage1.yaml
python field.py mcq-match --config configs/field_to_llm_stage1.yaml
```

Alignment keeps the pretrained encoder frozen and trains the spatial adapter on 3.5 million crops. The encoder checkpoint stores its model configuration and state dict. QA construction uses the resulting alignment checkpoint to write field latents shared by candidate scoring and the initialization comparison.

## QA training

The main MCQ model replays each raw HDF5 crop and trains a newly initialized field encoder and spatial memory:

```bash
python -m torch.distributed.run --standalone --nproc_per_node=3 field.py mcq-train \
  --config configs/field_to_llm_cross_attention_scratch.yaml
```

`cross_attention_best.pt` stores the selected model; `cross_attention_last.pt` stores the resumable state. Screening uses 2,000 validation questions, and final validation uses all 10,010 questions. The evaluation includes correct fields, disabled field attention, zero fields, and shuffled fields.

For the supplementary initializer, first train prefix QA on its 138,240-question split, then initialize cross-attention memory from the selected prefix checkpoint:

```bash
python -m torch.distributed.run --standalone --nproc_per_node=3 field.py prefix \
  --config configs/field_to_llm_direct_qa.yaml

export FIELD_TO_LLM_DIRECT_CHECKPOINT="$FIELD_TO_LLM_ROOT/runs/<prefix-run>/adapter_best.pt"
python -m torch.distributed.run --standalone --nproc_per_node=3 field.py mcq-train \
  --config configs/field_to_llm_cross_attention.yaml
```

## Evaluation

Evaluate the selected checkpoint in an existing MCQ run:

```bash
python field.py mcq-evaluate \
  --config configs/field_to_llm_cross_attention_scratch.yaml \
  --resume "$FIELD_TO_LLM_ROOT/runs/<mcq-run>/cross_attention_last.pt"
```

Evaluate native Qwen with serialized fields on the complete validation split:

```bash
python field.py mcq-baseline --config configs/field_to_llm_stage1.yaml \
  --model-name-or-path "$FIELD_TO_LLM_MODEL_DIR" \
  --splits val --run-name native_qwen_mcq
```

MCQ uses candidate-letter likelihoods. The fourteen-task experiment uses generated JSON answers; its accuracy and inference-cost commands are in the [README](../README.md#accuracy-evaluation).
