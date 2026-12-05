# 三方法推理开销比较

`scripts/benchmark_readout_efficiency.py` 比较完整文本序列化＋冻结 Qwen、`1×1` 场接口和
`2×2` 场接口。输入来自同一份既有 QA；两个接口分别加载指定 checkpoint。
输出逐题测量、完整覆盖情况、三方法共同完成集上的对比表及配置和哈希。

## 测量口径

三种方法依次在独立进程中运行，使用同一张独占 GPU、相同 Qwen 权重、tokenizer、
精度及 attention backend，batch size 固定为 1。每题从内存中的原始 CPU 场开始：

| 指标 | 边界与单位 |
| --- | --- |
| 总延迟 | 标准化、提示构造与分词、传输、场编码、LLM prefill、生成及输出解码，ms/query |
| 首 token 延迟 | 原始场输入至第一个生成 token，ms |
| 预处理 | 标准化、提示构造与 tokenization；文本方法包含完整矩阵序列化，ms |
| 场编码 | 传输、field encoder、spatial adapter、numerical encoder、场侧 K/V 投影，ms |
| 后续解码 | 首 token 后的自回归生成，ms |
| 输入规模 | 文本 token 数和接口的场特征位置数 M；文本方法 M=0 |

接口在场编码阶段显式构建场侧 K/V，后续生成复用本题内的 K/V。
每题重新标准化、编码并构建位置缓存。HDF5 读取、模型加载、校验、预热、结果写盘
排除在请求延迟之外；读盘和模型加载时间另存。CUDA 在请求及 GPU 分段计时边界同步，
三种方法使用同一逐 token 贪心生成循环。

主比较固定生成 **32 tokens**，遇到 EOS 也继续至预算结束。自然生成组使用配置中的
相同上限和原生 EOS，另报平均输出长度、正常终止数量、达到长度上限数量及延迟。

## 显存统计

每次请求开始前重置峰值。统计使用 PyTorch allocator 的 allocated memory，单位 GiB：

| 字段 | 含义 |
| --- | --- |
| `peak_allocated_gib` | 本次推理总 allocated 峰值，包含 Qwen 和接口 |
| `qwen_resident_gib` | 加载冻结 Qwen 后、安装接口前的常驻 allocated 分配 |
| `peak_above_qwen_gib` | 总峰值减 Qwen 常驻分配；保留接口参数、场侧及文本 K/V、激活与临时张量 |
| `incremental_peak_gib` | 总峰值减请求开始时的常驻分配，单独作为动态增量诊断 |
| `peak_reserved_gib` | allocator 的 reserved 峰值 |

“扣除 Qwen”只扣除其常驻分配，推理时产生的 Qwen 文本 K/V 和激活仍计入开销。
allocated、reserved 和 `nvidia-smi` 的进程占用分别记录，定义见
[PyTorch CUDA memory management](https://docs.pytorch.org/docs/stable/notes/cuda)。
已执行请求和 OOM 请求的峰值分别汇总，逐题失败记录保留。

## 采样与公平比较

默认从固定 split 按 1–64、65–256、257–1,024、1,025–4,096、4,097–16,384 cells
分组，每组 24 题。按任务、来源和长宽比例分层，保留组内最大的既有网格，并记录所有
实际形状。每组不足 24 题时使用全部既有题；空组保留。采样仅用于推理开销测量。

每方法、每解码模式、每大小组预热到 2 次可执行请求，再重复测量 3 次。
全组不可执行时保存失败原因。每次正式请求都有 qa_id、repeat、形状、实际输出长度、
状态和分项耗时；`context_exceeded`、`prompt_limit_exceeded`、`oom`、`length_limit`
分别记录。三方法对每个预定题目及重复编号都必须留下记录。

`summary.csv` 报告各方法在整个预定样本集上的覆盖、失败、已执行请求的均值和 P50/P95。
`comparison.csv` / `comparison.md` 的延迟与显存使用**三方法共同完成的 qa_id/repeat**，
所有速度比使用同一个交集。表中完成数/总数覆盖全部预定请求（含重复）。
没有共同完成样本时该组保留完成率，比较数值留空。

合表前核验相同 GPU UUID、模型与 tokenizer 身份、精度、backend、软件版本、解码预算、
采样清单和计时定义。checkpoint 记录 SHA256、step、epoch、cursor；若测量期间
`1×1` checkpoint 被替换，合表会停止。模型和 checkpoint 加载时间排除规则一致。

## 服务器命令

在实验分支运行，先同步已提交代码。`RUN_1` 和 `RUN_2` 指向最新两组实验目录。
`best.pt` 表示验证集选出的 checkpoint；测最后一次保存时将两个名字都改为 `last.pt`。
选择空闲 GPU，正式测量期间保持独占。脚本不管理训练进程。

```bash
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

RUN_1="$FIELD_TO_LLM_RUNS_DIR/multisource_v2_3gpu_b48_full_1x1"
RUN_2="$FIELD_TO_LLM_RUNS_DIR/multisource_v2_3gpu_b48_full_2x2"
BENCH="$FIELD_TO_LLM_RUNS_DIR/efficiency_three_methods_$(date +%Y%m%d_%H%M%S)"
nvidia-smi

python -u scripts/benchmark_readout_efficiency.py \
  --run-dir "$RUN_1" --compare-run-dir "$RUN_2" \
  --checkpoint-name best.pt --compare-checkpoint-name best.pt \
  --training-status completed --model-dir "$FIELD_TO_LLM_MODEL_DIR" \
  --split test --area-edges 64 256 1024 4096 16384 \
  --per-bin 24 --repeats 3 --warmup 2 \
  --decode-modes fixed natural --fixed-tokens 32 \
  --output-dir "$BENCH"
```

同一命令加 `--audit-only` 并使用另一个输出目录，可先检查原始场重放、QA、checkpoint
类型和采样一致性；模型权重身份、GPU 条件和计时在正式运行时验证。
三方法最多测量 120×3×2×3=2,160 次正式请求，另加预热。

## 输出与论文表格

| 文件 | 用途 |
| --- | --- |
| `comparison.md` | 固定长度和自然 EOS 两张可读对比表 |
| `comparison.csv` / `comparison.json` | 共同完成集的均值、P50/P95、输出长度、速度比和两种峰值显存；JSON 保存共同样本键及三个测量契约 |
| `summary.csv` / `summary.json` | 全部预定请求的覆盖与各方法已执行请求指标，含失败原因及 OOM 峰值 |
| `requests.jsonl` | 三方法统一的逐题原始测量 |
| `serialized/`、`interface_1x1/`、`interface_2x2/` | 各独立进程的 contract、selection、原始记录、预热与源读取记录 |
| `size_trends.png` | 各方法随场大小变化的延迟及显存曲线 |

正文表列为：场大小、方法、完成数/总数、共同完成数、文本 tokens、M、首 token 延迟、
总延迟、总峰值显存、扣除 Qwen 后的峰值。预处理、场编码和后续解码分项用于补充材料。
自然 EOS 表结合平均输出长度解读；固定 32-token 表承担计算开销比较。

本轮测量回答推理速度、显存和可处理范围问题。Direct Prefix、热图 VLM、代码执行的
准确率基线独立开展。训练成本另按硬件阶段记录 GPU 型号、数量、GPU-hours 和峰值显存。
