# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`myllm` is an **educational** GPT in Apple's **MLX** — a small, heavily-commented nanoGPT-style
transformer whose purpose is *understanding the lowest layers of an LLM*, not production use.
Optimize every change for **readability and pedagogy over performance or cleverness.** The
comments are the product; keep them accurate and plain.

Architecturally it's a ~2024-era transformer: **RoPE** position encoding, **RMSNorm**,
**SwiGLU** feed-forward, a **KV cache** at inference, and config-gated **GQA** (grouped-query
attention) and **MoE** (mixture of experts). Tokenizer is char-level by default with an
optional from-scratch **BPE** (`bpe.py`). Training uses `mx.compile`, a warmup→cosine LR
schedule, and decoupled weight decay on matrices only.

## Environment

- Python **3.13** (NOT 3.14 — MLX has no 3.14 wheels yet). The venv lives in `.venv/`.
- Activate with `source .venv/bin/activate`. Deps: `mlx`, `numpy` (see `requirements.txt`).
- To recreate the env: `./setup.sh` (override interpreter with `PY=python3.x ./setup.sh`).
- **Apple-Silicon only.** MLX runs on the Mac GPU via unified memory — there is no device
  selection (`.to(device)` / `pick_device()` are gone) and no CUDA/CPU fallback.
- MLX is **lazy**: ops build a graph; work happens at `mx.eval(...)` (or `.item()`/`print`).

## Commands

```bash
python data.py                       # download + tokenize the corpus, print stats
python bpe.py                        # standalone BPE demo (train + encode/decode)
python train.py                      # pretrain (5000 iters, ~7 min), saves ckpt.npz + ckpt.json
python sft.py                        # post-train: instruction-tune the base ckpt -> ckpt_sft.*
python sample.py --prompt "ROMEO:"   # one-shot generation from the base checkpoint
python sample.py -i                  # interactive: load once, loop prompts, stream output
python sample.py --chat --ckpt ckpt_sft.npz --meta ckpt_sft.json --prompt "Write a story about a cat."
python serve.py                      # HTTP completion API (stdlib only) at 127.0.0.1:8000
python hf.py                         # download SmolLM2-135M from HF + demo generation (pretrained)
python sample.py --hf -i             # any sample.py/serve.py flag on the pretrained HF model
python chat.py                       # multi-turn chat with Qwen3-0.6B (--repo for others; /think)
python vision.py                     # multimodal demo: show synthetic shape images + captions
python train_mm.py                   # train the image->caption model -> ckpt_mm.npz + ckpt_mm.json
python sample_mm.py --n 8            # caption fresh random shape images (rendered in the terminal)
```

`sample.py` flags: `--prompt`, `--tokens`, `--temperature` (0.8), `--top_k` (40), `--top_p`
(0=off), `--repetition_penalty` (1.0=off), `--entropy` (entropy-based "entropix" sampling;
overrides temperature/top_k/top_p), `--quantize` (0=off; 2/3/4/6/8-bit inference) +
`--q_group_size` (64), `-i`/`--interactive`, `--chat` (instruction mode,
use with an SFT ckpt, or ChatML with an `-Instruct` HF model), `--ckpt`, `--meta`, `--hf [REPO]`
(load pretrained HF weights instead of a ckpt).

Toggle behavior from `config.py`: `tokenizer` (`"char"`/`"bpe"`) + `bpe_vocab_size`,
`use_moe`/`n_experts`/`n_experts_per_tok`, `n_kv_head` (< `n_head` = GQA),
`use_qk_norm` (RMSNorm Q/K before scoring), `use_softmax1` (softmax-off-by-one attention),
`ent_*`/`vent_*` (entropy-sampling knobs), `dtype` (`"bfloat16"` to scale up),
`use_grad_checkpoint` (save memory), `data_url`. `config.medium()` is a ~20-25M scaled preset.

The tokenized corpus is cached to disk and **memory-mapped** (`data.load_tokens`): `data.py`
writes `<corpus>.<tokenizer>.tokens.bin` (+ `.json`) once and `get_batch` reads windows from the
memmap, so a corpus bigger than RAM still trains. The cache files are gitignored.

**Train on your own data:** set `config.data_dir` to a folder (and optionally `data_glob`); every
matching text file is concatenated into `data_path` by `data.read_corpus`, then tokenized/cached as
usual. Empty `data_dir` falls back to `data_url` (the TinyStories demo). Prefer `tokenizer="bpe"`
for real prose/code.

Full end-to-end reference (math, every module, config table, training/sampling internals):
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). Keep it in sync when you change architecture or
config. A reveal.js slide deck lives at `docs/presentation.html`.
Pretrained-model usage + change summary: [`docs/PRETRAINED.md`](docs/PRETRAINED.md) (keep in sync with `hf.py`/`chat.py`).

## Layout (read in this order to understand it)

| file        | role |
|-------------|------|
| `data.py`   | tokenizers (`CharTokenizer`, dispatch to `bpe`) + `get_batch` window sampler + save/load. |
| `bpe.py`    | from-scratch byte-level BPE tokenizer (minbpe-style). Used when `config.tokenizer="bpe"`. |
| `model.py`  | the GPT. **Core file.** `CausalSelfAttention` (RoPE/GQA) → `MLP`/`MoE` → `Block` → `GPT`. |
| `train.py`  | pretraining loop (`mx.compile`, warmup→cosine LR, masked weight decay), `estimate_loss`, save. |
| `sft.py`    | post-training: instruction-tune the base ckpt with **loss-masked** (instruction,response) pairs synthesized from the corpus. |
| `sample.py` | autoregressive generation (top-k/top-p/rep-penalty); `-i` REPL, `--chat` instruction mode. |
| `serve.py`  | stdlib-only HTTP completion API around a checkpoint: `POST /complete` (JSON), `stream:true` for SSE. Single-threaded (MLX binds its GPU stream to the model's thread). Reuses `sample.load_model`. |
| `vision.py` | **multimodal demo.** synthetic colored-shape images + `PatchEmbed` (image→vectors) + `CaptionModel` (PatchEmbed + the *unmodified* GPT) + an ANSI-color terminal previewer. |
| `train_mm.py`| train `vision.CaptionModel` image→caption from scratch with loss-masked captions (same masking idea as `sft.py`). |
| `sample_mm.py`| caption fresh random images from `ckpt_mm.*`, rendered in the terminal. |
| `config.py` | single `Config` dataclass with every hyperparameter, commented. |
| `hf.py`     | load pretrained HF weights (`llama`: SmolLM2; `qwen3`) straight from `*.safetensors` (sharded too) into the *unmodified* `GPT`: `config_from_hf` + `HF_TO_MYLLM` rename table (+ k/v fused into `kv_proj`). Tokenizer is `bpe.HFTokenizer` (reads `tokenizer.json`'s pipeline, reuses `BPETokenizer`'s merge loop). `ChatFormat` = Jinja `chat_template` + stop ids + sampling defaults. No intermediate checkpoint. Needs `regex` + `jinja2` (lazily imported; training doesn't). |
| `chat.py`   | multi-turn REPL over `hf.load_hf`: re-renders the whole history each turn, stops on stop ids, shows Qwen3 `<think>` dimmed, `/think` `/no_think` `/system` `/reset` `/prompt`. |

## Conventions / things to preserve

- **Attention is written out longhand** in `CausalSelfAttention.__call__` (explicit Q·Kᵀ/√d,
  causal mask, softmax, RoPE) *on purpose* — do NOT replace it with
  `mx.fast.scaled_dot_product_attention`. Visibility is the point.
- Tensor shapes are documented inline as `(B, T, C)` (batch, time, channels=n_embd). Keep this
  notation when adding code.
- All hyperparameters go in `config.py` — don't hardcode them elsewhere.
- The checkpoint is **two files**: `ckpt.npz` (weights, via `mx.savez`) + `ckpt.json`
  (`tokenizer.to_meta()` — the char vocab string OR the BPE merge list — plus the `config`) so
  `sample.py` can rebuild the tokenizer and model shape without re-reading the corpus. Tokenizers
  expose `to_meta()` / `from_meta()`; `data.load_tokenizer()` dispatches on the saved `type`.
  Preserve that contract if you touch save/load.
- **Multimodality is one hook, on purpose.** `GPT.__call__` takes an optional `prefix` of
  pre-embedded `(B, T_prefix, C)` vectors that are concatenated in front of the text vectors —
  the model is deliberately *source-agnostic* about where vectors come from. The vision demo
  produces that prefix from image patches (`vision.PatchEmbed`); **do not** push image-specific
  logic into `model.py`. Don't combine `prefix` with `targets` in one call — multimodal loss is
  computed by the caller (`train_mm.caption_loss`), masked to caption tokens.
- The output LM head is **tied** to `token_emb` via `token_emb.as_linear(x)` in `GPT.__call__`
  (MLX's weight-tying idiom). Our own models always tie; a separate `lm_head` exists only when
  `cfg.tie_embeddings=False`, which `hf.py` sets for untied pretrained models (Qwen3-8B+).
- Defaults give a **~2.7M-param** model. If you change `n_embd`/`n_layer`/`n_head`, update the
  param-count mentions in `README.md` and `config.py` to stay accurate.

## Generated/ignored files (in `.gitignore`, safe to delete & regenerate)

`.venv/`, `__pycache__/`, `shakespeare.txt` (re-downloads), `ckpt.npz` + `ckpt.json` (retrain),
`hf_models/` (HF downloads from `hf.py`; Qwen3-4B is ~8 GB).

## When adding features

Likely next steps the user has discussed: an attention-weight heatmap visualizer, and a
hand-written autograd engine (`tensor.py`, micrograd-style) to demystify backprop. Match the
existing heavy-comment style — assume the reader is learning how LLMs work from this code.
