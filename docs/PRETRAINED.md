# Running real pretrained models on myllm

myllm's `model.py` was written to *teach* how a transformer works. It turns out to be close enough
to the real thing that it can run published models: **SmolLM2** (Hugging Face's small Llama) and
**Qwen3** (Alibaba's model family, up to a 4B chat model that is genuinely useful), with the
model's own weights, its own tokenizer, and its own chat format. Nothing is converted beforehand
and no other ML library is used: `model.py` does all the math.

This page has the **usage** first, then **what changed** compared to the baseline myllm, in two
steps: SmolLM2 (the first pretrained model) and Qwen3 (chat). The deeper reference is §12 of
[`ARCHITECTURE.md`](ARCHITECTURE.md).

---

## 1. Usage

### Setup

```bash
pip install regex jinja2      # only for pretrained models; training myllm still needs just mlx + numpy
```

Models are downloaded from Hugging Face on first use into `hf_models/` (gitignored).

### Chat with a model (`chat.py`)

```bash
python chat.py                                     # Qwen3-0.6B (1.5 GB): fast, shows its reasoning
python chat.py --repo Qwen/Qwen3-4B-Instruct-2507  # Qwen3-4B (8 GB): the best chat quality
python chat.py --show-prompt                       # print the exact text the model receives
python chat.py --quantize 4                        # 4-bit weights: ~4x smaller, faster
python chat.py --system "You answer like a pirate."
```

Commands while chatting:

| command | what it does |
|---------|--------------|
| `/think`, `/no_think` | thinking (reasoning) mode on/off, for models that have it (Qwen3-0.6B/4B/8B) |
| `/system <text>` | start over with a new system prompt |
| `/reset` | forget the conversation |
| `/prompt` | show the full prompt text of the last turn: the model's **input**, before it replied |
| `/quit` | leave (or Ctrl-D); Ctrl-C stops a reply mid-way |

After each reply, a dimmed status line shows the prompt length, the time to read it, the speed
and how much of the context window is used.

### Plain text continuation (`sample.py`, `hf.py`)

```bash
python hf.py                                        # SmolLM2-135M: a short demo story
python hf.py --repo Qwen/Qwen3-0.6B-Base --prompt "The capital of France is"
python sample.py --hf -i                            # interactive, with every sampling flag
python sample.py --hf Qwen/Qwen3-0.6B --chat --prompt "Why is the sky blue?"   # one question
```

`--hf` without a value means SmolLM2-135M (`config.hf_repo`). `--chat` uses the model's own chat
template; on a base model (which has none) it warns and continues text instead.

### HTTP API (`serve.py`)

```bash
python serve.py --hf Qwen/Qwen3-4B-Instruct-2507 --chat
curl -s localhost:8000/complete -d '{"prompt": "Name three prime numbers."}'
```

### Which model?

Measured on an M4 Max (64 GB) with myllm's own code:

| model | download | speed (short chat) | good for |
|-------|----------|--------------------|----------|
| `HuggingFaceTB/SmolLM2-135M` | 270 MB | fast | seeing a base model continue text; it loops easily |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | 270 MB | fast | the smallest chat model: well-formed, often wrong |
| `Qwen/Qwen3-0.6B` | 1.5 GB | ~170 tok/s | watching a model **think** (`<think>` shown dimmed) |
| `Qwen/Qwen3-4B-Instruct-2507` | 8 GB | ~46 tok/s | **real chat**: good answers, no thinking mode |
| `Qwen/Qwen3-4B`, `Qwen/Qwen3-8B` | 8 / 16 GB | untested | thinking *and* strong answers (8B: untied head) |

Speed falls as the conversation grows (Qwen3-0.6B: ~70 tok/s at 4,000 tokens of context),
because every new token attends to the whole history.

**Naming:** models without a suffix are usually **base** models (pretraining only: they continue
documents), and `-Instruct` ones are **post-trained** to chat. Qwen3 is the exception: `Qwen3-0.6B`
is the chat model and `Qwen3-0.6B-Base` the base one. When in doubt, the files decide: a model
with a `chat_template` was trained to chat.

---

## 2. How it fits together

```
hf.py        download -> config.json -> Config -> GPT (model.py) <- *.safetensors, renamed
             tokenizer.json -> bpe.HFTokenizer
             tokenizer_config.json + generation_config.json -> ChatFormat (template, stop ids)
chat.py      the conversation loop on top of hf.load_hf
sample.py    --hf: the existing generation CLI, now for pretrained models too
serve.py     --hf: the existing HTTP API, now for pretrained models too
```

A trained model is just an architecture plus a dictionary of named arrays. If our architecture
does the same math, loading is a matter of putting every array in the right slot, which
`hf.HF_TO_MYLLM` (a rename table) does. The tokenizer and the chat format are read from the
model's own files, so the model sees exactly the token ids and the markup it was trained on.

---

## 3. What changed compared to the baseline myllm

### Step 1: SmolLM2, the first pretrained model (branch `hf-smollm2`)

SmolLM2-135M is a plain Llama, which `model.py` already almost was. It needed:

**Three config settings** (`config.py`, used in `model.py`). Their defaults keep the old
behaviour, so existing checkpoints load unchanged:

| setting | why |
|---------|-----|
| `bias` | our Linear layers had biases; Llama-family models have none |
| `norm_eps` | the RMSNorm epsilon must match the model's (`rms_norm_eps`) exactly |
| `ffn_hidden` | the SwiGLU width is stated by the model (`intermediate_size`), not derived |

**`hf.py` (new)**: downloads the files with plain `urllib`, translates `config.json` into our
`Config` (refusing anything we don't implement, such as RoPE scaling), and renames the tensors.
The only change beyond renaming: HF stores K and V as two matrices, and our attention uses one fused
`kv_proj`, so they're stacked. `load_weights(strict=True)` plus a "every HF tensor used" check
guarantee that nothing is left with random values. No transposes are needed: MLX and PyTorch store
Linear weights the same way. And no RoPE changes: our "rotate half" layout is what HF Llama
checkpoints use.

**`bpe.HFTokenizer` (new)**: reads `tokenizer.json`. It is a subclass of our own `BPETokenizer` and
runs **the same merge loop**. That works because the merged token ids in these files increase
in merge order, which is exactly the "earliest merge first" rule myllm already used. Around the
loop it adds what a GPT-2-style tokenizer has:
- special tokens (`<|endoftext|>`, `<|im_start|>`) matched literally;
- a regex pre-split into word-ish chunks, so merges never cross word boundaries;
- GPT-2's byte↔printable-character table (why vocab entries look like `Ġthe`; `Ġ` is a space).

`read_pipeline` accepts only the pipeline stages it implements and fails loudly on others (such as
Llama-2's `Metaspace`/byte-fallback), instead of loading fine and quietly producing wrong ids.

**`sample.py` / `serve.py`**: a `--hf [REPO]` flag. Streaming output now goes through
`StreamDecoder`, which holds tokens back until they form complete UTF-8 characters, so a character
split across tokens (a thin space, CJK text, emoji) no longer prints as `��`.

### Step 2: Qwen3 and chat (branch `qwen3-chat`)

**Architecture.** Qwen3 is a Llama plus two things `model.py` almost had:

| difference | change |
|------------|--------|
| **QK-Norm**: RMSNorm on each head's Q and K before scoring | already `use_qk_norm`; its `q_norm`/`k_norm` weights are now mapped |
| **head size independent of the width** (16 heads × 128 on a 1024-wide model) | new `Config.head_dim`; `q_proj` projects into `n_head*head_dim`, `proj` maps back |
| **untied output head** (Qwen3-8B and up) | new `Config.tie_embeddings`; `False` adds a separate `lm_head` |
| embedding padded past the vocab (151,936 rows, 151,669 tokens) | the vocab size comes from `config.json`, not the tokenizer |
| weights split over several files (1.7B and up) | `download` reads `model.safetensors.index.json` and fetches every shard |

**Tokenizer.** `tokenizer.json` is a dump of the `tokenizers` library's pipeline:
normalizer → pre_tokenizer → model → decoder. `HFTokenizer` now reads it generically:
- the **NFC normalizer** (one stdlib `unicodedata` call);
- every pre-tokenizer stage as "isolate the matches of pattern P", covering GPT-2's pattern
  (SmolLM2), one chunk per digit (SmolLM2), and Qwen3's `Split`, whose regex ships in the file;
- the patterns are compiled with the **`regex`** package for their `\p{L}`/`\p{N}` classes. That
  also replaced the earlier stdlib approximation, so both tokenizers are now exact.

**Chat format (`hf.ChatFormat`)**: reads two more files.
- `tokenizer_config.json` → `chat_template`, a **Jinja** program that turns the message list into
  the exact markup the model was fine-tuned on. It's rendered the way `transformers` does it: a
  sandboxed environment, `trim_blocks`/`lstrip_blocks`, and the `raise_exception` helper.
- `generation_config.json` → the **stop token ids** (a list: `<|im_end|>` and `<|endoftext|>`) and the
  authors' recommended sampling (Qwen3: temperature 0.6, top-k 20, top-p 0.95), used as defaults.

`sample.py --chat` and `serve.py --chat` use it too (`StopStreamer` now accepts several stop
strings). A model without a template is a base model, and `--chat` says so.

**`chat.py` (new)**: the multi-turn conversation. The model has no memory, so every turn:
1. render the **whole** message list through the template;
2. tokenize and generate until a stop id;
3. append the reply to the list.

Details that matter:
- **Thinking mode.** With thinking on, the *model* writes `<think>…</think>` before the answer
  (shown dimmed). With `/no_think`, the *template* writes an empty, already closed block itself,
  so the model goes straight to the answer. There's no switch inside the model; the template puts
  words in its mouth.
- **History rewriting.** The template strips old reasoning from earlier replies, so the model only
  re-reads its previous *answers*. A reply cut off mid-reasoning (token limit, Ctrl-C) is closed
  before it's stored; otherwise the half-finished reasoning would pose as an answer and derail
  later turns.
- **Thinking support is read from the template** (does it accept `enable_thinking`?), not from
  the vocab: Qwen3-4B-Instruct-2507 has a `<think>` token but never thinks.
- The reply never runs past the context window; `generate` would otherwise silently drop the start
  of the conversation, system prompt included.

**Inference memory and speed (`model.py`).** These also apply to myllm's own models:

| change | effect (Qwen3-0.6B) |
|--------|---------------------|
| **chunked prefill** (`GPT._prefill`, `cfg.prefill_chunk` = 512): the prompt is read into the KV cache 512 tokens at a time | our longhand attention builds a score matrix per head; whole-prompt memory grows ∝ T², chunked ∝ chunk·T. 4,000-token prompt: **52 GB → 2.5 GB** peak, identical results |
| **RoPE in the activations' dtype**: the angles are still computed in float32, but applied in Q/K's dtype | before, the float32 tables silently promoted Q/K, the attention scores and the whole **KV cache** to float32. Now it stays bf16: decoding **~2× faster** (74 → 168 tok/s short, 13 → 70 tok/s at 4k context) |

**New dependencies:** `regex` and `jinja2`, imported only by `bpe.HFTokenizer`, `hf.py` and
`chat.py`; listed in `requirements.txt`.

---

## 4. How we know it's right

Every check compares against an independent implementation, not against itself:

| check | reference | result |
|-------|-----------|--------|
| token ids (prose, code, digits, CJK, emoji, decomposed Unicode, special tokens) | HF `tokenizers` | identical, SmolLM2 and Qwen3 |
| logits, float32 | `mlx-lm`'s own Llama/Qwen3 code | max difference ~2e-4, same top token at every position |
| logits, bf16 | `mlx-lm` | differ only by rounding (~96% same top token) |
| KV-cache and chunked prefill paths | a single full forward pass | match (chunked: bit-identical) |
| untied `lm_head` path | the tied model, with the head copied | match |
| rendered chat prompts (multi-turn, system prompt, thinking on/off) | `transformers` `apply_chat_template` | byte-identical |
| behaviour | `mlx_lm.generate` on SmolLM2 | the same loops when decoding greedily, the same token counts |

SmolLM2-135M's next-token loss on TinyStories text is ~2.2 nats (perplexity ~9). A random model
would score ln(49152) ≈ 10.8.

---

## 5. Things worth knowing (learned along the way)

- **Small base models loop.** Attention is good at copying from its own context ("induction
  heads"), and a 135M model has little else to say. Greedy decoding locks into an exact loop;
  sampling still re-quotes itself. A mild `--repetition_penalty 1.1` helps; 1.3 pushes it into
  gibberish, because the penalty also hits `the`, `.` and spaces.
- **Fluent is not correct.** SmolLM2-135M-Instruct writes nicely formatted, confidently wrong code.
  Size buys knowledge; post-training buys format.
- **The tokenizer files are layered**: `tokenizer.json` (or the older `vocab.json` + `merges.txt`)
  is the *algorithm*; `tokenizer_config.json` says how *this model* uses it (stop token, chat
  template). In `tokenizer.json`, `vocab` lists the tokens and `merges` the ordered recipe:
  17 special + 235 byte tokens + 48,900 merges = SmolLM2's 49,152.
- **`Ġ` is a space, and it belongs to the following word**: `" the"` and `"the"` are different
  tokens. Unicode spaces are UTF-8 bytes like any other: NBSP is `Âł`; rarer ones split into
  pieces such as `âĢ` + `ī` (which spells "AGI", hidden in a thin space).
- **Correct isn't the same as efficient.** The first Qwen3 version was numerically perfect and still
  used 52 GB for a long prompt. Readable code hides costs that only measurement shows.

---

## 6. Limitations and next steps

- **Prompt caching**: each chat turn re-reads the whole conversation. Keeping the KV cache of the
  shared prefix between turns would make long chats respond instantly. (The template rewrites old
  turns, so the shared prefix must be computed, not assumed.)
- **A pre-allocated KV cache**: concatenating the cache every step copies it, which is part of why
  speed falls with context length.
- **`/prompt` shows only the input**. A version with the reply appended, and a `/history` view of
  what the model will see next turn, would make the history rewriting visible.
- **Not supported yet**: RoPE scaling (Llama 3.1+), sliding-window attention, SentencePiece-style
  tokenizers (Llama 2, Gemma), Qwen3 MoE models (our MoE runs every expert for every token), and
  **Qwen3.5 / 3.6**, whose layers are mostly *linear attention* (Gated DeltaNet: a recurrent state
  instead of a KV cache). That would be the next big lesson.
