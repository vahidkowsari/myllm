"""
hf.py — run a PRETRAINED Hugging Face model through OUR model.py.

Everything else in this repo trains its own (tiny) model. This file does the opposite: it
downloads a model someone else trained on trillions of tokens — SmolLM2 or Qwen3 — and loads
its weights straight into the GPT class from model.py. No conversion step, no extra checkpoint
file: the HF `*.safetensors` files are read directly and renamed in memory.

    python hf.py                                   # SmolLM2-135M: download (once) + a demo
    python hf.py --repo Qwen/Qwen3-0.6B-Base --prompt "The capital of France is"
    python sample.py --hf -i                       # the same model in the interactive REPL
    python chat.py                                 # a multi-turn chat with Qwen3 (see chat.py)

Why does this work at all? Because model.py is already a Llama-style transformer (RoPE,
RMSNorm, SwiGLU, GQA, tied embeddings), and SmolLM2 IS a Llama; Qwen3 is a Llama plus QK-Norm.
A trained model is nothing but (1) an architecture and (2) a big dictionary of named arrays. If
our architecture does the same math, all we need is to put every array in the right slot.
Concretely:

  1. CONFIG    — read the HF config.json and fill in our Config (width, depth, heads, ...).
  2. WEIGHTS   — rename each HF tensor to our parameter name (see HF_TO_MYLLM below). The one
                 non-rename: HF stores K and V as two matrices, we fuse them into one `kv_proj`.
  3. TOKENIZER — the model's ids only mean anything with ITS tokenizer: bpe.HFTokenizer reads
                 tokenizer.json (the same BPE algorithm as our bpe.py, plus a regex pre-split).
  4. CHAT FORMAT (instruction-tuned models only) — tokenizer_config.json holds the conversation
                 markup as a Jinja template, generation_config.json the stop tokens and the
                 recommended sampling settings. See ChatFormat.

One thing that matters but needs no code: RoPE comes in two layouts — rotate dimension pairs
(0,1),(2,3),... ("interleaved", the original paper) or rotate the first half against the second
half ("rotate_half"). Our apply_rope uses halves, which is also what HF Llama/Qwen checkpoints
are stored for (config "rope_interleaved": false). Use the wrong one and the weights load fine
but the model produces fluent-looking garbage — a nice example of "same shapes, different math".
"""
import argparse
import json
import os
import urllib.error
import urllib.request

import mlx.core as mx

from bpe import HFTokenizer
from config import Config, config
from model import GPT
from sample import StreamDecoder


# --- 1. downloading -------------------------------------------------------------------------

def fetch(repo: str, name: str, folder: str, optional: bool = False) -> str | None:
    """
    Download one file of a HF repo into `folder` (once) and return its local path. Plain stdlib
    HTTP: every file of a public repo is at https://huggingface.co/<repo>/resolve/main/<file>.
    An optional file that doesn't exist returns None (remembered with a ".missing" marker so we
    don't ask the server again on every run).
    """
    path = os.path.join(folder, name)
    if os.path.exists(path):
        return path
    if os.path.exists(path + ".missing"):
        return None
    url = f"https://huggingface.co/{repo}/resolve/main/{name}"

    def progress(blocks, block_size, total):
        step = max(total // 50, 1)                       # redraw ~every 2%
        done = min(blocks * block_size, total)
        if total > 10_000_000 and (done // step) != ((done - block_size) // step):
            print(f"\r  {done/1e6:7.1f} / {total/1e6:.1f} MB", end="", flush=True)

    try:
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, path + ".part", reporthook=progress)
    except urllib.error.HTTPError as e:
        if e.code == 404 and optional:
            print("  (not in this repo)")
            open(path + ".missing", "w").close()
            return None
        if e.code in (401, 403):
            raise SystemExit(f"{repo} needs a login (a gated model); pick an open one") from e
        raise
    os.replace(path + ".part", path)                   # rename only once complete
    print()
    return path


def download(repo: str, cache_dir: str = config.hf_cache_dir) -> str:
    """
    Fetch everything a model needs into cache_dir/<repo>/ and return that folder:
      config.json, tokenizer.json              — always;
      tokenizer_config.json, generation_config.json — the chat format, if the repo has them;
      the weights: one model.safetensors, OR (bigger models) several shards listed in
      model.safetensors.index.json, which maps each tensor name to the shard file holding it.
    """
    folder = os.path.join(cache_dir, repo.replace("/", "--"))
    os.makedirs(folder, exist_ok=True)
    for name in ["config.json", "tokenizer.json"]:
        fetch(repo, name, folder)
    for name in ["tokenizer_config.json", "generation_config.json"]:
        fetch(repo, name, folder, optional=True)
    if not os.path.exists(os.path.join(folder, "model.safetensors")):
        index = fetch(repo, "model.safetensors.index.json", folder, optional=True)
        if index is None:
            fetch(repo, "model.safetensors", folder)
        else:
            with open(index, "r", encoding="utf-8") as f:
                shards = sorted(set(json.load(f)["weight_map"].values()))
            for name in shards:                          # e.g. model-00001-of-00002.safetensors
                fetch(repo, name, folder)
    return folder


def weight_files(folder: str) -> list[str]:
    """The safetensors file(s) holding the weights: one file, or the shards from the index."""
    single = os.path.join(folder, "model.safetensors")
    if os.path.exists(single):
        return [single]
    with open(os.path.join(folder, "model.safetensors.index.json"), "r", encoding="utf-8") as f:
        return [os.path.join(folder, n) for n in sorted(set(json.load(f)["weight_map"].values()))]


# --- 2. config ------------------------------------------------------------------------------

def config_from_hf(hf: dict) -> Config:
    """
    Translate a HF config.json into our Config. Every field the math depends on must be copied
    exactly — guess one wrong (say rms_norm_eps or rope_theta) and the model still runs, just
    measurably worse, which is the hardest kind of bug to notice.

    Supported: "llama" (SmolLM2, ...) and "qwen3". Qwen3 is a Llama with two twists, both of
    which model.py already has a knob for: QK-Norm (an RMSNorm on every head's Q and K before
    scoring — our use_qk_norm) and a head size chosen independently of the width (head_dim).
    """
    kind = hf["model_type"]
    assert kind in {"llama", "qwen3"}, f"model_type {kind!r} not supported yet"
    assert not hf.get("rope_scaling"), "RoPE scaling (e.g. Llama-3.1) is not implemented"
    assert not hf.get("rope_interleaved", False), "only rotate-half RoPE is implemented"
    assert not hf.get("use_sliding_window", False), "sliding-window attention not implemented"
    assert hf.get("hidden_act", "silu") == "silu", "model.MLP is a SwiGLU (silu gate)"
    return Config(
        n_embd=hf["hidden_size"],                        # SmolLM2-135M: 576   Qwen3-0.6B: 1024
        n_layer=hf["num_hidden_layers"],                 #               30                28
        n_head=hf["num_attention_heads"],                #               9                 16
        n_kv_head=hf.get("num_key_value_heads", hf["num_attention_heads"]),  # 3 / 8 -> GQA
        head_dim=hf.get("head_dim") or 0,                # (576/9 = 64)        128, not 1024/16
        ffn_hidden=hf["intermediate_size"],              #               1536              3072
        use_qk_norm=(kind == "qwen3"),
        tie_embeddings=hf.get("tie_word_embeddings", False),   # Qwen3-8B+ has its own head
        rope_base=float(hf.get("rope_theta", 10000.0)),  # 1e5 / 1e6 — longer-range position code
        norm_eps=hf.get("rms_norm_eps", 1e-6),
        bias=hf.get("attention_bias", False),            # neither has biases
        block_size=min(hf.get("max_position_embeddings", 2048), config.hf_max_context),
        dropout=0.0,                                     # inference only
        dtype=hf.get("torch_dtype", "float32"),          # stored as bfloat16
    )


# --- 3. weights -----------------------------------------------------------------------------

# HF tensor name (per layer i) -> our parameter name. Read this as the whole "conversion":
# the two models have the same parts, the people who wrote them just named them differently.
# Entries a model doesn't have are skipped (SmolLM2 has no q_norm/k_norm; tied models have no
# lm_head); load_weights(strict=True) then proves nothing we NEED was skipped.
HF_TO_MYLLM = {
    "model.embed_tokens.weight":                  "token_emb.weight",
    "model.norm.weight":                          "ln_f.weight",
    "lm_head.weight":                             "lm_head.weight",          # untied models only
    "model.layers.{i}.input_layernorm.weight":    "blocks.{i}.ln1.weight",
    "model.layers.{i}.self_attn.q_proj.weight":   "blocks.{i}.attn.q_proj.weight",
    # k_proj + v_proj -> kv_proj is handled separately below (a concatenation, not a rename)
    "model.layers.{i}.self_attn.q_norm.weight":   "blocks.{i}.attn.q_norm.weight",  # Qwen3
    "model.layers.{i}.self_attn.k_norm.weight":   "blocks.{i}.attn.k_norm.weight",  # Qwen3
    "model.layers.{i}.self_attn.o_proj.weight":   "blocks.{i}.attn.proj.weight",
    "model.layers.{i}.post_attention_layernorm.weight": "blocks.{i}.ln2.weight",
    "model.layers.{i}.mlp.gate_proj.weight":      "blocks.{i}.ffn.gate.weight",
    "model.layers.{i}.mlp.up_proj.weight":        "blocks.{i}.ffn.up.weight",
    "model.layers.{i}.mlp.down_proj.weight":      "blocks.{i}.ffn.down.weight",
}


def map_weights(hf_weights: dict, cfg: Config) -> dict:
    """
    Rename the HF tensors to our names. Returns {our_name: mx.array}.

    No transposes needed: MLX's nn.Linear stores its weight as (out_features, in_features),
    the same layout as PyTorch, which is what the safetensors file came from.
    """
    out, used = {}, set()

    def take(name):
        used.add(name)
        return hf_weights[name]

    for hf_name, ours in HF_TO_MYLLM.items():
        layers = range(cfg.n_layer) if "{i}" in hf_name else [None]
        for i in layers:
            if hf_name.format(i=i) in hf_weights:
                out[ours.format(i=i)] = take(hf_name.format(i=i))

    for i in range(cfg.n_layer):
        # Our attention computes K and V with ONE matmul, kv_proj, whose output is then split in
        # half: first half = K, second half = V (see CausalSelfAttention.__call__). Stacking HF's
        # k_proj rows on top of v_proj rows reproduces exactly that:
        #   k_proj (n_kv_head*hd, C) ++ v_proj (n_kv_head*hd, C) -> kv_proj (2*n_kv_head*hd, C)
        k = take(f"model.layers.{i}.self_attn.k_proj.weight")
        v = take(f"model.layers.{i}.self_attn.v_proj.weight")
        out[f"blocks.{i}.attn.kv_proj.weight"] = mx.concatenate([k, v], axis=0)

    if cfg.tie_embeddings:
        out.pop("lm_head.weight", None)                  # some tied files still carry a copy
    leftover = set(hf_weights) - used
    assert not leftover, f"HF tensors we don't know where to put: {sorted(leftover)[:5]}"
    return out


# --- 4. chat format -------------------------------------------------------------------------

class ChatFormat:
    """
    How to talk to an instruction-tuned model, read from the repo's own files:

      tokenizer_config.json   "chat_template": a Jinja program that turns a list of messages
                              ([{"role": "user", "content": "Hi"}, ...]) into the exact text the
                              model was fine-tuned on. Qwen3's is ~4 KB: system prompt, tool
                              calls, and its <think>...</think> reasoning blocks.
      generation_config.json  "eos_token_id": the token id(s) that end the model's turn (Qwen3:
                              <|im_end|> and <|endoftext|>), plus the authors' recommended
                              temperature / top_k / top_p.

    `template` is None for a base model: there is no conversation format to follow, which is
    the practical sign that a model was NOT instruction-tuned.
    """

    def __init__(self, folder: str, tokenizer: HFTokenizer):
        def read(name):
            path = os.path.join(folder, name)
            if not os.path.exists(path):
                return {}
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)

        tok_cfg, gen_cfg = read("tokenizer_config.json"), read("generation_config.json")
        self.template = tok_cfg.get("chat_template")
        self.bos_token = tok_cfg.get("bos_token")
        self.eos_token = tok_cfg.get("eos_token")
        if isinstance(self.eos_token, dict):             # older files: {"content": "..."}
            self.eos_token = self.eos_token.get("content")

        # Stop ids: generation_config's list (may hold several), plus the tokenizer's eos.
        ids = gen_cfg.get("eos_token_id", [])
        self.stop_ids = set(ids if isinstance(ids, list) else [ids])
        if self.eos_token in tokenizer.special:
            self.stop_ids.add(tokenizer.special[self.eos_token])

        # The authors' recommended sampling, used as defaults (0 / None = that filter off).
        self.sampling = {k: gen_cfg[k] for k in ("temperature", "top_k", "top_p") if k in gen_cfg}

        self._jinja = None
        if self.template:
            # Rendered the way `transformers` does it: a SANDBOXED Jinja environment (a template
            # is code that came from the internet), trim_blocks/lstrip_blocks so the {% %} tags
            # don't leave stray newlines, and the two helpers chat templates expect to exist.
            from datetime import datetime

            from jinja2.sandbox import ImmutableSandboxedEnvironment

            def raise_exception(message):
                raise ValueError(f"chat template error: {message}")

            env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                                extensions=["jinja2.ext.loopcontrols"])
            env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False, **kw)
            env.globals["raise_exception"] = raise_exception
            env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
            self._jinja = env.from_string(self.template)

    def render(self, messages: list[dict], **options) -> str:
        """
        The conversation so far -> the exact prompt text. add_generation_prompt=True appends the
        opening of the assistant's turn ("<|im_start|>assistant\\n"), so the model's next tokens
        ARE its reply. Extra options go to the template (Qwen3: enable_thinking=False).
        """
        assert self._jinja is not None, "this model has no chat template (a base model?)"
        return self._jinja.render(messages=messages, add_generation_prompt=True,
                                  bos_token=self.bos_token or "", eos_token=self.eos_token or "",
                                  **options)


# --- putting it together --------------------------------------------------------------------

def load_hf(repo: str = config.hf_repo, max_context: int | None = None):
    """
    Download (if needed) and build (model, tokenizer, chat_format) from a HF repo.
    `max_context` overrides config.hf_max_context (the block_size we allow).
    """
    folder = download(repo)
    with open(os.path.join(folder, "config.json"), "r", encoding="utf-8") as f:
        hf_cfg = json.load(f)
    cfg = config_from_hf(hf_cfg)
    if max_context:
        cfg.block_size = min(max_context, hf_cfg.get("max_position_embeddings", max_context))
    tokenizer = HFTokenizer.from_file(os.path.join(folder, "tokenizer.json"))
    # The embedding table can be bigger than the tokenizer: Qwen3 has 151,669 tokens but 151,936
    # rows, padded to a GPU-friendly multiple. The rows past the last token are simply never used.
    vocab_size = hf_cfg.get("vocab_size", tokenizer.vocab_size)
    assert tokenizer.vocab_size <= vocab_size, "tokenizer has ids the model has no row for"

    # Build OUR model with their shape (randomly initialized for a moment — MLX is lazy, so the
    # random values are never actually computed before we replace them)...
    model = GPT(cfg, vocab_size=vocab_size)
    # ...then overwrite every parameter with the trained values. mx.load reads safetensors
    # natively. strict=True makes MLX check that we filled EVERY parameter with an array of the
    # right shape — a missing or mis-shaped tensor fails loudly here instead of silently later.
    hf_weights = {}
    for path in weight_files(folder):
        hf_weights.update(mx.load(path))
    model.load_weights(list(map_weights(hf_weights, cfg).items()), strict=True)
    mx.eval(model.parameters())
    model.eval()
    print(f"loaded {repo}: {model.num_params()/1e6:.1f}M params, {cfg.n_layer} layers, "
          f"n_embd={cfg.n_embd}, heads={cfg.n_head}x{cfg.head_dim or cfg.n_embd // cfg.n_head}"
          f" (kv={cfg.n_kv_head}), vocab={vocab_size}, context={cfg.block_size}, "
          f"dtype={cfg.dtype}")
    return model, tokenizer, ChatFormat(folder, tokenizer)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default=config.hf_repo)
    p.add_argument("--prompt", default="Once upon a time, there was a little robot who")
    p.add_argument("--tokens", type=int, default=80)
    p.add_argument("--temperature", type=float, default=0.7)
    args = p.parse_args()

    model, tok, chat = load_hf(args.repo)
    ids = tok.encode(args.prompt)
    print(f"prompt -> {len(ids)} tokens: {[tok.decode([i]) for i in ids]}\n")
    print(args.prompt, end="", flush=True)
    text_of = StreamDecoder(tok.decode).push             # never print half a character

    def show(t):
        if t in chat.stop_ids or t == tok.special.get("<|endoftext|>"):
            return True                                  # stop instead of starting a new document
        print(text_of(t), end="", flush=True)
        return False

    model.generate(mx.array(ids)[None], args.tokens, temperature=args.temperature, top_k=40,
                   on_token=show)
    print()


if __name__ == "__main__":
    main()
