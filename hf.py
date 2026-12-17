"""
hf.py — run a PRETRAINED Hugging Face model through OUR model.py.

Everything else in this repo trains its own (tiny) model. This file does the opposite: it
downloads a model someone else trained on trillions of tokens — by default SmolLM2-135M — and
loads its weights straight into the GPT class from model.py. No conversion step, no extra
checkpoint file: the HF `model.safetensors` is read directly and renamed in memory.

    python hf.py                                   # download (once) + a short demo generation
    python hf.py --prompt "The capital of France is"
    python sample.py --hf -i                       # the same model in the interactive REPL

Why does this work at all? Because model.py is already a Llama-style transformer (RoPE,
RMSNorm, SwiGLU, GQA, tied embeddings), and SmolLM2 IS a Llama. A trained model is nothing but
(1) an architecture and (2) a big dictionary of named arrays. If our architecture does the same
math, all we need is to put every array in the right slot. Concretely, three things:

  1. CONFIG   — read the HF config.json and fill in our Config (width, depth, heads, ...).
  2. WEIGHTS  — rename each HF tensor to our parameter name (see HF_TO_MYLLM below). The one
                non-rename: HF stores K and V as two matrices, we fuse them into one `kv_proj`.
  3. TOKENIZER — the model's ids only mean anything with ITS tokenizer: bpe.HFTokenizer reads
                tokenizer.json (the same BPE algorithm as our bpe.py, plus a regex pre-split).

One thing that matters but needs no code: RoPE comes in two layouts — rotate dimension pairs
(0,1),(2,3),... ("interleaved", the original paper) or rotate the first half against the second
half ("rotate_half"). Our apply_rope uses halves, which is also what HF Llama checkpoints are
stored for (config "rope_interleaved": false). Use the wrong one and the weights load fine but
the model produces fluent-looking garbage — a nice example of "same shapes, different math".
"""
import argparse
import json
import os
import urllib.request

import mlx.core as mx

from bpe import HFTokenizer
from config import Config, config
from model import GPT
from sample import StreamDecoder

# Chat format. A base model just continues text; an *instruction-tuned* one (e.g.
# SmolLM2-135M-Instruct) was fine-tuned on conversations written in a fixed markup, "ChatML",
# and only behaves like an assistant if we wrap the prompt the same way. It is the very same idea
# as sft.py's PROMPT_TEMPLATE, just a different convention. <|im_start|>/<|im_end|> are special
# tokens (ids 1 and 2), and the model ending its turn with <|im_end|> is our signal to stop.
CHAT_TEMPLATE = ("<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n"
                 "<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n")
CHAT_STOP = "<|im_end|>"

# The three files a model needs. (Bigger models split the weights into several
# model-0000x-of-0000y.safetensors shards; a 135M model fits in one.)
HF_FILES = ["config.json", "tokenizer.json", "model.safetensors"]


def download(repo: str, cache_dir: str = config.hf_cache_dir) -> str:
    """
    Fetch the model files from the Hugging Face Hub into cache_dir/<repo>/ (once) and return
    that folder. Plain stdlib HTTP: every file of a public repo is a URL of the form
    https://huggingface.co/<repo>/resolve/main/<file>.
    """
    folder = os.path.join(cache_dir, repo.replace("/", "--"))
    os.makedirs(folder, exist_ok=True)
    for name in HF_FILES:
        path = os.path.join(folder, name)
        if os.path.exists(path):
            continue
        url = f"https://huggingface.co/{repo}/resolve/main/{name}"
        print(f"downloading {url}")

        def progress(blocks, block_size, total):
            step = max(total // 50, 1)                   # redraw ~every 2%
            done = min(blocks * block_size, total)
            if total > 10_000_000 and (done // step) != ((done - block_size) // step):
                print(f"\r  {done/1e6:6.1f} / {total/1e6:.1f} MB", end="", flush=True)

        urllib.request.urlretrieve(url, path + ".part", reporthook=progress)
        os.replace(path + ".part", path)              # rename only once complete
        print()
    return folder


def config_from_hf(hf: dict) -> Config:
    """
    Translate a HF Llama config.json into our Config. Every field the math depends on must be
    copied exactly — guess one wrong (say rms_norm_eps or rope_theta) and the model still runs,
    just measurably worse, which is the hardest kind of bug to notice.
    """
    supported = {"llama"}
    assert hf["model_type"] in supported, f"model_type {hf['model_type']!r} not supported yet"
    assert not hf.get("rope_scaling"), "RoPE scaling (e.g. Llama-3.1) is not implemented"
    assert not hf.get("rope_interleaved", False), "only rotate-half RoPE is implemented"
    assert hf.get("hidden_act", "silu") == "silu", "model.MLP is a SwiGLU (silu gate)"
    assert hf.get("tie_word_embeddings", False), "model.py ties the LM head to token_emb"
    return Config(
        n_embd=hf["hidden_size"],                        # 576 for SmolLM2-135M
        n_layer=hf["num_hidden_layers"],                 # 30 blocks
        n_head=hf["num_attention_heads"],                # 9 query heads (head_dim = 64)
        n_kv_head=hf.get("num_key_value_heads", hf["num_attention_heads"]),  # 3 -> GQA
        ffn_hidden=hf["intermediate_size"],              # 1536
        rope_base=float(hf.get("rope_theta", 10000.0)),  # 100000 — longer-range position code
        norm_eps=hf.get("rms_norm_eps", 1e-6),
        bias=hf.get("attention_bias", False),            # Llamas have no biases
        block_size=min(hf.get("max_position_embeddings", 2048), config.hf_max_context),
        dropout=0.0,                                     # inference only
        dtype=hf.get("torch_dtype", "float32"),          # stored as bfloat16
    )


# HF tensor name (per layer i) -> our parameter name. Read this as the whole "conversion":
# the two models have the same parts, the people who wrote them just named them differently.
HF_TO_MYLLM = {
    "model.embed_tokens.weight":                  "token_emb.weight",
    "model.norm.weight":                          "ln_f.weight",
    "model.layers.{i}.input_layernorm.weight":    "blocks.{i}.ln1.weight",
    "model.layers.{i}.self_attn.q_proj.weight":   "blocks.{i}.attn.q_proj.weight",
    # k_proj + v_proj -> kv_proj is handled separately below (a concatenation, not a rename)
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
            out[ours.format(i=i)] = take(hf_name.format(i=i))

    for i in range(cfg.n_layer):
        # Our attention computes K and V with ONE matmul, kv_proj, whose output is then split in
        # half: first half = K, second half = V (see CausalSelfAttention.__call__). Stacking HF's
        # k_proj rows on top of v_proj rows reproduces exactly that:
        #   k_proj (n_kv_head*hd, C) ++ v_proj (n_kv_head*hd, C) -> kv_proj (2*n_kv_head*hd, C)
        k = take(f"model.layers.{i}.self_attn.k_proj.weight")
        v = take(f"model.layers.{i}.self_attn.v_proj.weight")
        out[f"blocks.{i}.attn.kv_proj.weight"] = mx.concatenate([k, v], axis=0)

    # A tied model needs no separate output matrix (some files still include a copy of it).
    used.add("lm_head.weight")
    leftover = set(hf_weights) - used
    assert not leftover, f"HF tensors we don't know where to put: {sorted(leftover)[:5]}"
    return out


def load_hf(repo: str = config.hf_repo):
    """Download (if needed) and build (model, tokenizer) from a HF repo. Inference-ready."""
    folder = download(repo)
    with open(os.path.join(folder, "config.json"), "r", encoding="utf-8") as f:
        cfg = config_from_hf(json.load(f))
    tokenizer = HFTokenizer.from_file(os.path.join(folder, "tokenizer.json"))

    # Build OUR model with their shape (randomly initialized for a moment)...
    model = GPT(cfg, vocab_size=tokenizer.vocab_size)
    # ...then overwrite every parameter with the trained values. mx.load reads safetensors
    # natively. strict=True makes MLX check that we filled EVERY parameter with an array of the
    # right shape — a missing or mis-shaped tensor fails loudly here instead of silently later.
    hf_weights = mx.load(os.path.join(folder, "model.safetensors"))
    model.load_weights(list(map_weights(hf_weights, cfg).items()), strict=True)
    mx.eval(model.parameters())
    model.eval()
    print(f"loaded {repo}: {model.num_params()/1e6:.1f}M params, {cfg.n_layer} layers, "
          f"n_embd={cfg.n_embd}, heads={cfg.n_head} (kv={cfg.n_kv_head}), "
          f"vocab={tokenizer.vocab_size}, dtype={cfg.dtype}")
    return model, tokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default=config.hf_repo)
    p.add_argument("--prompt", default="Once upon a time, there was a little robot who")
    p.add_argument("--tokens", type=int, default=80)
    p.add_argument("--temperature", type=float, default=0.7)
    args = p.parse_args()

    model, tok = load_hf(args.repo)
    ids = tok.encode(args.prompt)
    print(f"prompt -> {len(ids)} tokens: {[tok.decode([i]) for i in ids]}\n")
    print(args.prompt, end="", flush=True)
    eos = tok.special.get("<|endoftext|>")             # the base model's "document ends here"
    text_of = StreamDecoder(tok.decode).push             # never print half a character

    def show(t):
        if t == eos:
            return True                                  # stop instead of starting a new document
        print(text_of(t), end="", flush=True)
        return False

    model.generate(mx.array(ids)[None], args.tokens, temperature=args.temperature, top_k=40,
                   on_token=show)
    print()


if __name__ == "__main__":
    main()
