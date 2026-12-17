"""
config.py — every knob in one place.

These defaults make a *small* model (~2.7M params) that trains in a few minutes on a laptop
on Apple-Silicon (MLX runs on the GPU via unified memory — no device juggling needed).
Raise the model-size numbers to make it smarter (and slower). That trade-off is the whole
story of LLM scaling, in miniature.
"""
from dataclasses import dataclass


@dataclass
class Config:
    # --- model shape ---------------------------------------------------------
    # block_size = context length = how many previous characters the model can
    # look at when predicting the next one.
    block_size: int = 128
    # n_embd = the width of the model: the size of each token's vector. Every
    # embedding, attention projection, and MLP works in this many dimensions.
    n_embd: int = 192
    # n_head = how many parallel attention "heads". n_embd must be divisible by it.
    n_head: int = 6
    # n_kv_head = number of KEY/VALUE heads. With n_kv_head == n_head this is ordinary
    # multi-head attention. Set it LOWER (must divide n_head) for Grouped-Query Attention:
    # several query heads share one K/V head, shrinking the KV cache at inference for a small
    # quality cost. Llama-2-70B, Mistral, Qwen, etc. all do this. Default = plain MHA.
    n_kv_head: int = 6
    # head_dim = the size of each attention head. 0 = the classic n_embd // n_head (the heads
    # exactly tile the model width). Some models choose it independently: Qwen3-0.6B has 16
    # heads of 128 on a 1024-wide model, i.e. attention runs in a 2048-wide space.
    head_dim: int = 0
    # n_layer = how many transformer blocks are stacked. Depth = reasoning steps.
    n_layer: int = 6
    # dropout = regularization; 0.0 is fine for this tiny dataset.
    dropout: float = 0.1
    # rope_base = the "theta" of Rotary Position Embeddings. Positions are encoded by
    # *rotating* each token's Q/K vectors by an angle proportional to its position (there is
    # no learned position table anymore). This base sets how fast the rotation frequencies
    # fall off across the head dimension; 10000 is the value used by GPT-NeoX/Llama/etc.
    rope_base: float = 10000.0
    # bias: whether the Linear layers (attention + feed-forward) have a learned bias vector added
    # after the matrix multiply. Our own models keep the classic default (True); most modern LLMs
    # (Llama, SmolLM, Qwen3, ...) drop biases entirely, so hf.py sets this False to match them.
    bias: bool = True
    # norm_eps: the tiny epsilon inside RMSNorm, x / sqrt(mean(x^2) + eps), that avoids dividing
    # by zero. 1e-5 is MLX's default; pretrained models specify their own (Qwen uses 1e-6), and
    # to reproduce their numbers exactly we have to use the same value.
    norm_eps: float = 1e-5
    # ffn_hidden: the feed-forward (SwiGLU) hidden width. 0 = derive it from n_embd with the
    # ~8/3*C rule (see model.MLP). A pretrained model's config states it outright
    # ("intermediate_size"), so hf.py sets it explicitly.
    ffn_hidden: int = 0
    # tie_embeddings: reuse the token-embedding matrix as the output (LM) head — saves
    # vocab*n_embd parameters. Our models always tie; some pretrained ones (Qwen3-8B+) don't.
    tie_embeddings: bool = True
    # prefill_chunk: at generation time the prompt is read into the KV cache this many tokens at
    # a time (model.GPT._prefill). Smaller = less peak memory for long prompts; no effect on
    # the results. Irrelevant for training.
    prefill_chunk: int = 512

    # --- attention tweaks (recent-paper experiments) -------------------------
    # use_qk_norm: RMSNorm each attention head's Query and Key vectors before computing Q·Kᵀ
    # (the "QK-Norm" trick, now standard in many 2024-25 models). It bounds the size of the
    # attention logits, which stops them blowing up and lets you train at a higher learning
    # rate without divergence. Cheap stability win; off by default to keep the base model plain.
    use_qk_norm: bool = False
    # use_softmax1: the "softmax-off-by-one" / quiet-attention tweak — add a phantom +1 to the
    # softmax denominator so every attention row is free to sum to LESS than 1, i.e. a token can
    # attend to "nothing". This drains the huge outlier activations that otherwise appear in a
    # few channels (which makes the model easier to quantize) and is how "attention sinks" form.
    use_softmax1: bool = False

    # --- scaling knobs (train a BIGGER model on the same laptop) ------------
    # dtype: the precision weights and compute use. "float32" is the safe default; "bfloat16"
    # halves memory and speeds up the matmuls, so you can fit/serve a model ~twice as big — at a
    # small precision cost. We keep the loss in float32 regardless (see model.GPT.__call__). NOTE:
    # this is a teaching simplification — production "mixed precision" also keeps a float32 master
    # copy of the weights for the optimizer; here the bf16 weights ARE the master copy.
    dtype: str = "float32"
    # use_grad_checkpoint: recompute each block's activations during backprop instead of storing
    # them (see model.GPT.__call__). Trades ~30% more compute for a big drop in memory — the lever
    # that lets a deep model train without running out of room. No effect at inference.
    use_grad_checkpoint: bool = False

    # --- mixture of experts (MoE) -------------------------------------------
    # When use_moe is True, each block's feed-forward becomes a SPARSE mixture of experts:
    # `n_experts` separate SwiGLU networks plus a tiny router that sends each token to its top
    # `n_experts_per_tok`. You get many experts' worth of parameters but pay (roughly) the
    # compute of only a few per token. Off by default — the dense SwiGLU is simpler to read.
    use_moe: bool = False
    n_experts: int = 4
    n_experts_per_tok: int = 2
    # Load-balancing aux loss weight: nudges the router to spread tokens across all experts
    # instead of collapsing onto one favorite. Added to the training loss only when use_moe.
    moe_aux_coef: float = 0.01

    # --- entropy-based ("entropix") sampling --------------------------------
    # An alternative to fixed temperature/top-k/top-p (sample.py --entropy). At each step we
    # measure the model's OWN uncertainty from the next-token distribution — its entropy (how
    # spread out it is) and varentropy (how spread out the *surprisal* is, i.e. is it torn
    # between a few sharp options or genuinely vague) — and adapt sampling to it: when the model
    # is confident we cool toward greedy; when it is uncertain we heat up. Makes uncertainty
    # visible and audible in the output. Thresholds/coeffs are in nats. See GPT._entropy_sample.
    ent_low: float = 0.6        # below this entropy AND vent_low varentropy -> just take argmax
    vent_low: float = 0.6
    ent_base_temp: float = 0.6  # temperature floor used when sampling (not in the greedy regime)
    ent_ent_coef: float = 0.3   # how much each nat of entropy heats the temperature
    ent_vent_coef: float = 0.3  # how much each nat of varentropy heats the temperature

    # --- training ------------------------------------------------------------
    batch_size: int = 64        # how many text chunks per gradient step
    learning_rate: float = 3e-4 # peak AdamW step size (after warmup)
    min_lr: float = 3e-5        # cosine-decay the LR down to this by the final step
    warmup_iters: int = 100     # linearly ramp the LR up from 0 over the first N steps
    max_iters: int = 5000       # total training steps
    eval_interval: int = 250    # how often to measure val loss
    eval_iters: int = 100       # how many batches to average for each loss estimate
    weight_decay: float = 0.1   # decoupled weight decay, applied to weight matrices only
    grad_clip: float = 1.0      # clip gradients to this norm (training stability)

    # --- tokenizer & data ----------------------------------------------------
    # "char" = one token per character (zero magic, tiny vocab). "bpe" = a small subword
    # tokenizer trained on the corpus (see bpe.py): one token ~ a few characters, so the same
    # block_size covers far more text. char is the default for transparency.
    tokenizer: str = "char"
    bpe_vocab_size: int = 1024          # target vocab size when tokenizer == "bpe"
    # bpe.py is the naive minbpe algorithm — O(corpus x merges) in pure Python — so training it on
    # a 20M+ char corpus is painfully slow. Like real tokenizers (GPT-2's BPE was NOT trained on
    # all of WebText), we LEARN the merges from a representative sample of this many chars, then
    # apply them to the whole corpus. Raise it for slightly better merges at the cost of time.
    bpe_train_chars: int = 1_000_000
    # Where the raw training text comes from. Swap this (and data_path) to train on something
    # else. Currently: TinyStories (valid split, ~22MB) — simple synthetic kids' stories that
    # a tiny model can actually learn to write coherently. The original Tiny Shakespeare lives
    # at https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
    data_url: str = (
        "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
        "TinyStoriesV2-GPT4-valid.txt"
    )
    # TRAIN ON YOUR OWN DATA: set data_dir to a folder and every text file under it (matching
    # data_glob) is concatenated into one corpus at data_path — no URL needed. This is the easy
    # path to a model that writes like *your* notes/code/docs. For real prose or code prefer the
    # BPE tokenizer (tokenizer="bpe"); char-level wastes the context window on a big corpus. When
    # data_dir is empty we fall back to data_url (the TinyStories demo).
    data_dir: str = ""                  # e.g. "./mydata" — leave empty to use data_url
    data_glob: str = "**/*.txt"         # which files under data_dir to include (recursive)

    # --- supervised fine-tuning (SFT / instruction tuning) ------------------
    # After pretraining (train.py), SFT teaches the base model to FOLLOW INSTRUCTIONS instead
    # of just continuing text. We build instruction/response pairs from the story corpus, wrap
    # them in a fixed template, and train only on the RESPONSE tokens (loss masking). See sft.py.
    sft_ckpt_path: str = "ckpt_sft.npz"     # fine-tuned weights (separate from the base ckpt)
    sft_meta_path: str = "ckpt_sft.json"
    sft_lr: float = 1e-4                     # smaller LR than pretraining — just a gentle nudge
    sft_iters: int = 2000                   # SFT needs far fewer steps than pretraining
    sft_warmup_iters: int = 50
    sft_max_pairs: int = 5000               # how many stories to turn into instruction pairs

    # --- multimodal vision demo (vision.py / train_mm.py / sample_mm.py) -----
    # A tiny IMAGE -> TEXT captioning demo bolted onto the SAME GPT. Images of simple colored
    # shapes are chopped into square PATCHES; each patch is projected to an n_embd vector
    # (PatchEmbed, the image analogue of the token embedding) and PREPENDED to the text tokens so
    # the transformer attends to image and text in ONE shared sequence. Loss is graded only on the
    # caption tokens — the exact same masking idea SFT uses. This is the whole "multimodal LLM"
    # trick in miniature: the blocks don't know some of their input vectors came from pixels.
    img_size: int = 24          # square image side in pixels (must be divisible by patch_size)
    patch_size: int = 8         # side of each square patch; (img_size/patch_size)^2 = #image "tokens"
    img_channels: int = 3       # RGB, so the shape's COLOR is visible to the model
    caption_len: int = 40       # fixed text length (chars) per example; the captions are short
    vision_ckpt_path: str = "ckpt_mm.npz"   # weights for the captioning model (GPT + PatchEmbed)
    vision_meta_path: str = "ckpt_mm.json"  # tokenizer + config sidecar, like the other ckpts
    vision_lr: float = 3e-4
    vision_iters: int = 1500    # the shape task is easy; this trains from scratch in ~2 min
    vision_warmup_iters: int = 50

    # --- bookkeeping ---------------------------------------------------------
    data_path: str = "tinystories.txt"  # raw training text
    # MLX saves model weights to a .npz; the tokenizer vocab + this config go in a
    # small human-readable .json sidecar (open it to literally see the vocabulary).
    ckpt_path: str = "ckpt.npz"         # trained weights
    meta_path: str = "ckpt.json"        # vocab + config, so sample.py can rebuild both
    seed: int = 1337

    # --- pretrained weights from Hugging Face (see hf.py) -------------------
    # Instead of training, download someone else's trained model and run it through OUR model.py.
    # Any small Llama-architecture checkpoint should work; SmolLM2-135M is the default.
    hf_repo: str = "HuggingFaceTB/SmolLM2-135M"
    hf_cache_dir: str = "hf_models"         # downloaded config/tokenizer/safetensors live here
    hf_max_context: int = 8192              # cap the context (block_size); KV cache grows with it
    hf_chat_repo: str = "Qwen/Qwen3-0.6B"   # default model for chat.py (instruction-tuned)


def medium() -> Config:
    """
    A scaled-up preset (~20-25M params vs. the ~2.7M default) for when you want the model to
    actually get *good* rather than just demonstrate the mechanics. It leans on the two scaling
    knobs above so it still fits a laptop: bfloat16 weights + gradient checkpointing. Expect
    training to take much longer than the default ~7 min.

    To use it, swap the last line of this file to `config = medium()` (or import and pass it
    yourself), then run `python train.py`. block_size is bigger too, so the model sees more
    context; with the BPE tokenizer (cfg.tokenizer="bpe") that reaches even further.
    """
    return Config(
        n_embd=512, n_head=8, n_kv_head=4, n_layer=8,   # wider + deeper
        block_size=256,                                  # longer context
        dtype="bfloat16",                                # half-precision weights -> fits in memory
        use_grad_checkpoint=True,                        # recompute activations -> fits in memory
        use_qk_norm=True,                                # stability matters more at this scale
        # tokenizer="bpe", bpe_vocab_size=2048,            # subwords: real tokens + far more context
        tokenizer="bpe", bpe_vocab_size=1024,            # subwords: real tokens + far more context
        batch_size=32,                                   # bigger model -> smaller batch to fit
        max_iters=20000, warmup_iters=400,               # more steps for the larger capacity
    )


# A single shared instance the other files import. Swap to `Config()` for the small default.
config = medium()
