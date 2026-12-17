"""
chat.py — a multi-turn chat with a pretrained instruction-tuned model, on OUR model.py.

    python chat.py                                    # Qwen3-0.6B (downloads ~1.5 GB once)
    python chat.py --repo Qwen/Qwen3-4B-Instruct-2507 # a much stronger chat model (~8 GB)
    python chat.py --show-prompt                      # print the exact text the model receives
    python chat.py --quantize 4                       # 4-bit weights: ~4x smaller, faster

Commands while chatting:
    /think  /no_think   turn Qwen3's reasoning ("thinking") mode on / off (hybrid models only)
    /system <text>      start over with a new system prompt
    /reset              forget the conversation
    /prompt             show the full prompt text of the last turn
    /quit               (or Ctrl-D) leave; Ctrl-C stops a reply mid-way

HOW A CHAT ACTUALLY WORKS. The model has no memory and no notion of "turns" — it only ever
continues a token sequence. A chat is an illusion we build around that, every single turn:

  1. keep the conversation as a list of messages: [{"role": "user", "content": "Hi"}, ...]
  2. render the WHOLE list through the model's chat template (hf.ChatFormat, Jinja) into one
     long text in the exact markup the model was fine-tuned on, ending with the opening of an
     assistant turn:   <|im_start|>user\\nHi<|im_end|>\\n<|im_start|>assistant\\n
  3. tokenize it and let GPT.generate continue it — the continuation IS the reply;
  4. stop when the model emits its end-of-turn token (<|im_end|>), append the reply to the
     list as {"role": "assistant", ...}, and wait for the next user message.

So each turn re-reads the entire conversation (step 3's "prefill"), which is why long chats get
slower to answer. Real engines avoid it by keeping the KV cache of the shared prefix between
turns ("prompt caching") — a possible next step here.

THINKING. Qwen3 can reason before answering: it writes <think> ... </think> first, then the
answer. We show the reasoning dimmed. The template drops old reasoning from the history, so the
model sees only its previous ANSWERS on later turns. /no_think makes the template pre-fill an
empty <think></think>, so the model skips straight to the answer.
"""
import argparse
import time

import mlx.core as mx

from config import config
from hf import load_hf
from sample import StreamDecoder, maybe_quantize

DIM, RESET = "\033[2m", "\033[0m"                       # ANSI: faint text, back to normal


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--repo", default=config.hf_chat_repo)
    p.add_argument("--system", default="", help="a system prompt (default: the template's own)")
    p.add_argument("--no_think", action="store_true", help="start with thinking mode off")
    p.add_argument("--max_tokens", type=int, default=4096, help="max tokens per reply")
    p.add_argument("--context", type=int, default=config.hf_max_context,
                   help="max conversation length in tokens (the KV cache grows with it)")
    p.add_argument("--temperature", type=float, default=None,
                   help="default: the model's generation_config.json (Qwen3: 0.6)")
    p.add_argument("--top_k", type=int, default=None, help="default: from the model (Qwen3: 20)")
    p.add_argument("--top_p", type=float, default=None, help="default: from the model (0.95)")
    p.add_argument("--repetition_penalty", type=float, default=1.0)
    p.add_argument("--quantize", type=int, default=0, choices=[0, 2, 3, 4, 6, 8])
    p.add_argument("--q_group_size", type=int, default=64)
    p.add_argument("--show_prompt", "--show-prompt", action="store_true",
                   help="print the full rendered prompt before every reply")
    args = p.parse_args()

    model, tok, chat = load_hf(args.repo, max_context=args.context)
    if not chat.template:
        raise SystemExit(f"{args.repo} has no chat template: it is a base model, not a chat "
                         f"model. Try sample.py --hf {args.repo} for text continuation.")
    maybe_quantize(model, args.quantize, args.q_group_size)

    # Sampling: the authors' recommendation from generation_config.json, unless overridden.
    s = chat.sampling
    temperature = args.temperature if args.temperature is not None else s.get("temperature", 0.7)
    top_k = args.top_k if args.top_k is not None else s.get("top_k", 0)
    top_p = args.top_p if args.top_p is not None else s.get("top_p", 0.0)
    gen_kwargs = dict(temperature=temperature, top_k=top_k or None, top_p=top_p or None,
                      repetition_penalty=args.repetition_penalty)

    # Thinking support comes in three flavours, all decided by the TEMPLATE (the <think> token
    # being in the vocab proves nothing — every Qwen3 has it):
    #   switchable (Qwen3-0.6B/4B/8B): the template reads `enable_thinking`;
    #   always     (Qwen3-*-Thinking-2507): the template itself opens the block — the prompt
    #              ends with "<think>\n", so the model starts mid-reasoning and only ever
    #              generates the closing </think>;
    #   never      (Qwen3-*-Instruct-2507): neither.
    can_think = "enable_thinking" in chat.template
    probe = chat.render([{"role": "user", "content": "hi"}]).rstrip()
    always_thinks = probe.endswith("<think>")
    think_open = tok.special.get("<think>")             # still used to dim any <think> output
    think_close = tok.special.get("</think>")
    thinking = can_think and not args.no_think

    def fresh(system):
        return [{"role": "system", "content": system}] if system else []

    system = args.system
    messages = fresh(system)
    last_prompt = ""
    print(f"sampling: temperature={temperature} top_k={top_k} top_p={top_p}"
          + (f" | thinking {'on' if thinking else 'off'} (/think, /no_think)" if can_think else "")
          + (" | thinking: always (built into this model)" if always_thinks else "")
          + " | /reset /system /prompt /quit")

    while True:
        try:
            line = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            return
        if not line:
            continue

        # --- commands ---
        if line in ("/quit", "/exit"):
            return
        if line in ("/think", "/no_think"):
            if always_thinks:
                print("(this model always thinks; use an -Instruct model for direct answers)")
            elif not can_think:
                print("(this model has no thinking mode)")
            else:
                thinking = line == "/think"
                print(f"(thinking {'on' if thinking else 'off'})")
            continue
        if line == "/reset":
            messages = fresh(system)
            print("(conversation cleared)")
            continue
        if line.startswith("/system"):
            system = line[len("/system"):].strip()
            messages = fresh(system)
            print(f"(new conversation, system prompt: {system!r})")
            continue
        if line == "/prompt":
            print(DIM + last_prompt + RESET)
            continue

        # --- one turn: render everything, tokenize, generate ---
        messages.append({"role": "user", "content": line})
        options = {"enable_thinking": thinking} if can_think else {}
        last_prompt = chat.render(messages, **options)
        ids = tok.encode(last_prompt)
        if args.show_prompt:
            print(DIM + last_prompt + RESET, end="")

        room = model.block_size - len(ids)              # tokens left in the context window
        if room < 16:
            messages.pop()
            print(f"(the conversation is {len(ids)} tokens, the context is {model.block_size}:"
                  f" /reset to start over, or raise --context)")
            continue

        reply_ids, text_of = [], StreamDecoder(tok.decode).push
        # Did the TEMPLATE already open a <think> block? Then the reply starts inside it.
        prefilled_think = last_prompt.rstrip().endswith("<think>")
        timing = {"start": time.perf_counter()}

        def on_token(t):
            if "first" not in timing:
                timing["first"] = time.perf_counter()    # prefill done: the prompt is "read"
            if t in chat.stop_ids:
                return True                              # end of turn
            reply_ids.append(t)
            if t == think_open:
                print(DIM, end="")
            print(text_of(t), end="", flush=True)
            if t == think_close:
                print(RESET, end="")
            return False

        print("assistant> " + (DIM if prefilled_think else ""), end="", flush=True)
        try:
            # Never past the context: GPT.generate would otherwise slide its window and silently
            # forget the start of the conversation (including the system prompt).
            model.generate(mx.array(ids)[None], min(args.max_tokens, room),
                           on_token=on_token, **gen_kwargs)
        except KeyboardInterrupt:
            print(" [stopped]", end="")
        print(RESET)

        # The reply joins the history; the template decides how to show it next turn (Qwen3
        # strips the <think> part of earlier replies). One trap: a reply cut off mid-reasoning
        # (max_tokens, Ctrl-C) has <think> but no </think>, and the template only strips CLOSED
        # blocks — the half-finished reasoning would then pose as the answer in the history and
        # derail the next turns. So we close it, and the template drops it as usual. (When the
        # template opened the block itself, the reply has no <think> of its own.)
        reply = tok.decode(reply_ids)
        in_think = think_open in reply_ids or prefilled_think
        if in_think and think_close not in reply_ids:
            reply += "\n</think>\n\n"
            hint = ", or /no_think" if can_think else ""
            print(f"{DIM}(cut off while thinking: raise --max_tokens{hint}){RESET}")
        messages.append({"role": "assistant", "content": reply})

        end = time.perf_counter()
        first = timing.get("first", end)
        n = len(reply_ids)
        decode_rate = (n - 1) / (end - first) if n > 1 and end > first else 0.0
        print(f"{DIM}[{len(ids)} prompt tokens read in {first - timing['start']:.2f}s | "
              f"{n} tokens at {decode_rate:.1f} tok/s | "
              f"context {len(ids) + n}/{model.block_size}]{RESET}")


if __name__ == "__main__":
    main()
