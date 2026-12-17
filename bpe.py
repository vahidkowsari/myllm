"""
bpe.py — a tiny, readable Byte-Pair Encoding tokenizer (in the spirit of Karpathy's minbpe).

The char tokenizer in data.py uses one token per character: maximally transparent, but it
means the model spends its whole context window on individual letters. Real LLMs use *subword*
tokenizers, and BPE is the classic one. The idea is dead simple:

    1. Start with the raw bytes of the text (256 possible byte values = the base vocab).
    2. Find the most frequent adjacent pair of tokens and MERGE it into a single new token.
    3. Repeat until you reach the target vocab size.

So common chunks like "the", " and", "ing" become single tokens, and one token now covers
several characters — the same block_size suddenly sees much more text.

We work at the BYTE level (vocab starts at the 256 byte values) so *any* text encodes without
an "unknown token", and decoding is just gluing bytes back together. This is exactly how GPT-2's
tokenizer works underneath, minus the regex pre-splitting and the special tokens.
"""
import json
import re


def get_stats(ids):
    """Count how often each adjacent pair of token ids occurs. {(a, b): count}."""
    counts = {}
    for a, b in zip(ids, ids[1:]):
        counts[(a, b)] = counts.get((a, b), 0) + 1
    return counts


def merge(ids, pair, new_id):
    """Return a copy of `ids` with every occurrence of `pair` replaced by the single `new_id`."""
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    """
    Byte-level BPE. After `train`, it holds:
      merges: {(a, b): new_id}  the learned merges, IN THE ORDER they were learned (this order
              is what `encode` replays — earliest merges take priority).
      vocab:  {id: bytes}       what each token id expands to, for decoding.
    """

    def __init__(self):
        self.merges = {}                                   # (a, b) -> new_id
        self.vocab = {i: bytes([i]) for i in range(256)}   # the 256 base byte tokens

    @property
    def vocab_size(self):
        return len(self.vocab)

    def train(self, text: str, vocab_size: int):
        """Learn merges from `text` until the vocab reaches `vocab_size` (>= 256)."""
        assert vocab_size >= 256, "byte-level BPE needs at least the 256 base byte tokens"
        ids = list(text.encode("utf-8"))
        for i in range(vocab_size - 256):
            stats = get_stats(ids)
            if not stats:
                break                                      # text fully merged into one token
            pair = max(stats, key=stats.get)              # the most frequent adjacent pair
            new_id = 256 + i
            ids = merge(ids, pair, new_id)                 # collapse it everywhere
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
        return self

    def encode(self, text: str) -> list[int]:
        """Text -> token ids. Repeatedly apply the EARLIEST-learned merge that still matches."""
        return self._apply_merges(list(text.encode("utf-8")))

    def _apply_merges(self, ids: list[int]) -> list[int]:
        """The BPE encoding loop on a list of base token ids (shared with HFTokenizer)."""
        while len(ids) >= 2:
            stats = get_stats(ids)
            # Among the pairs currently present, pick the one we learned first (lowest new_id).
            # `inf` for pairs we never merged makes them lose the min().
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break                                      # nothing left to merge
            ids = merge(ids, pair, self.merges[pair])
        return ids

    def decode(self, ids) -> str:
        """Token ids -> text. Glue each token's bytes together, then UTF-8 decode."""
        data = b"".join(self.vocab[int(i)] for i in ids)
        return data.decode("utf-8", errors="replace")     # replace any split multibyte char

    # --- serialization (so train.py can save it and sample.py can rebuild it) ----------------

    def to_meta(self) -> dict:
        # Just the merge list in order; the vocab is reconstructable from it. Each entry is
        # [a, b, new_id] meaning "tokens a,b merge into new_id".
        return {"type": "bpe",
                "merges": [[a, b, nid] for (a, b), nid in self.merges.items()]}

    @classmethod
    def from_meta(cls, meta: dict):
        tok = cls()
        for a, b, nid in meta["merges"]:                   # replay merges in saved order
            tok.merges[(a, b)] = nid
            tok.vocab[nid] = tok.vocab[a] + tok.vocab[b]
        return tok


# --- loading a PRETRAINED BPE: the Hugging Face / GPT-2 "byte-level" tokenizer --------------------
#
# A trained model only works with the exact tokenizer it was trained with: token id 1234 must mean
# the same chunk of text to us as it did during its training. Hugging Face ships that tokenizer as
# `tokenizer.json`. Underneath it is the SAME algorithm as BPETokenizer above (bytes, then replay
# merges earliest-first); it just adds three practical layers on top:
#
#   1. a regex PRE-SPLIT: text is first cut into word-ish chunks (" the", " cat", ".", "\n") and
#      BPE runs inside each chunk separately, so a merge can never glue the end of one word to
#      the start of the next. (SmolLM2 also cuts every digit into its own chunk: "2024" -> 2,0,2,4.)
#   2. a printable spelling of bytes: tokenizer.json stores tokens as *strings*, so GPT-2 maps
#      each of the 256 byte values to a visible unicode character (a space becomes "Ġ", a newline
#      "Ċ"). That's why HF vocab entries look like "Ġthe". We undo the mapping to get raw bytes.
#   3. SPECIAL tokens like "<|endoftext|>" / "<|im_start|>" that are matched literally and never
#      split by BPE.


def bytes_to_unicode() -> dict[int, str]:
    """
    GPT-2's byte -> printable character table. The 188 bytes that are already visible
    characters ('!'..'~', '¡'..'¬', '®'..'ÿ') map to themselves; the other 68 (control chars,
    space, ...) are shifted up to code points 256+ so every byte has a visible, unique spelling.
    E.g. byte 32 (space) -> 'Ġ' (chr 288), byte 10 (newline) -> 'Ċ' (chr 266).
    """
    keep = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) \
        + list(range(ord("®"), ord("ÿ") + 1))
    table, shift = {}, 0
    for b in range(256):
        if b in keep:
            table[b] = chr(b)
        else:
            table[b] = chr(256 + shift)
            shift += 1
    return table


# The GPT-2 pre-split pattern, with one stdlib substitution. The original uses \p{L} ("any
# letter") and \p{N} ("any number"), which needs the third-party `regex` module; with Python's
# `re` we spell letter as [^\W\d_] ("a word char that isn't a digit or underscore") and number
# as \d. Identical for ordinary text; it can differ on exotic unicode numerals.
_LETTER, _NUMBER = r"[^\W\d_]", r"\d"
GPT2_SPLIT = re.compile(
    r"'s|'t|'re|'ve|'m|'ll|'d"                      # common English contractions
    rf"| ?{_LETTER}+"                               # a word, with its leading space
    rf"| ?{_NUMBER}+"                               # a number, with its leading space
    rf"| ?(?:(?!{_LETTER}|{_NUMBER})[^\s])+"         # punctuation / symbols
    r"|\s+(?!\S)"                                   # trailing whitespace (not before a word)
    r"|\s+"                                         # any other whitespace
)


class HFTokenizer(BPETokenizer):
    """
    A pretrained byte-level BPE read from a Hugging Face `tokenizer.json` (GPT-2 / Llama-3 /
    SmolLM / Qwen style). It fills in the same `merges` and `vocab` tables BPETokenizer learns
    in train(), so encoding each chunk is literally BPETokenizer.encode — we only add the
    pre-split and special tokens around it.

    One subtlety: BPETokenizer.encode applies the merge with the LOWEST new id first, which
    assumes merged ids were handed out in merge order. That holds for HF tokenizers trained
    this way (SmolLM2's are strictly increasing), and from_file checks it.
    """

    @staticmethod
    def check_pipeline(spec: dict) -> bool:
        """
        tokenizer.json describes a whole pipeline (normalizer -> pre_tokenizer -> model ->
        decoder), and other tokenizers plug different stages in: Llama-2 uses "Metaspace" ("▁"
        instead of "Ġ") with byte_fallback, BERT uses WordPiece, many add a normalizer. Any of
        those would LOAD fine here and then quietly produce wrong ids, so we accept only the
        stages this class implements, and fail loudly on anything else.
        Returns whether the pre-tokenizer isolates digits (SmolLM2: yes).
        """
        model = spec["model"]
        assert model["type"] == "BPE", f"model {model['type']!r}: only BPE is implemented"
        assert not model.get("byte_fallback"), "byte_fallback BPE (Llama-2 style) not implemented"
        assert not model.get("continuing_subword_prefix") and not model.get("end_of_word_suffix")
        assert spec.get("normalizer") is None, f"normalizer {spec['normalizer']} not implemented"
        assert (spec.get("decoder") or {}).get("type") == "ByteLevel", "decoder must be ByteLevel"

        pre = spec.get("pre_tokenizer") or {}
        stages = pre["pretokenizers"] if pre.get("type") == "Sequence" else [pre]
        split_digits = False
        for stage in stages:
            if stage.get("type") == "Digits" and stage.get("individual_digits"):
                split_digits = True
            elif stage.get("type") == "ByteLevel" and stage.get("use_regex", True) \
                    and not stage.get("add_prefix_space"):
                pass                                     # = GPT2_SPLIT + the byte table
            else:
                raise AssertionError(f"pre_tokenizer stage {stage} is not implemented")
        assert stages and stages[-1].get("type") == "ByteLevel", "expected a ByteLevel pre-split"
        return split_digits

    @classmethod
    def from_file(cls, path: str):
        with open(path, "r", encoding="utf-8") as f:
            spec = json.load(f)
        split_digits = cls.check_pipeline(spec)         # refuse pipelines we don't implement
        tok = cls()
        str_to_id = spec["model"]["vocab"]              # {"Ġthe": 260, ...} printable spelling
        byte_of = {ch: b for b, ch in bytes_to_unicode().items()}   # 'Ġ' -> 32, inverse table

        # vocab: id -> raw bytes, by undoing the printable spelling character by character.
        tok.vocab = {i: bytes(byte_of[ch] for ch in s) for s, i in str_to_id.items()
                     if all(ch in byte_of for ch in s)}
        # Special tokens are stored as plain text ("<|endoftext|>"), not byte-spelled.
        tok.special = {t["content"]: t["id"] for t in spec.get("added_tokens", [])}
        for text, i in tok.special.items():
            tok.vocab[i] = text.encode("utf-8")
        # The 256 base tokens: raw byte value -> its token id. (Unlike BPETokenizer, where byte b
        # is simply id b, a pretrained vocab puts them wherever it likes — here ids 17..251.)
        tok.byte_id = {byte_of[s]: i for s, i in str_to_id.items() if len(s) == 1}

        # merges: "Ġ t" means tokens "Ġ" and "t" combine into the token "Ġt".
        for m in spec["model"]["merges"]:
            a, b = m.split(" ") if isinstance(m, str) else m     # newer files store [a, b]
            tok.merges[(str_to_id[a], str_to_id[b])] = str_to_id[a + b]
        order = list(tok.merges.values())
        assert all(x < y for x, y in zip(order, order[1:])), \
            "merged ids are not in merge order; BPETokenizer.encode's priority rule would break"

        tok.split_digits = split_digits
        if tok.special:                                  # longest first, so no prefix steals
            names = sorted(tok.special, key=len, reverse=True)
            tok.special_re = re.compile("(" + "|".join(map(re.escape, names)) + ")")
        else:
            tok.special_re = None
        return tok

    def _encode_chunk(self, chunk: str) -> list[int]:
        """BPE inside one pre-split chunk: bytes -> base token ids -> replay merges."""
        ids = [self.byte_id[b] for b in chunk.encode("utf-8") if b in self.byte_id]
        return self._apply_merges(ids)                   # the exact loop BPETokenizer uses

    def encode(self, text: str) -> list[int]:
        """Text -> ids: peel off special tokens, pre-split the rest, BPE each chunk."""
        parts = self.special_re.split(text) if self.special_re else [text]
        ids = []
        for part in parts:
            if part in self.special:
                ids.append(self.special[part])           # e.g. "<|im_start|>" -> 1, as-is
                continue
            if self.split_digits:                        # "in 2024" -> "in ", "2","0","2","4"
                pieces = re.split(r"(\d)", part)
            else:
                pieces = [part]
            for piece in pieces:
                for chunk in GPT2_SPLIT.findall(piece):
                    ids.extend(self._encode_chunk(chunk))
        return ids

    # decode() is inherited unchanged: glue each token's bytes together, then UTF-8 decode.

    @property
    def vocab_size(self):
        return max(self.vocab) + 1


if __name__ == "__main__":
    # Quick demo: train a small BPE on a snippet and show the compression vs. raw bytes.
    sample = "the cat sat on the mat. the cat ate the rat. " * 20
    tok = BPETokenizer().train(sample, vocab_size=300)
    ids = tok.encode("the cat sat on the mat.")
    print(f"vocab size : {tok.vocab_size}")
    print(f"text bytes : {len('the cat sat on the mat.'.encode())}")
    print(f"bpe tokens : {len(ids)}  -> {ids}")
    print(f"round-trip : {tok.decode(ids)!r}")
