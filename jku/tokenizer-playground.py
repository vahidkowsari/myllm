"""
Playground for tokenizers.

run from the root of the repo with:
pyenv activate myllm
python3 -m jku.tokenizer-playground
"""

from pprint import pprint

from tokenizers import Tokenizer


t = Tokenizer.from_file("hf_models/HuggingFaceTB--SmolLM2-135M/tokenizer.json")
print(t.to_str(pretty=True)[:500])     # the same JSON, regenerated from the object

print('input text "hello, world\\n"')

print("encoded tokens:")
pprint(t.encode("hello, world\n").tokens)
print("encoded token ids:")
pprint(t.encode("hello, world\n").ids)

token_ids = t.encode("hello, world\n").ids

print("decoded text:")
pprint(t.decode(t.encode("hello, world\n").ids))  # the same string, regenerated from the ids

print(f"vocab size: {t.get_vocab_size()}")
print(f"token for id {token_ids[0]} is {t.id_to_token(token_ids[0])}")
