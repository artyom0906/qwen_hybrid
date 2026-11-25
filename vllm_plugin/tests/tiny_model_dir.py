"""A served-model directory for the tiny test model: config.json (Qwen4Exp text config, architecture of this
plugin) and a byte-level tokenizer (ids 0..2 = bos / eos / pad, 3.. = bytes)."""
import json
import os

from hybrid_fa_vllm import ARCH
from hybrid_fa_vllm.backend import TINY


def make(path: str, dtype: str = "float32", max_len: int = 4096) -> str:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    os.makedirs(path, exist_ok=True)
    cfg = {**TINY, "model_type": "qwen4_exp_text", "architectures": [ARCH], "dtype": dtype,
           "max_position_embeddings": max_len}
    with open(os.path.join(path, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=1)
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {"<bos>": 0, "<eos>": 1, "<pad>": 2, **{c: i + 3 for i, c in enumerate(alphabet)}}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<bos>", eos_token="<eos>", pad_token="<pad>")
    fast.chat_template = ("{% for m in messages %}<{{ m['role'] }}>{{ m['content'] }}\n{% endfor %}"
                          "{% if add_generation_prompt %}<assistant>{% endif %}")
    fast.save_pretrained(path)
    return path
