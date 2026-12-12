"""Export all-MiniLM-L6-v2 to ONNX with mean pooling + L2 normalization built in (Day 17 setup, done by Claude).

The official ONNX (`onnx/model.onnx` on the Hub) returns `last_hidden_state`, one 384-float vector PER TOKEN:
128 tokens x 384 x 4 bytes = 196 KB per sentence. An embedding service returns ONE vector per sentence (1.5 KB),
so this export does the pooling inside the model. Run in WSL, from the repo root:

    ~/vllm-env/bin/python triton/export_minilm.py

Writes triton/model_repository/minilm/1/model.onnx (+ reference embeddings to check Triton's output against).
Needs `onnx` + `onnxscript`: installed into ~/onnx-extra (appended to sys.path, so ~/vllm-env's packages win).
"""
import os
import sys
from pathlib import Path

sys.path.append(os.path.expanduser("~/onnx-extra"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

SRC = os.path.expanduser("~/models/all-MiniLM-L6-v2")
OUT = Path(__file__).parent / "model_repository" / "minilm" / "1" / "model.onnx"


class Embed(torch.nn.Module):
    def __init__(self, bert):
        super().__init__()
        self.bert = bert

    def forward(self, input_ids, attention_mask, token_type_ids):
        h = self.bert(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)                   # padding tokens don't count
        e = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)                  # mean over the real tokens
        return torch.nn.functional.normalize(e, dim=-1)                # length 1: cosine = dot product


def main():
    tok = AutoTokenizer.from_pretrained(SRC)
    bert = AutoModel.from_pretrained(SRC, attn_implementation="eager").eval()
    model = Embed(bert).eval()
    s = ["Triton batches requests on the server.", "A short one.", "KV cache hit rate went up to 86 percent."]
    x = tok(s, padding="max_length", max_length=128, truncation=True, return_tensors="pt")
    args = (x["input_ids"], x["attention_mask"], x["token_type_ids"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        ref = model(*args).numpy()
        torch.onnx.export(model, args, str(OUT), input_names=["input_ids", "attention_mask", "token_type_ids"],
                          output_names=["embedding"], opset_version=17, dynamo=False,
                          dynamic_axes={n: {0: "batch", 1: "seq"} for n in ("input_ids", "attention_mask", "token_type_ids")}
                          | {"embedding": {0: "batch"}})
    np.savez(Path(__file__).parent / "reference.npz", sentences=np.array(s), embedding=ref,
             **{k: v.numpy() for k, v in x.items()})
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB); embedding {ref.shape}, |e| = {np.linalg.norm(ref, axis=1)}")
    print(f"cosine(0, 1) = {ref[0] @ ref[1]:.3f}, cosine(0, 2) = {ref[0] @ ref[2]:.3f}")


if __name__ == "__main__":
    main()
