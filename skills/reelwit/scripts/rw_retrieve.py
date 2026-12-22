"""Local text ranking with a cached quantized multilingual sentence encoder."""

import hashlib
import os
from pathlib import Path
import numpy as np


def ranked(query, items, root, literal):
    if not items:
        return []
    q = " ".join(query.casefold().split())
    if not q:
        raise ValueError("Empty search")
    text = [r["text"] for r in items]
    exact = np.asarray([q in " ".join(t.casefold().split()) for t in text])
    if literal:
        return [items[i] for i in np.flatnonzero(exact)[:8]]
    import onnxruntime as ort
    from tokenizers import Tokenizer

    base = Path(os.environ.get("REELWIT_ENCODER", Path.home() / ".cache/vup-models"))
    model = base / "model_quantized.onnx"
    tok = Tokenizer.from_file(str(base / "tokenizer.json"))
    tok.enable_padding(pad_id=1, pad_token="<pad>")
    tok.enable_truncation(max_length=128)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 3
    session = ort.InferenceSession(
        str(model), sess_options=opt, providers=["CPUExecutionProvider"]
    )

    def embed(batch):
        tokens = tok.encode_batch(batch)
        features = {
            "input_ids": [t.ids for t in tokens],
            "attention_mask": [t.attention_mask for t in tokens],
            "token_type_ids": [t.type_ids for t in tokens],
        }
        values = {
            i.name: np.asarray(features[i.name], dtype=np.int64)
            for i in session.get_inputs()
        }
        hidden = session.run(None, values)[0]
        pooled = (hidden * values["attention_mask"][:, :, None]).sum(
            axis=1, dtype=np.float32
        )
        return pooled / np.clip(
            np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9, None
        )

    identity = (str(model), model.stat().st_mtime_ns, text)
    key = hashlib.sha256(repr(identity).encode()).hexdigest()
    file = root / ("search-" + key + ".npy")
    if not file.exists():
        matrix = np.concatenate(
            [embed(text[i : i + 16]) for i in range(0, len(text), 16)]
        )
        np.save(file, matrix)
    matrix = np.load(file, allow_pickle=False)
    score = matrix @ embed([query])[0] + 0.15 * exact
    return [
        dict(items[i], rank=round(float(score[i]), 4))
        for i in np.argsort(-score)[:8]
        if score[i] > 0
    ]
