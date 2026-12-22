"""Local-only Ollama adapter. All generated text is treated as data."""

import json, base64, time, io, logging
from pathlib import Path
import requests
from PIL import Image

URL = "http://127.0.0.1:11434/api/"
usage = []


def available(model):
    """Check the local model list without loading a model or following redirects."""
    try:
        with requests.Session() as session:
            session.trust_env = False
            reply = session.get(URL + "tags", timeout=2, allow_redirects=False)
            if reply.status_code != 200:
                return False
            return any(
                row.get("name") in (model, model + ":latest")
                for row in reply.json()["models"]
            )
    except (requests.RequestException, KeyError, ValueError, TypeError, AttributeError):
        return False


def post(endpoint, payload, timeout=480):
    with requests.Session() as session:
        session.trust_env = False
        response = session.post(
            URL + endpoint, json=payload, timeout=timeout, allow_redirects=False
        )
        if not response.ok:
            raise RuntimeError("Local Ollama error: " + response.text[:400])
        return response.json()


def ask(prompt, model="qwen3-vl:4b", images=None, max_tokens=1500, schema=None):
    if ":cloud" in model or "-cloud" in model:
        raise ValueError("Choose a local model")
    prompt = prompt.replace("<|", "‹|").replace("[img-", "[image-")
    encoded = []
    for file in images or []:
        with Image.open(file) as im:
            buf = io.BytesIO()
            im.thumbnail((1568, 1568))
            im.convert("RGB").save(buf, format="JPEG", quality=93)
            encoded.append(base64.b64encode(buf.getvalue()).decode())
    message = dict(role="user", content=prompt)
    if encoded:
        message["images"] = encoded
    payload = dict(
        model=model,
        messages=[message],
        stream=False,
        think=False,
        options=dict(num_ctx=24576, num_predict=max_tokens, temperature=0, seed=123),
        keep_alive="5m",
    )
    if schema:
        payload["format"] = schema
    started = time.perf_counter()
    # The thinking edition needs an explicit closed thought prefix for constrained output.
    if model == "qwen3-vl:4b":
        payload.pop("messages")
        payload.update(
            raw=True,
            images=encoded,
            prompt="<|im_start|>user\n"
            + "".join(f"[img-{i}]" for i in range(len(encoded)))
            + prompt
            + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        )
        result = post("generate", payload)
        output = result["response"]
    else:
        result = post("chat", payload)
        output = result["message"]["content"]
    usage.append(
        dict(
            model=model,
            images=len(encoded),
            input=result.get("prompt_eval_count"),
            output=result.get("eval_count"),
            seconds=round(result.get("total_duration", 0) / 1e9, 3),
            client_s=round(time.perf_counter() - started, 3),
            load_s=round(result.get("load_duration", 0) / 1e9, 3),
            inference_s=round(
                (result.get("prompt_eval_duration", 0) + result.get("eval_duration", 0))
                / 1e9,
                3,
            ),
        )
    )
    if not output.strip() or result.get("done_reason") == "length":
        raise ValueError("Local answer empty or exceeded output limit")
    return output.strip()
