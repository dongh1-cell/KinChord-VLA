"""Pi05 input adapter for Route A. Prompt formatting follows the vendored OpenPI revision."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import jax.numpy as jnp
import sentencepiece
from openpi.models.model import Observation
from openpi.shared.image_tools import resize_with_pad

from .data import window
from .environment import TASK_PROMPT

TOKEN_FILE = Path(__file__).resolve().parents[1]/".cache/paligemma_tokenizer.model"
DIGEST = "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"


def tokenizer():
    if not TOKEN_FILE.exists():
        with urlopen("https://storage.googleapis.com/big_vision/paligemma_tokenizer.model",timeout=60) as r:
            data = r.read()
        if sha256(data).hexdigest() != DIGEST:
            raise ValueError("Unexpected tokenizer digest")
        TOKEN_FILE.parent.mkdir(exist_ok=True)
        TOKEN_FILE.write_bytes(data)
    data = TOKEN_FILE.read_bytes()
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("Tokenizer checksum mismatch")
    return sentencepiece.SentencePieceProcessor(model_proto=data)


def prompt_ids(processor, state, task=TASK_PROMPT):
    bins = np.digitize(state, np.linspace(-1,1,257)[:-1])-1
    text = task.strip().replace("_"," ").replace("\n"," ")
    prompt = f"Task: {text}, State: {' '.join(map(str,bins))};\nAction: "
    ids = processor.encode(prompt, add_bos=True)
    if len(ids) > 200:
        raise ValueError("Prompt exceeds pi05 token budget")
    return np.pad(np.array(ids,np.int32),(0,200-len(ids))), np.arange(200)<len(ids)


class Adapter:
    def __init__(self, audit, *, task=TASK_PROMPT):
        if audit["action_horizon"] != 20 or audit["action_space"] != "delta_6joints_abs_gripper":
            raise ValueError("Expected 20-step delta actions with absolute gripper")
        self.processor = tokenizer()
        self.task = task
        self.bounds = {}
        for name in ("actions","state"):
            lo, hi = (np.array(audit["stats"][name][k]) for k in ("q01","q99"))
            if lo.shape != (7,) or hi.shape != (7,) or not np.all(hi>lo):
                raise ValueError(f"Invalid quantiles for {name}")
            self.bounds[name] = lo, hi-lo+1e-6

    def normalize(self, x, name):
        lo, span = self.bounds[name]
        return ((x-lo)*2/span-1).astype(np.float32)

    def decode(self, normalized, state):
        lo, span = self.bounds["actions"]
        u = (np.asarray(normalized)[...,:7]+1)*span/2 + lo
        u[...,:6] += np.asarray(state)[...,None,:6]
        return u

    def observe(self, state, overview, wrist):
        normalized = self.normalize(state,"state")
        ids, valid = prompt_ids(self.processor,normalized,self.task)
        images, masks = {}, {}
        for name, image in [("base_0_rgb",overview),("left_wrist_0_rgb",wrist),
                            ("right_wrist_0_rgb",None)]:
            if image is not None and image.dtype != np.uint8:
                raise ValueError("Expected RGB uint8")
            pixels = np.zeros_like(overview) if image is None else image
            images[name] = resize_with_pad(jnp.asarray(pixels[None]),224,224).astype(jnp.float32)/127.5-1
            masks[name] = jnp.asarray([image is not None])
        return Observation(images=images,image_masks=masks,
                           state=jnp.asarray(np.pad(normalized,(0,25))[None]),
                           tokenized_prompt=jnp.asarray(ids[None]),
                           tokenized_prompt_mask=jnp.asarray(valid[None]))

    def example(self, data, t, *, image_t=None):
        # Phase 3 keeps ten history rows before the first stored RGB frame.
        i = t if image_t is None else image_t
        obs = self.observe(data["state"][t],data["overview"][i],data["wrist_d405"][i])
        history, a, y, valid = window(data,t)
        values = self.normalize(a,"actions")
        # Hold the last real target for suffix attention; exclude the padded
        # times from both losses. A zero physical command would create a jump.
        values[~valid] = values[valid.sum()-1]
        actions = np.pad(values, ((0,0),(0,25)))
        return (obs,jnp.asarray(actions[None]),tuple(jnp.asarray(v[None]) for v in history),
                jnp.asarray(y[None]),jnp.asarray(valid[None]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("demo",type=Path)
    p.add_argument("audit",type=Path)
    args = p.parse_args()
    adapter = Adapter(json.loads(args.audit.read_text(encoding="utf8")))
    with np.load(args.demo) as d:
        for t in [0,16,len(d["sent"])-1]:
            obs, a, hist, y, valid = adapter.example(d,t)
            u = adapter.decode(a[0], d["state"][t])
            n = int(valid.sum())
            np.testing.assert_allclose(u[:n],d["sent"][t:t+n],atol=1e-4,rtol=1e-6)
            print(t,"tokens",int(obs.tokenized_prompt_mask.sum()),"valid steps",n,
                  "actions",a.shape,"velocity",y.shape)
