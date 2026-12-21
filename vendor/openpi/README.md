# OpenPI JAX source subset

Source: [Physical-Intelligence/openpi, 215abfb217dbac7d5f1273282331b9b1866c0479](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi).

The repository includes the JAX Pi0/Pi0.5 model, Gemma, SigLIP, LoRA and their shared utilities. See [LICENSE](LICENSE) and [LICENSE_GEMMA.txt](LICENSE_GEMMA.txt). Weights, tokenizers, datasets and the upstream trainer are distributed separately.

Local changes remove Torch-specific dependencies and methods in models/model.py, shared/array_typing.py and shared/image_tools.py. In models/pi0.py the dummy test configuration uses a small vision encoder. Optional hooks condition the action suffix in training and sampling and expose the hidden states and flow time for auxiliary training. KinChord-VLA adds joint tokens to the prefix through [route_a/prefix.py](../../route_a/prefix.py) and implements its action-expert wrapper in [route_a/model.py](../../route_a/model.py).
