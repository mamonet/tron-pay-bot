# local-ai-stack

A toolkit for standing up a complete local AI environment on a single CUDA
workstation. Early scaffold.

GPU setup and verification, Hugging Face model serving with quantization so large
models fit on one card, a small inference API, and an agent example on top. Takes a
fresh high-end machine and turns it into a working, optimised local AI box, with the
practical parts (drivers, GPU memory, model loading, throughput) handled deliberately.

```
python setup/check_gpu.py
python serve/api.py --model <hf-model-id> --quant 4bit
```

Python, CUDA, Hugging Face transformers, 4-bit/8-bit quantization. Linux / WSL2.
