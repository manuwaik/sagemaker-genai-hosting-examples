# EmbeddingGemma-300m on SageMaker — standard DLC vs. TEI

[`google/embeddinggemma-300m`](https://huggingface.co/google/embeddinggemma-300m) is a
300M-parameter text embedding model (768-dim, Matryoshka-truncatable to 512/256/128) — a
strong fit for classification over an **open/evolving label set**: embed once per message,
compare against cached label/prototype vectors, so cost is O(1) in the number of labels
(vs. O(labels) forward passes for a cross-encoder NLI classifier).

## Notebook

[`embeddinggemma-300m-dlc-vs-tei.ipynb`](embeddinggemma-300m-dlc-vs-tei.ipynb) deploys the
model twice on the same instance type (`ml.g6.xlarge`) and benchmarks the two serving stacks
head-to-head:

| Arm | Container | Batching model |
|---|---|---|
| `hf-dlc` | [HuggingFace PyTorch Inference DLC](https://aws.github.io/deep-learning-containers/reference/available_images/#huggingface-pytorch-inference-gpu) | one request per worker; client batches padded to longest sequence |
| `tei` | [HuggingFace Text Embeddings Inference DLC](https://aws.github.io/deep-learning-containers/reference/available_images/#huggingface-text-embeddings-inference-gpu) | continuous batching with token packing (FlashAttention varlen) — no pad tokens |

Benchmarks run over a mixed-length corpus (heavy-tailed, like real message traffic):

1. **Latency vs. client batch size** (single stream, 1→32 texts/request)
2. **Aggregate throughput vs. client concurrency** (1 text/request, 1→32 clients)
3. **$/1M embeddings** at each arm's peak measured throughput

## Why varying sequence lengths decide this comparison

Transformer encoder inference is memory-bandwidth bound. A padded batch moves (and
attends over) bytes for pad tokens that carry no information; with a heavy-tailed length
distribution a batch of 32 can be well over half padding. TEI concatenates concurrent
sequences into one flat token tensor with a `cu_seqlens` offsets array, so a batch costs
exactly its real tokens. Under concurrency the standard DLC plateaus at
`workers / latency` while TEI keeps folding requests into shared forward passes.

## Notes

- The model is **gated** — accept the license on the model page; the notebook prompts for
  an HF token (DLC arm bakes weights into the archive; TEI arm downloads at startup —
  TEI reads `HF_TOKEN`, not `HUGGING_FACE_HUB_TOKEN`).
- **Version floors, both load-bearing:**
  - DLC arm needs **transformers ≥ 4.56** (use the `transformers5.5.3` image tag) —
    older versions load EmbeddingGemma with *causal* instead of bidirectional attention
    and produce silently wrong embeddings. The notebook's parity check catches this.
  - TEI arm needs **TEI ≥ 1.8.1** (Gemma3 support); the newest SageMaker TEI DLC ships 1.8.2.
- **Dtype:** EmbeddingGemma does not support fp16 (activations overflow → NaN); the DLC
  handler loads bfloat16, matching TEI.
- Image URIs are resolved via `sagemaker.core.image_uris.retrieve`, which needs
  **sagemaker ≥ 3.16** for the 5.5.3 DLC tag, and which knows TEI's per-region ECR
  accounts (they differ by region — e.g. `354813040037` in ap-northeast-1,
  `257758044811` in us-east-2).
- A CPU TEI image exists (`tei-cpu`) and is a legitimate option for relaxed-latency paths —
  the retrieve call is included (commented) in the notebook.
