# ComfyUI-QwenImageEdit-Reasoning

**Peek into the mind of Qwen-Image-Edit.** A drop-in replacement for ComfyUI's
`TextEncodeQwenImageEditPlus` that also surfaces the model's *internal*
"image description + edit plan" reasoning as readable text — and fixes the
garbled / word-salad output you otherwise get from Qwen2.5-VL on the GGUF
backend.

```
model says: The original image features a blue background with three geometric shapes:
a red circle on the left, a yellow square in the top right corner, and a green
square at the bottom right. The shapes are solid, flat colors with no texture or
gradient. To alter the image as per your instruction, I will change the background ...
```

---

## Why this exists

Qwen-Image-Edit's text encoder (Qwen2.5-VL) is prompted with a hidden system
template that asks it to (1) describe the input image and (2) explain how your
instruction should alter it. The normal encode node only consumes the resulting
**embeddings** and throws the reasoning text away.

This node runs the *same* tokenization, then actually **decodes** that hidden
reasoning into text. It is a genuine "peek" into how the model is thinking
about your edit — useful for debugging prompts, understanding model behavior,
or building explainable editing pipelines. It still outputs the normal
`CONDITIONING`, so you drop it in with zero changes downstream.

It also fixes two real bugs that make Qwen2.5-VL *generate* coherent text on the
GGUF backend (details below).

---

## The bug it fixes (root cause)

When you ask Qwen2.5-VL to *generate* text (instead of only encoding), you get
garbage — word-salad that ignores the image. Two root causes, both in
`comfy/text_encoders/llama.py`:

1. **Untied `lm_head` is missing (the main cause).**
   `Qwen25_7BVLI_Config.lm_head` defaults to `False`, so no real `lm_head`
   module is built. `BaseGenerate.logits` then falls back to the **tied**
   `token_embd` (embed_tokens) as the output projection. But Qwen2.5-VL-7B does
   **not** tie its embeddings: the GGUF ships a separate `output.weight`
   (measured `mean|embed - lm_head| ≈ 0.0153`, the same magnitude as the weights
   themselves). Wrong projection → every logit wrong → word-salad, independent of
   position.
2. **`generate` never passes 3-D MRoPE positions.**
   VL grounding needs the 3-D rotary position grid for image tokens. The working
   reference `Qwen3VLClipModel.generate` builds it explicitly; the Qwen2.5-VL
   path does not, so image tokens get 1-D sequential positions.

This node applies both fixes at runtime (no core edits):

* forces `lm_head=True` on `Qwen25_7BVLI` so the loader fills the real
  `output.weight`;
* dequantizes that untied weight **once** and overrides `transformer.logits`
  with a plain `F.linear` (this also sidesteps a GGML on-the-fly dequant shape
  bug during `generate`);
* builds the 3-D MRoPE `position_ids` and passes them to `transformer.generate`.

Empirically verified: the decoded text accurately describes the input image and
states the edit plan (see the example at the top).

---

## Prior art / similar projects

This node is **novel** in what it does (decoding the image-edit encoder's
internal reasoning). For context, related work found on GitHub:

| Project | What it does | Relation |
|---|---|---|
| [1038lab/ComfyUI-QwenVL](https://github.com/1038lab/ComfyUI-QwenVL) (818★) | Full Qwen-VL chat / image-understanding / video node, GGUF support | Different: a VLM chat node, not a reasoning peek |
| [MakkiShizu/ComfyUI-Qwen2_5-VL](https://github.com/MakkiShizu/ComfyUI-Qwen2_5-VL) | Qwen2.5-VL in ComfyUI | VLM inference, not edit-reasoning |
| [fredy-809/ComfyUI-QwenImageWanBridge](https://github.com/fredy-809/ComfyUI-QwenImageWanBridge) | Experimental Qwen-Image-Edit nodes (spatial tokens, multi-reference) — *also hit RoPE position-embedding fixes* | Closest neighbor; explores Qwen-Image-Edit internals but does not decode reasoning text |
| [lenML/comfyui_qwen_image_edit_adv](https://github.com/lenML/comfyui_qwen_image_edit_adv) | "Improved qwen image editing accuracy" | Same domain, different goal |
| [princepainter/ComfyUI-PainterQwenImageEdit](https://github.com/princepainter/ComfyUI-PainterQwenImageEdit) | Multi-image editing preserving Qwen's conditioning | Same domain |
| [Localsmile/ComfyUI-llamacpp-server](https://github.com/Localsmile/ComfyUI-llamacpp-server), [aruxdev-oss/comfyui-local-lm](https://github.com/aruxdev-oss/comfyui-local-lm) | Extract "reasoning/think" blocks from llama.cpp text LLMs | Conceptual ancestor of the "peek" idea, but for text LLMs, not the image-edit encoder |

A GitHub code search for `Qwen25_7BVLI_Config` returns only Comfy-Org/ComfyUI
core + forks/mirrors — **no custom node has published this lm_head / MRoPE fix**.

---

## Requirements

* ComfyUI **0.28.0+** (uses the `comfy_api.latest` node extension API).
* A **Qwen-Image-Edit** text encoder (`Qwen2.5-VL` based).
  * For **GGUF** models: install [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF)
    (required — this node reuses its `dequant` utilities). For safetensors / HF
    models the `lm_head` is a normal `nn.Linear` and dequant is not needed.
* Tested on Intel Arc (XPU) and CUDA.

---

## Installation

Clone into ComfyUI's `custom_nodes` and restart ComfyUI:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Log-Dog012/ComfyUI-QwenImageEdit-Reasoning.git
# only if you use GGUF Qwen2.5-VL models:
git clone https://github.com/city96/ComfyUI-GGUF.git
```

Then restart ComfyUI. The node appears under **model / conditioning / qwen image**
as **Qwen-Image-Edit Reasoning Peek**.

---

## Usage

1. Replace your `TextEncodeQwenImageEditPlus` node with **Qwen-Image-Edit
   Reasoning Peek** (identical inputs/outputs — it is a drop-in).
2. Wire the second output (`reasoning`, a string) to a preview / text widget, or
   feed it into a captioning / logging step.
3. Options:
   * **max_length** — how many new tokens of reasoning to decode (default 256).
   * **Sampling Mode** — `off` = greedy (deterministic), `on` = sampled (more
     natural language; exposes temperature / top_k / top_p / min_p /
     repetition_penalty / seed / presence_penalty).
   * **Debug Logging** — tick to emit token shapes, image-grounding status,
     generate params and decoded ids at DEBUG level. (Equivalent to launching
     ComfyUI with env `QWEN_REASONING_DEBUG=1`.)

The first output is the unchanged `CONDITIONING`, so the rest of your workflow
is untouched.

---

## How it works (technical)

* **Import-time patches (no core edits).** At module import (ComfyUI startup,
  before any clip loads) the node:
  * adds `stop_tokens` to `Qwen25_7BVLI_Config` (avoids an `AttributeError` in
    `transformer.generate` — see upstream PR #15033);
  * wraps `Qwen25_7BVLI.__init__` to inject `lm_head=True` so the real untied
    `output.weight` is loaded into the `lm_head` module.
* **Generate-time fixes.**
  * locates the inner Qwen2.5-VL `SDClipModel.transformer`;
  * builds embeds + image grid via `process_tokens` (bakes the image in);
  * constructs 3-D MRoPE `position_ids` and passes them to `transformer.generate`;
  * installs a real untied `lm_head` logits function (dequantized once) so the
    decoded text is coherent.
* If the inner model cannot be located, it gracefully falls back to
  `clip.generate()` + `clip.decode()`.

---

## VRAM / "second image OOM" note

The Qwen-Image-Edit DiT (~10–13 GB) stays resident after the first image. On a
~20 GB card, reloading the text encoder for a second generation can OOM under
ComfyUI's default "smart memory" (which only partially unloads the DiT).

Mitigation: launch ComfyUI with **`--disable-smart-memory`** (forces a full DiT
unload before reloading the text encoder; costs a slower reload per image). Or
run one image per session, or use a smaller text-encoder quant. This is a
workflow-level mitigation and does not require any code change.

---

## Relation to upstream ComfyUI (PRs)

* **PR #15033 — `stop_tokens` crash fix** (merged/under review at
  Comfy-Org/ComfyUI): adds `stop_tokens = [151643, 151645]` to
  `Qwen25_7BVLI_Config` so `transformer.generate` no longer raises
  `AttributeError`. This node applies the same value at runtime as a
  backport for older ComfyUI builds.
* **Planned follow-up PR — untied `lm_head`**: set
  `Qwen25_7BVLI_Config.lm_head = True` (plus the GGML dequant shape fix during
  `generate`) so Qwen2.5-VL produces coherent text *in core* — the higher-value
  fix behind this node. See the node's inline analysis for details.

---

## License

MIT — see [LICENSE](./LICENSE). Author: Log-Dog012.
