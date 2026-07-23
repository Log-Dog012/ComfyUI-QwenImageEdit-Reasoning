import math
import os
import logging
import importlib.util
import torch
import node_helpers
import comfy.utils
import comfy.model_management
from typing_extensions import override
from comfy_api.latest import ComfyExtension, io


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
# The node's logger is a child of ComfyUI's root logger and propagates to it,
# so the standard startup flag raises its level too:
#     python main.py --verbose DEBUG
# (app/logger.setup_logger sets the root logger level from --verbose and its
# handler level is 0, so DEBUG records from this logger are emitted as well.)
#
# Two EXTRA independent overrides raise ONLY this logger's own level:
#   1) env var QWEN_REASONING_DEBUG=1   (set before launching ComfyUI)
#   2) the node's "debug" checkbox        (per-run, toggle from the UI)
# We attach NO handler of our own, so there is never double printing.
logger = logging.getLogger("QwenImageEditReasoning")
_env = os.environ.get("QWEN_REASONING_DEBUG", "").strip().lower()
if _env in ("1", "true", "yes", "on", "debug"):
    logger.setLevel(logging.DEBUG)


def _id_len(ids):
    try:
        return len(ids)
    except Exception:
        return None


def _ensure_stop_tokens():
    """
    Runtime workaround for a core bug: `Qwen25_7BVLI_Config` lacks a
    `stop_tokens` attribute, which makes `transformer.generate()` (llama.py)
    crash with `AttributeError` when it falls back to
    `self.model.config.stop_tokens`.

    We add the attribute onto the *class* (not a core file) so every instance
    reads it. Idempotent. This is exactly the value every other Qwen config in
    llama.py already defines; it is harmless to normal conditioning because the
    encode path (`encode_from_tokens_scheduled`) never calls `transformer.generate`.
    """
    try:
        from comfy.text_encoders import llama
        cfg_cls = getattr(llama, "Qwen25_7BVLI_Config", None)
        if cfg_cls is not None and not hasattr(cfg_cls, "stop_tokens"):
            cfg_cls.stop_tokens = [151645, 151643]  # Qwen2.5-VL <|im_end|> / <|endoftext|>
            return True
    except Exception as e:
        logger.debug("stop_tokens class patch skipped: %s", e)
    return False


def _ensure_lm_head_enabled():
    """
    Runtime workaround for the ROOT CAUSE of garbled reasoning text.

    `Qwen25_7BVLI_Config.lm_head` defaults to False, so `Llama2_.__init__` never
    builds a real `lm_head` module. `BaseGenerate.logits` (llama.py) then falls
    back to the *tied* `token_embd` (embed_tokens) as the output projection. But
    Qwen2.5-VL-7B does NOT tie its embeddings: the GGUF ships a separate
    `output.weight` (verified: mean|embed - lm_head| ~= 0.0153, same magnitude as
    the weights themselves). Using the wrong projection makes every logit wrong
    -> word-salad, regardless of positions.

    `lm_head` is a *dataclass field*, so overriding the class attribute does NOT
    change the generated __init__ default. Instead we wrap `Qwen25_7BVLI.__init__`
    to inject `lm_head=True` into its config_dict *before* the inner `Llama2_` is
    built. Then the ComfyUI-GGUF loader (LLAMA_SD_MAP: output.weight ->
    lm_head.weight; sd.py: lm_head. -> model.lm_head.) fills the module with the
    real untied output.weight instead of discarding it.

    Must run at import time (before any Qwen2.5-VL clip is loaded). ComfyUI imports
    custom nodes at startup, before any workflow runs, so the ordering holds. This
    is a global patch: every Qwen2.5-VL load then keeps the ~300MB (quantized)
    output.weight even if reasoning is never decoded. That is the price of not
    editing a core file; the encode path never uses lm_head so quality is
    unchanged.
    """
    try:
        from comfy.text_encoders import llama
        cls = getattr(llama, "Qwen25_7BVLI", None)
        if cls is None or getattr(cls, "_reasoning_lm_head_patched", False):
            return False
        _orig_init = cls.__init__

        def _patched_init(self, config_dict, dtype, device, operations):
            try:
                cd = dict(config_dict)
                cd["lm_head"] = True
            except Exception:
                cd = config_dict
            _orig_init(self, cd, dtype, device, operations)

        cls.__init__ = _patched_init
        cls._reasoning_lm_head_patched = True
        logger.debug("patched Qwen25_7BVLI.__init__ to force lm_head=True")
        return True
    except Exception as e:
        logger.debug("lm_head enable patch skipped: %s", e)
    return False


# Apply the lm_head fix as early as possible (module import == ComfyUI startup),
# so it is in place before any Qwen2.5-VL text encoder is instantiated.
_ensure_stop_tokens()
_ensure_lm_head_enabled()


def _find_qwen_sdclip(clip):
    """Locate the inner Qwen2.5-VL SDClipModel (the one exposing .transformer)."""
    csm = getattr(clip, "cond_stage_model", None)
    if csm is None:
        return None
    # QwenImageTEModel exposes it as attribute "qwen25_7b".
    cand = getattr(csm, "qwen25_7b", None)
    if cand is not None and hasattr(cand, "transformer"):
        return cand
    # Fallback: scan attributes for something with a .transformer that can generate.
    for name in dir(csm):
        try:
            obj = getattr(csm, name)
        except Exception:
            continue
        if hasattr(obj, "transformer") and hasattr(getattr(obj, "transformer"), "generate"):
            return obj
    return None


def _build_mrope_position_ids(embeds_info, embeds, attention_mask):
    """
    Build the 3-D MRoPE position_ids for Qwen2.5-VL image tokens.

    Replicates `Qwen25_7BVLI.forward`'s construction (llama.py). `generate` calls
    the inner `Llama2_.forward` directly, bypassing that wrapper, so the image
    tokens would otherwise get 1-D sequential positions. VL grounding needs the
    3-D grid positions, exactly like the working `Qwen3VLClipModel.generate`
    passes them.
    """
    grid = None
    position_ids = None
    offset = 0
    device = embeds.device
    for e in embeds_info or []:
        if e.get("type") == "image":
            grid = e.get("extra", None)
            start = e.get("index")
            if position_ids is None:
                position_ids = torch.ones((3, embeds.shape[1]), device=device, dtype=torch.long)
                position_ids[:, :start] = torch.arange(0, start, device=device)
            end = e.get("size") + start
            len_max = int(grid.max()) // 2
            start_next = len_max + start
            if attention_mask is not None:
                after_mask = attention_mask[0, end:]
                text_positions = after_mask.cumsum(0) - 1 + start_next + offset
                position_ids[:, end:] = torch.where(after_mask.bool(), text_positions, position_ids[0, end:])
            else:
                position_ids[:, end:] = torch.arange(start_next + offset, start_next + (embeds.shape[1] - end) + offset, device=device)
            position_ids[0, start:end] = start + offset
            max_d = int(grid[0][1]) // 2
            position_ids[1, start:end] = torch.arange(start + offset, start + max_d + offset, device=device).unsqueeze(1).repeat(1, math.ceil((end - start) / max_d)).flatten(0)[:end - start]
            max_d = int(grid[0][2]) // 2
            position_ids[2, start:end] = torch.arange(start + offset, start + max_d + offset, device=device).unsqueeze(0).repeat(math.ceil((end - start) / max_d), 1).flatten(0)[:end - start]
            offset += len_max - (end - start)
    if grid is None:
        position_ids = None
    return position_ids


def _resolve_gguf_dequant():
    """
    Locate ComfyUI-GGUF's dequant helpers without a hard dependency.

    Tries, in order:
      1. The installed package name `ComfyUI_GGUF_pkg` (if GGUF is pip-installed
         or already on sys.path via ComfyUI's custom_nodes).
      2. Env var COMFYUI_GGUF_DEQUANT pointing directly at dequant.py.
      3. Walking up from this file to find custom_nodes/ComfyUI-GGUF/dequant.py
         (the normal layout when this node lives inside ComfyUI/custom_nodes,
         either as a single file or as a package).

    Returns the dequant module, or None if it cannot be found (in which case a
    non-quantized lm_head weight is used as-is).
    """
    try:
        from ComfyUI_GGUF_pkg import dequant as _dq
        return _dq
    except Exception:
        pass
    envp = os.environ.get("COMFYUI_GGUF_DEQUANT")
    if envp and os.path.exists(envp):
        try:
            spec = importlib.util.spec_from_file_location("ComfyUI_GGUF_dequant_reasoning", envp)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
        except Exception:
            pass
    cur = os.path.dirname(os.path.abspath(__file__))
    for _ in range(8):
        cand = os.path.join(cur, "custom_nodes", "ComfyUI-GGUF", "dequant.py")
        if os.path.exists(cand):
            try:
                spec = importlib.util.spec_from_file_location("ComfyUI_GGUF_dequant_reasoning", cand)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod
            except Exception:
                pass
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return None


def _install_real_logits(transformer, device):
    """
    Dequantize the model's real (untied) lm_head weight ONCE and override
    `transformer.logits` to use it.

    Two reasons we do this instead of relying on the built-in logits path:
      1. `BaseGenerate.logits`' else-branch hard-codes `embed_tokens.weight`, so a
         plain module would be ignored; and
      2. the on-the-fly GGML dequant of a freshly-attached lm_head mis-shapes the
         block-quantized weight during `cast_bias_weight`.
    Dequantizing the stored GGMLTensor a single time and doing a plain
    `F.linear` sidesteps both and is what was verified to produce coherent text.
    """
    if getattr(transformer, "_reasoning_real_logits", None) is not None:
        return True
    model = getattr(transformer, "model", None)
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None or not hasattr(lm_head, "weight"):
        logger.warning("no real lm_head on the model; reasoning text will be garbled. "
                       "Was the node imported before the Qwen2.5-VL clip was loaded?")
        return False
    cfg = model.config
    w = lm_head.weight
    try:
        _dq = _resolve_gguf_dequant()
        if _dq is not None and _dq.is_quantized(w):
            real_w = _dq.dequantize_tensor(w, dtype=torch.float32)
        else:
            real_w = w.to(torch.float32)
    except Exception as e:
        logger.warning("could not dequantize lm_head (%s); falling back to raw weight", e)
        real_w = w.to(torch.float32)
    real_w = real_w.reshape(cfg.vocab_size, cfg.hidden_size).contiguous()
    # Store in a compact dtype on the execution device to save VRAM.
    store_dtype = torch.bfloat16 if comfy.model_management.should_use_bf16(device) else torch.float32
    real_w = real_w.to(device=device, dtype=store_dtype)

    def _logits(x):
        inp = x[:, -1:]
        return torch.nn.functional.linear(inp, real_w.to(inp.dtype), None)

    transformer.logits = _logits
    transformer._reasoning_real_logits = real_w
    logger.debug("installed real untied lm_head logits (shape=%s dtype=%s)",
                 tuple(real_w.shape), real_w.dtype)
    return True


def _generate_reasoning(clip, tokens, max_length, do_sample, temperature, top_k, top_p,
                        min_p, repetition_penalty, presence_penalty, seed):
    """
    Decode the hidden "image description + edit plan" text from the same tokens
    the encoder uses.

    Runs the transformer's generate loop directly (rather than the generic
    `clip.generate`) so we can apply the two fixes required for coherent,
    image-grounded output on Qwen2.5-VL:
      * real untied lm_head logits (root-cause fix for the word-salad), and
      * 3-D MRoPE position_ids for the image tokens (grounding).
    `process_tokens` bakes the input image into the embeddings, so the decoded
    reasoning genuinely reflects the picture.
    """
    _ensure_stop_tokens()
    _ensure_lm_head_enabled()  # idempotent; real effect only happens at load time

    sdclip = _find_qwen_sdclip(clip)
    if sdclip is None or not hasattr(sdclip, "transformer"):
        logger.warning("could not locate Qwen2.5-VL SDClipModel; falling back to clip.generate()")
        generated_ids = clip.generate(
            tokens, do_sample=do_sample, max_length=max_length, temperature=temperature,
            top_k=top_k, top_p=top_p, min_p=min_p, repetition_penalty=repetition_penalty,
            seed=seed, presence_penalty=presence_penalty)
        return clip.decode(generated_ids)

    transformer = sdclip.transformer

    # Make sure the model weights are resident before we touch them.
    try:
        comfy.model_management.load_model_gpu(clip.patcher)
    except Exception as e:
        logger.debug("load_model_gpu skipped/failed: %s", e)
    device = getattr(sdclip, "execution_device", None) or comfy.model_management.get_torch_device()
    sdclip.execution_device = device

    # Root-cause fix: use the real untied output projection for logits.
    have_real = _install_real_logits(transformer, device)

    # Strip the token tuples down to ids exactly like SDClipModel.generate does,
    # then build embeds + image grid info via process_tokens (bakes in the image).
    if isinstance(tokens, dict):
        tok_list = next(iter(tokens.values()))
    else:
        tok_list = tokens
    tokens_only = [[t[0] for t in b] for b in tok_list]
    embeds, attn_mask, num_tokens, embeds_info = sdclip.process_tokens(tokens_only, device=device)
    pos3d = _build_mrope_position_ids(embeds_info, embeds, attn_mask)

    logger.debug("reasoning generate: embeds=%s pos3d=%s real_lm_head=%s do_sample=%s "
                 "max_length=%d temp=%.3f top_k=%d top_p=%.3f min_p=%.3f rep_pen=%.3f seed=%s",
                 tuple(embeds.shape), None if pos3d is None else tuple(pos3d.shape),
                 have_real, do_sample, max_length, temperature, top_k, top_p, min_p,
                 repetition_penalty, seed)

    gen_kwargs = dict(do_sample=do_sample, max_length=max_length, temperature=temperature,
                      top_k=top_k, top_p=top_p, min_p=min_p,
                      repetition_penalty=repetition_penalty, seed=seed,
                      presence_penalty=presence_penalty, embeds_info=embeds_info)
    if pos3d is not None:
        gen_kwargs["position_ids"] = pos3d
    try:
        generated_ids = transformer.generate(embeds, **gen_kwargs)
    except TypeError:
        # Older signature without embeds_info/position_ids: retry positionally.
        generated_ids = transformer.generate(
            embeds, do_sample, max_length, temperature, top_k, top_p, min_p,
            repetition_penalty, seed, presence_penalty=presence_penalty)

    n = _id_len(generated_ids)
    logger.debug("transformer.generate -> raw ids length=%s", n)

    # Decode via the model's own tokenizer.
    try:
        tok = clip.tokenizer.qwen25_7b.tokenizer
        return tok.decode(generated_ids)
    except Exception:
        return clip.decode(generated_ids)


class QwenImageEditReasoning(io.ComfyNode):
    """
    Drop-in replacement for TextEncodeQwenImageEditPlus that also surfaces the
    model's internal "image description + edit plan" reasoning as text.

    The Qwen-Image-Edit text encoder (Qwen2.5-VL) is prompted with a hidden
    system template asking it to (1) describe the input image and (2) explain
    how the instruction should alter it. The normal encode node only uses the
    resulting embeddings and never decodes that reasoning. This node runs the
    same tokenization, then decodes that reasoning into readable text so you can
    see how the model is "thinking" about your edit.

    Debug logging: set env QWEN_REASONING_DEBUG=1 before launching ComfyUI, or
    tick the "debug" checkbox below, to see token shapes, image-grounding status,
    generate parameters and decoded token ids at DEBUG level.
    """

    @classmethod
    def define_schema(cls):
        sampling_options = [
            io.DynamicCombo.Option(
                key="on",
                inputs=[
                    io.Float.Input("temperature", default=0.7, min=0.01, max=2.0, step=0.000001),
                    io.Int.Input("top_k", default=64, min=0, max=1000),
                    io.Float.Input("top_p", default=0.95, min=0.0, max=1.0, step=0.01),
                    io.Float.Input("min_p", default=0.05, min=0.0, max=1.0, step=0.01),
                    io.Float.Input("repetition_penalty", default=1.05, min=0.0, max=5.0, step=0.01),
                    io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff),
                    io.Float.Input("presence_penalty", optional=True, default=0.0, min=0.0, max=5.0, step=0.01),
                ]
            ),
            io.DynamicCombo.Option(
                key="off",
                inputs=[]
            ),
        ]

        return io.Schema(
            node_id="QwenImageEditReasoning",
            display_name="Qwen-Image-Edit Reasoning Peek",
            category="model/conditioning/qwen image",
            search_aliases=["omnigen", "qwen image edit", "reasoning", "peek", "think"],
            inputs=[
                io.Clip.Input("clip"),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                io.Vae.Input("vae", optional=True),
                io.Image.Input("image1", optional=True),
                io.Image.Input("image2", optional=True),
                io.Image.Input("image3", optional=True),
                io.Int.Input("max_length", default=256, min=1, max=4096, step=1,
                             tooltip="Max number of new tokens to decode for the reasoning text."),
                io.DynamicCombo.Input("sampling_mode", options=sampling_options, display_name="Sampling Mode",
                                      tooltip="off = greedy (deterministic). on = sampled (more natural language)."),
                io.Boolean.Input("debug", default=False, display_name="Debug Logging",
                              tooltip="Enable verbose DEBUG logs (token shapes, image grounding, generate params, decoded token ids). "
                                      "Same as launching ComfyUI with env QWEN_REASONING_DEBUG=1."),
            ],
            outputs=[
                io.Conditioning.Output(),
                io.String.Output(display_name="reasoning"),
            ],
        )

    @classmethod
    def execute(cls, clip, prompt, max_length, sampling_mode, debug, vae=None, image1=None, image2=None, image3=None) -> io.NodeOutput:
        if debug:
            logger.setLevel(logging.DEBUG)
            logger.debug("DEBUG logging enabled for this run")

        ref_latents = []
        images = [image1, image2, image3]
        images_vl = []
        # Same hidden system template used by TextEncodeQwenImageEditPlus. This is
        # what makes the model describe the image and plan the edit internally.
        llama_template = "<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, background), then explain how the user's text instruction should alter or modify the image. Generate a new image that meets the user's requirements while maintaining consistency with the original input where appropriate.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
        image_prompt = ""

        present = [img for img in images if img is not None]
        logger.debug("execute: %d image(s) provided, vae=%s, prompt_len=%d, max_length=%d, sampling=%s",
                     len(present), vae is not None, len(prompt), max_length,
                     sampling_mode.get("sampling_mode"))

        for i, image in enumerate(images):
            if image is not None:
                samples = image.movedim(-1, 1)
                logger.debug("image %d input shape (B,C,H,W)=%s", i + 1, tuple(samples.shape))
                total = int(384 * 384)
                scale_by = math.sqrt(total / (samples.shape[3] * samples.shape[2]))
                width = round(samples.shape[3] * scale_by)
                height = round(samples.shape[2] * scale_by)
                s = comfy.utils.common_upscale(samples, width, height, "area", "disabled")
                images_vl.append(s.movedim(1, -1))
                if vae is not None:
                    total = int(1024 * 1024)
                    scale_by = math.sqrt(total / (samples.shape[3] * samples.shape[2]))
                    width = round(samples.shape[3] * scale_by / 8.0) * 8
                    height = round(samples.shape[2] * scale_by / 8.0) * 8
                    s = comfy.utils.common_upscale(samples, width, height, "area", "disabled")
                    ref_latents.append(vae.encode(s.movedim(1, -1)[:, :, :, :3]))
                image_prompt += "Picture {}: <|vision_start|><|image_pad|><|vision_end|>".format(i + 1)

        # Tokenize exactly like the original encode node (this is what the model
        # "sees" before it encodes / before we peek at its reasoning).
        tokens = clip.tokenize(image_prompt + prompt, images=images_vl, llama_template=llama_template)
        logger.debug("tokenize done: token_keys=%s", list(tokens.keys()))

        # 1) Build the normal conditioning (drop-in replacement for the encode node).
        conditioning = clip.encode_from_tokens_scheduled(tokens)
        if len(ref_latents) > 0:
            conditioning = node_helpers.conditioning_set_values(conditioning, {"reference_latents": ref_latents}, append=True)

        # 2) Peek at the internal reasoning: actually decode text from the same prompt.
        do_sample = sampling_mode.get("sampling_mode") == "on"
        temperature = sampling_mode.get("temperature", 1.0)
        top_k = sampling_mode.get("top_k", 50)
        top_p = sampling_mode.get("top_p", 1.0)
        min_p = sampling_mode.get("min_p", 0.0)
        seed = sampling_mode.get("seed", None)
        repetition_penalty = sampling_mode.get("repetition_penalty", 1.0)
        presence_penalty = sampling_mode.get("presence_penalty", 0.0)

        reasoning = _generate_reasoning(
            clip, tokens, max_length, do_sample, temperature, top_k, top_p,
            min_p, repetition_penalty, presence_penalty, seed,
        )

        # Convenience: print a preview to the console so it is easy to spot in the log.
        preview = reasoning.replace("\n", " ")
        if len(preview) > 300:
            preview = preview[:300] + "..."
        logger.info("model says: %s", preview)

        return io.NodeOutput(conditioning, reasoning)


class QwenImageEditReasoningExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            QwenImageEditReasoning,
        ]


async def comfy_entrypoint() -> QwenImageEditReasoningExtension:
    return QwenImageEditReasoningExtension()
