"""
Run a LLaVA-family VLM with a *chosen* set of visual tokens.

Normal use of these models (processor + model.generate(pixel_values=...)) always feeds every visual token.
To control exactly which tokens the language model sees, the pipeline is split into its parts:

    encode_image()      pixel values -> vision encoder -> projector -> N visual tokens (+ vision attention scores)
    text_scores()       optional: how much the question attends to each visual token (LLM layer K)
    reducers.reduce_tokens()                          N tokens -> K tokens          (tokenbudget/reducers.py)
    prompt_ids()        chat prompt with exactly K <image> placeholder tokens
    answer()            word embeddings, with the K visual tokens written into the placeholder positions,
                        -> language model -> greedy decoding

Tested with transformers 5.x; written to also work with 4.4x (attribute paths are looked up, not assumed).
"""
import time

import torch
from transformers import (AutoProcessor, BitsAndBytesConfig, LlavaForConditionalGeneration,
                          LlavaOnevisionForConditionalGeneration)

MODELS = {
    # LLaVA-OneVision with a Qwen2-0.5B LLM and SigLIP-so400m (no [CLS] token): 27x27 = 729 tokens per view
    'llava-ov-0.5b': dict(repo='llava-hf/llava-onevision-qwen2-0.5b-ov-hf',
                          cls=LlavaOnevisionForConditionalGeneration, quant4=False),
    # LLaVA-1.5 with Vicuna-7B and CLIP ViT-L/14-336 ([CLS] token dropped): 24x24 = 576 tokens; 4-bit to fit a T4
    'llava-1.5-7b': dict(repo='llava-hf/llava-1.5-7b-hf', cls=LlavaForConditionalGeneration, quant4=True),
}


class _Stop(Exception):
    """Raised inside a forward hook to stop the LLM after the layer we need (saves the remaining layers)."""


def _sync(device):
    if str(device).startswith('cuda'):
        torch.cuda.synchronize()


def _float_dtype(module):
    """dtype of a module's floating-point parameters (4-bit layers store their weights as packed uint8)."""
    return next(p.dtype for p in module.parameters() if p.is_floating_point())


class VLM:
    def __init__(self, name, device=None, dtype=None, vision_fp32=False):
        spec = MODELS[name]
        self.name = name
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.dtype = dtype or (torch.float16 if self.device.startswith('cuda') else torch.float32)
        kw = dict(dtype=self.dtype, attn_implementation='sdpa')
        if spec['quant4']:
            assert self.device.startswith('cuda'), "4-bit loading (bitsandbytes) needs a CUDA GPU"
            # Only the LLM is quantized; the vision encoder and projector stay in fp16. transformers 4.x matches
            # these names anywhere in a module's path, 5.x only from its start, hence the '.*' patterns as well.
            kw['quantization_config'] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=self.dtype,
                llm_int8_skip_modules=['vision_tower', 'multi_modal_projector', 'lm_head',
                                       r'.*vision_tower', r'.*multi_modal_projector'])
            kw['device_map'] = {'': 0}
        self.model = spec['cls'].from_pretrained(spec['repo'], **kw).eval()
        if 'device_map' not in kw:
            self.model.to(self.device)
        self.processor = AutoProcessor.from_pretrained(spec['repo'])
        self.tok = self.processor.tokenizer

        root = self.model.model if hasattr(getattr(self.model, 'model', None), 'vision_tower') else self.model
        self.vision, self.projector = root.vision_tower, root.multi_modal_projector
        lm = root.language_model
        self.decoder = lm.model if not hasattr(lm, 'layers') else lm          # the stack of decoder layers
        vm = getattr(self.vision, 'vision_model', self.vision)
        self.vision_layers = vm.encoder.layers
        if vision_fp32:                                                       # SigLIP can overflow in fp16
            self.vision.float()

        cfg = self.model.config
        self.image_token_id = getattr(cfg, 'image_token_id', None)
        if self.image_token_id is None:
            self.image_token_id = cfg.image_token_index
        self.image_token = self.tok.convert_ids_to_tokens(self.image_token_id)
        self.feature_layer = cfg.vision_feature_layer
        self.drop_cls = cfg.vision_feature_select_strategy == 'default'      # CLIP: drop the [CLS] token
        self.llm_config = self.decoder.config

    # ------------------------------------------------------------------------------------------ vision
    def pixel_values(self, image):
        pv = self.processor.image_processor(images=image, return_tensors='pt')['pixel_values']
        if pv.ndim == 5:          # LLaVA-OneVision returns [base view, AnyRes tiles...]: keep the base view only
            pv = pv[:, 0]
        return pv.to(self.device, _float_dtype(self.vision))

    @torch.no_grad()
    def encode_image(self, image, with_attention=False):
        """Returns dict(feats (N, D_llm), grid, vis_score (N,) or None)."""
        pv = self.pixel_values(image)
        n_layers = len(self.vision_layers)
        # hidden_states[i] is the input of layer i, so feature layer f is produced by layer (f mod (L+1)) - 1
        attn_layer = (self.feature_layer % (n_layers + 1)) - 1
        captured = {}
        hook = None
        if with_attention:
            def grab(module, args, kwargs):
                captured['x'] = args[0] if args else kwargs['hidden_states']
            hook = self.vision_layers[attn_layer].self_attn.register_forward_pre_hook(grab, with_kwargs=True)
        try:
            out = self.vision(pv, output_hidden_states=True)
        finally:
            if hook is not None:
                hook.remove()
        h = out.hidden_states[self.feature_layer]
        if self.drop_cls:
            h = h[:, 1:]
        feats = self.projector(h.to(_float_dtype(self.projector)))[0]
        n = feats.shape[0]
        grid = int(round(n ** 0.5))
        assert grid * grid == n, f"expected a square token grid, got {n} tokens"

        vis_score, t_score = None, 0.0
        if with_attention:
            _sync(self.device)
            t = time.perf_counter()
            probs = self._attention_probs(self.vision_layers[attn_layer].self_attn, captured['x'])  # (T, T)
            if self.drop_cls:
                vis_score = probs[0, 1:]                 # how much [CLS] attends to each patch
            else:
                vis_score = probs.mean(dim=0)            # average attention each patch receives (no [CLS])
            _sync(self.device)
            t_score = time.perf_counter() - t            # extra cost of the attention-based methods
        return dict(feats=feats, grid=grid, vis_score=vis_score, t_score=t_score)

    @staticmethod
    def _attention_probs(attn, x):
        """Recompute softmax(QK^T / sqrt(d)) of one ViT attention layer from its input (head-averaged).
        Works whatever attention kernel the model uses (sdpa / flash never return the weights)."""
        q, k = attn.q_proj(x).float(), attn.k_proj(x).float()
        b, t, _ = q.shape
        h = attn.num_heads
        q = q.view(b, t, h, -1).transpose(1, 2)
        k = k.view(b, t, h, -1).transpose(1, 2)
        probs = torch.softmax(q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5, dim=-1)   # (b, h, t, t)
        return probs.mean(dim=1)[0]

    # -------------------------------------------------------------------------------------------- text
    def prompt_ids(self, question, n_image_tokens):
        conv = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': question}]}]
        text = self.processor.apply_chat_template(conv, add_generation_prompt=True)
        assert text.count(self.image_token) == 1, text
        text = text.replace(self.image_token, self.image_token * n_image_tokens)
        ids = self.tok(text, return_tensors='pt').input_ids.to(self.device)
        assert int((ids == self.image_token_id).sum()) == n_image_tokens
        return ids

    def embed(self, ids, feats):
        emb = self.model.get_input_embeddings()(ids)
        mask = ids == self.image_token_id
        emb[mask] = feats.to(emb.dtype)
        return emb

    @torch.no_grad()
    def text_scores(self, ids, feats, layer=2):
        """Attention from the last prompt token to every visual token in LLM layer `layer` (FastV uses 2),
        averaged over heads. Uses eager attention for this pass only, and stops after that layer."""
        emb = self.embed(ids, feats)
        captured = {}

        def grab(module, args, output):
            captured['attn'] = output[1]
            raise _Stop

        previous = self.model.config._attn_implementation
        self.model.set_attn_implementation('eager')
        hook = self.decoder.layers[layer].self_attn.register_forward_hook(grab)
        try:
            self.decoder(inputs_embeds=emb, attention_mask=torch.ones_like(ids), use_cache=False)
        except _Stop:
            pass
        finally:
            hook.remove()
            self.model.set_attn_implementation(previous)
        attn = captured['attn'][0].float()                            # (heads, T, T)
        image_pos = (ids[0] == self.image_token_id)
        return attn[:, -1, image_pos].mean(dim=0)                       # (N,)

    @torch.no_grad()
    def answer(self, ids, feats, max_new_tokens=16):
        emb = self.embed(ids, feats)
        out = self.model.generate(inputs_embeds=emb, attention_mask=torch.ones_like(ids),
                                  max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
                                  pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        return self.tok.decode(out[0], skip_special_tokens=True).strip()

    # ------------------------------------------------------------------------------------------ timing
    @torch.no_grad()
    def time_prefill(self, ids, feats, repeats=5):
        """Seconds for one LLM prefill (forward over the whole prompt, building the KV cache)."""
        emb = self.embed(ids, feats)
        mask = torch.ones_like(ids)
        self.model(inputs_embeds=emb, attention_mask=mask, use_cache=True)                      # warm-up
        _sync(self.device)
        t = time.perf_counter()
        for _ in range(repeats):
            self.model(inputs_embeds=emb, attention_mask=mask, use_cache=True)
        _sync(self.device)
        return (time.perf_counter() - t) / repeats
