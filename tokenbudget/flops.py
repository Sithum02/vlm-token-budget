"""
Analytic compute of the LLM prefill (processing the prompt before the first output token).

For a decoder layer with hidden size d, MLP size m, q heads h, kv heads h_kv, head dim e = d / h,
and a sequence of n tokens, the multiply-accumulates (MACs) are:
    q and o projections        2 n d^2
    k and v projections (GQA)  2 n d (h_kv e)
    attention scores QK^T      n^2 d
    attention-weighted sum AV  n^2 d
    gated MLP (gate, up, down) 3 n d m
FLOPs = 2 x MACs. The n^2 terms are why dropping visual tokens helps more than linearly for long inputs.
The vision encoder's cost is NOT reduced by pre-LLM token reduction; it is reported separately.
"""


def llm_prefill_flops(cfg, n_tokens):
    d, m, L = cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers
    h = cfg.num_attention_heads
    h_kv = getattr(cfg, 'num_key_value_heads', None) or h
    e = getattr(cfg, 'head_dim', None) or d // h
    n = n_tokens
    macs = 2 * n * d * h * e + 2 * n * d * h_kv * e + 2 * n * n * h * e + 3 * n * d * m
    return 2 * L * macs


def kv_cache_bytes(cfg, n_tokens, bytes_per_value=2):
    h = cfg.num_attention_heads
    h_kv = getattr(cfg, 'num_key_value_heads', None) or h
    e = getattr(cfg, 'head_dim', None) or cfg.hidden_size // h
    return 2 * cfg.num_hidden_layers * n_tokens * h_kv * e * bytes_per_value
