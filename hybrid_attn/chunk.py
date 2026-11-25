"""The per-token modules of the model in pieces (MLP / hyper connections / PLE by 16384 tokens, GDN by 65536 with the
state carried over), so that one forward of 262144+ tokens fits a card.  chunked(layers, True) patches, False restores."""
import torch
import torch.nn.functional as F
import transformers.models.qwen4_exp.modeling_qwen4_exp as M

FLA = M.torch_chunk_gated_delta_rule
CONV = M.causal_conv1d_fn
STOCK = {}
CH = 16384


def pieces(f, x):
    return [f(x[:, a:a + CH]) for a in range(0, x.shape[1], CH)]


def gdn_forward(m):
    def fwd(hidden_states, cache_params=None, attention_mask=None, **kw):
        assert cache_params is None
        B, T_, _ = hidden_states.shape
        ks, w = m.conv_kernel_size, m.conv1d.weight.squeeze(1)
        r = m.num_v_heads // m.num_k_heads
        tail, state, outs = None, None, []
        for a in range(0, T_, 65536):
            h = hidden_states[:, a:a + 65536]
            n = h.shape[1]
            mixed = m.in_proj_qkv(h).transpose(1, 2)
            z = m.in_proj_z(h).reshape(B, n, -1, m.head_v_dim)
            b_, a_ = m.in_proj_b(h), m.in_proj_a(h)
            full = mixed if tail is None else torch.cat([tail, mixed], -1)
            tail = full[:, :, -(ks - 1):].clone()
            conv = CONV(full, w, m.conv1d.bias, activation=m.activation)[:, :, -n:].transpose(1, 2)
            del full, mixed
            q, k, v = torch.split(conv, [m.key_dim, m.key_dim, m.value_dim], dim=-1)
            q, k = q.reshape(B, n, -1, m.head_k_dim), k.reshape(B, n, -1, m.head_k_dim)
            v = v.reshape(B, n, -1, m.head_v_dim)
            g = -m.A_log.float().exp() * F.softplus(a_.float() + m.dt_bias)
            if r > 1:
                q, k = q.repeat_interleave(r, dim=2), k.repeat_interleave(r, dim=2)
            core, state = FLA(q.float(), k.float(), v.float(), g=g.float(), beta=b_.sigmoid().float(),
                              initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=True)
            core = m.norm(core.to(h.dtype).reshape(-1, m.head_v_dim), z.reshape(-1, m.head_v_dim))
            outs.append(m.out_proj(core.reshape(B, n, -1)))
            del q, k, v, g, core, conv, z
        return torch.cat(outs, 1)
    return fwd


def ple_forward(m, stock, over=2048):
    def fwd(hidden_states, input_ids, past_key_values, conv_mask=None):
        assert past_key_values is None
        outs = []
        for a in range(0, hidden_states.shape[1], CH):
            lo = max(0, a - over)
            cm = None if conv_mask is None else conv_mask[:, lo:a + CH]
            outs.append(stock(hidden_states[:, lo:a + CH], input_ids[:, lo:a + CH], None, conv_mask=cm)[:, a - lo:])
        return torch.cat(outs, 1)
    return fwd


def hyper_forward(stock):
    def fwd(x):
        o = pieces(stock, x)
        return torch.cat([p[0] for p in o], 1), x, torch.cat([p[2] for p in o], 1)
    return fwd


def chunked(layers, on):
    for i, l in enumerate(layers):
        if i not in STOCK:
            STOCK[i] = {"mlp": l.mlp.forward, "ah": l.attn_hyper_connection.forward, "mh": l.mlp_hyper_connection.forward,
                        "ple": l.ple.forward if l.ple is not None else None,
                        "gdn": l.linear_attn.forward if hasattr(l, "linear_attn") else None}
        s = STOCK[i]
        l.mlp.forward = (lambda x, f=s["mlp"]: torch.cat(pieces(f, x), 1)) if on else s["mlp"]
        l.attn_hyper_connection.forward = hyper_forward(s["ah"]) if on else s["ah"]
        l.mlp_hyper_connection.forward = hyper_forward(s["mh"]) if on else s["mh"]
        if l.ple is not None:
            l.ple.forward = ple_forward(l.ple, s["ple"]) if on else s["ple"]
        if s["gdn"] is not None:
            l.linear_attn.forward = gdn_forward(l.linear_attn) if on else s["gdn"]

