import argparse, os, json, numpy as np, torch, matplotlib.pyplot as plt, math, copy
from tkinter import Y
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
import torch.nn.functional as F
from tqdm import tqdm
from matplotlib import ticker
from mpl_toolkits.mplot3d import Axes3D
from contextlib import contextmanager
import random

EPS = 1e-12
PRINT_CHOICES = ["heatmap", "qkv"]

# Perturbation & loading functions

def _disable_packed_sequence_splitting():
    try:
        import transformers.masking_utils as _mu
        import torch
        
        def _no_split_find_packed_sequence_indices(position_ids, *args, **kwargs):
            return torch.zeros_like(position_ids, dtype=torch.long)
        
        _mu.find_packed_sequence_indices = _no_split_find_packed_sequence_indices
        print("[transformers] Disabled packed-sequence split.")
    except Exception as e:
        print(f"[transformers] Failed to patch find_packed_sequence_indices: {e}")

def load_model(model_name, device, dtype, random_init=False):
    torch_dtype = {"auto": "auto", "bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    dmap = "auto" if device == "auto" else None

    if random_init:
        print(f"[init] Creating random-init model: {model_name}")
        cfg = AutoConfig.from_pretrained(model_name)
        torch.set_default_device("cuda") # faster init
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager")
        torch.set_default_device("cpu") # compatible with rest of the code
        print(f"[init] Random init complete.")
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch_dtype[dtype], device_map=dmap, attn_implementation="eager")
    
    model.eval()
    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    return tok, model

def _parse_plot_activations_spec(spec):
    if spec is None:
        return None, None
    s = str(spec).strip().lower()
    if not s:
        return None, None
    if "." not in s:
        raise ValueError
    a, b = s.split(".", 1)
    if a not in ("mlp", "attn"):
        raise ValueError
    if not b.isdigit():
        raise ValueError
    return a, int(b)

def tokenize(tok, text):
    enc = tok(text, return_tensors="pt", add_special_tokens=True)
    return enc["input_ids"]

def _load_prompts_from_file(path):
    with open(path, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f.readlines() if ln.strip()]

def make_position_ids(seq_len):
    return torch.arange(seq_len, dtype=torch.long).unsqueeze(0)

def apply_rope_overrides(position_ids, overrides):
    if not overrides:
        return position_ids
    
    pos = position_ids.clone()
    seq_len = pos.shape[1]
    for ti, rp in overrides:
        if 0 <= ti < seq_len:
            pos[0, ti] = int(rp)
        else:
            raise ValueError(f"token idx {ti} out of range (seq_len={seq_len})")
    return pos

def _get_hidden_from_hook_args(args, kwargs):
    if kwargs and "hidden_states" in kwargs:
        return kwargs["hidden_states"]
    return args[0]

def _write_hidden_to_hook_args(x_new, args, kwargs):
    if kwargs is not None and "hidden_states" in kwargs:
        kwargs["hidden_states"] = x_new
        return args, kwargs

    args = list(args)
    args[0] = x_new
    return tuple(args), kwargs

def _install_lower_attn_hooks(model, layers, factor=0.5, sink_k_idx=0, only_return_sink_value=False):
    handles = []
    num_heads = model.config.num_attention_heads
    num_kv = model.config.num_key_value_heads
    num_groups = max(1, num_heads // max(1, num_kv))

    model._lower_attn_cache = {}

    for L in layers:
        attn = model.model.layers[L].self_attn
        cache = {}

        def _prehook(_module, args, kwargs, _cache=cache, 
                    _num_heads=num_heads, _num_kv=num_kv, _num_groups=num_groups, _head_dim=model.config.head_dim):
            hidden_states = kwargs["hidden_states"]
            B, S, _ = hidden_states.shape
            v = _module.v_proj(hidden_states).view(B, S, _num_kv, _head_dim)
            v = v.transpose(1, 2).contiguous()
            if _num_kv != _num_heads:
                v = v.repeat_interleave(_num_groups, dim=1)
            _cache["v"] = v

        def _fwdhook(_module, args, output, _cache=cache, _L=L):
            attn_output, attn_probs = output[0], output[1]
            model._lower_attn_cache[_L] = attn_probs.detach().float().cpu()
            
            probs = attn_probs.clone()
            probs[..., sink_k_idx] *= factor  # we don't renormalize

            v = _cache["v"]
            if only_return_sink_value:
                sink_w = probs[..., sink_k_idx].unsqueeze(-1) # [B, H, Q, 1]
                v_sink = v[:, :, sink_k_idx:sink_k_idx+1, :] # [B, H, 1, D]
                ctx = sink_w * v_sink 
            else:
                ctx = torch.matmul(probs, v)

            B, H, Q, D = ctx.shape
            ctx = ctx.transpose(1, 2).contiguous().view(B, Q, H*D)
            new_out = _module.o_proj(ctx)

            out_list = list(output)
            out_list[0] = new_out
            out_list[1] = probs
            return tuple(out_list)

        h1 = attn.register_forward_pre_hook(_prehook, with_kwargs=True)
        h2 = attn.register_forward_hook(_fwdhook)
        handles.append([h1, h2])
    return handles

def _install_mlp_out_ablation_hook(
    model,
    layer_idx,
    mode,
    vec_idx=None,
    tok_ablate=0,
    tok_ref=8,
    clamp_alpha_max=1.0,
):
    handles = []
    mlp = model.model.layers[layer_idx].mlp

    Q = None
    if mode == "direction":
        Wd = mlp.down_proj.weight.detach().to(dtype=torch.float32)
        B = Wd[:, vec_idx]
        Q, _R = torch.linalg.qr(B, mode="reduced") # orthobasis [d_model, n_vec]
        Q = Q.contiguous()

    def _hook(_module, args, output, _Q=Q):
        y = output
        bsz, S, D = int(y.size(0)), int(y.size(1)), int(y.size(2))

        y2 = y.clone()

        if mode == "magnitude":
            v0 = y2[:, tok_ablate, :]
            v8 = y2[:, tok_ref, :]
            n0 = v0.norm(dim=-1).clamp_min(EPS)
            n8 = v8.norm(dim=-1)
            alpha = (n8 / n0).to(dtype=v0.dtype)
            alpha = alpha.clamp(max=clamp_alpha_max)
            y2[:, tok_ablate, :] = v0 * alpha.unsqueeze(-1)
            return y2

        if mode == "direction":
            v0 = y2[:, tok_ablate, :].to(dtype=torch.float32)
            Qd = _Q.to(device=v0.device, dtype=torch.float32)
            coeff = v0 @ Qd # [B, S, n_vec]
            proj = coeff @ Qd.T # [B, S, d_model]
            v_new = v0 - proj
            y2[:, tok_ablate, :] = v_new.to(dtype=v0.dtype)
            return y2

        return output

    h = mlp.register_forward_hook(_hook)
    handles.append(h)
    return handles

def _install_local_input_subspace_ablation_hook(
    model,
    layer_idx,
    Q,
    tok_ablate=0,
):
    handles = []
    blk = model.model.layers[layer_idx]

    def _prehook(_module, args, kwargs):
        x = _get_hidden_from_hook_args(args, kwargs)
        x2 = x.clone()

        v = x2[:, tok_ablate, :].to(dtype=torch.float32) # [B, D]
        Qd = Q.to(device=v.device, dtype=torch.float32) # [D, n_vec]

        coeff = v @ Qd # [B, n_vec]
        proj = coeff @ Qd.T # [B, D]
        v_new = v - proj
        x2[:, tok_ablate, :] = v_new.to(dtype=x.dtype)
        
        return _write_hidden_to_hook_args(x2, args, kwargs)

    h = blk.register_forward_pre_hook(_prehook, with_kwargs=True)
    handles.append(h)
    return handles

def apply_perturbations(base_pos, rope_overrides=None, mask=None):
    pos_ids = base_pos
    applied = {}
    if rope_overrides:
        pos_ids = apply_rope_overrides(base_pos, rope_overrides)
        applied["rope"] = True
    if mask:
        applied["mask"] = True
    return pos_ids, applied

def _register_block_raw_captures(model, L, cache):
    handles = []
    h = model.model.layers[L].register_forward_pre_hook(
        lambda m, a, k, _c=cache: _c.setdefault("raw_L", []).append(
            _get_hidden_from_hook_args(a, k).detach().float().cpu(),
        ),
        with_kwargs=True
    )
    handles.append(h)

    return handles

# Geometric analysis

def _mean_cos_to_rows(X, W, row_idx_list):
    X = X.to(dtype=torch.float32)
    W = W.to(dtype=torch.float32, device=X.device)
    rows = torch.tensor([int(i) for i in row_idx_list], dtype=torch.long, device=X.device)
    Wsel = W.index_select(0, rows)

    Xn = F.normalize(X, dim=1)
    Wn = F.normalize(Wsel, dim=1)
    cos = Xn @ Wn.t()
    return cos.mean(dim=1)

def _pos_frac(G):
    return (G > 0).to(dtype=torch.float32).mean(dim=1) 

def _frac_energy_on_set_per_sample(Z, idx_list):
    Z = Z.to(dtype=torch.float32) # [B, D]
    idx = torch.tensor([int(i) for i in idx_list], dtype=torch.long, device=Z.device) 
    denom = (Z ** 2).sum(dim=1).clamp_min(EPS) # [B]
    num = (Z.index_select(1, idx) ** 2).sum(dim=1) # [B]
    return num / denom # [B]

def _frac_energy_on_dims_per_sample(Z, idx_list):
    Z = Z.to(dtype=torch.float32) # [B, D]
    idx = torch.tensor([int(i) for i in idx_list], dtype=torch.long, device=Z.device)
    denom = (Z ** 2).sum(dim=1, keepdim=True).clamp_min(EPS) # [B, 1]
    cols = Z.index_select(1, idx)
    num = (cols ** 2)
    return num / denom

def _svd_centered(X, full_matrices=False):
    Xc = X - X.mean(dim=0, keepdim=True)
    U, S, Vh = torch.linalg.svd(Xc, full_matrices=full_matrices)
    var = S ** 2
    total = var.sum().clamp_min(EPS)
    return U, S, Vh, var, float(total.item())

def _pca_from_rows(X, k):
    U, S, Vh, var, total = _svd_centered(X, full_matrices=False)
    k = min(k, Vh.shape[0])
    rel = (var[:k] / total).cpu().numpy()
    return U[:, :k], S[:k], Vh[:k, :], rel, total

def _bias_3d_projection(X, bias_vec, topk=2):
    if X is None or bias_vec is None:
        return None
    b = F.normalize(bias_vec, dim=0)
    if float((b ** 2).sum().item()) <= EPS:
        return None

    total_energy = (X ** 2).sum(dim=1, keepdim=True).clamp_min(EPS)
    bias_coord = X @ b
    E_bias = (bias_coord ** 2).unsqueeze(1)

    X_parallel = bias_coord.unsqueeze(1) * b.unsqueeze(0)
    X_res = X - X_parallel
    X_res_c = X_res - X_res.mean(dim=0, keepdim=True)

    _U, _S, Vh = torch.linalg.svd(X_res_c, full_matrices=False)
    k = min(topk, Vh.shape[0])
    if k < 2:
        return None
    V_res = Vh[:k]
    
    res_coords = X_res @ V_res.T
    E_res = res_coords ** 2

    frac_bias = E_bias / total_energy
    frac_res = E_res / total_energy
    frac = torch.cat([frac_bias, frac_res], dim=1)
    return frac.cpu().numpy()

def _frac_energy_on_direction(X, u):
    if X is None or X.numel() == 0:
        return 0.0
    X = X.to(dtype=torch.float32)
    u = u.to(dtype=torch.float32, device=X.device)
    u = F.normalize(u, dim=0)
    denom = (X ** 2).sum(dim=1).clamp_min(EPS)
    num = (X @ u) ** 2
    return float((num / denom).mean().item())

def _mean_dir_decomposition(XQ, XK, VhQ, label, k):
    mu = XK.mean(dim=0)
    mu_norm_sq = float((mu ** 2).sum().item())
    if mu_norm_sq <= EPS:
        return 0.0
    return _frac_energy_on_direction(XQ, mu)

def _fracmass_on_set(Z, idx_set):
    if Z is None or Z.numel() == 0 or (not idx_set):
        return 0.0
    Z = Z.to(dtype=torch.float32)
    denom = (Z ** 2).sum(dim=-1).clamp_min(EPS)
    idx = torch.tensor(sorted(idx_set), dtype=torch.long, device=Z.device)
    num = (Z[:, idx] ** 2).sum(dim=1)
    return float((num / denom).mean().item())

def _topk_idx_from_np(arr, k=3):
    order = np.argsort(-arr)
    return [int(i) for i in order[:int(k)].tolist()]

def _topk_list_from_scores(scores, k):
    if scores is None or scores.numel() == 0:
        return []
    k = int(max(0, min(int(k), int(scores.numel()))))
    if k <= 0:
        return []
    idx = torch.topk(scores, k=k, largest=True).indices.detach().cpu().tolist()
    return [int(i) for i in idx]

def _topk_set_from_scores(scores, k):
    return set(_topk_list_from_scores(scores, k))

def _topk_energy_dims(
    Z,
    k=3,
    min_median_mass=0.55,
):
    assert Z is not None and Z.ndim == 2
    Z = Z.to(dtype=torch.float32)
    N, D = int(Z.size(0)), int(Z.size(1))
    kk = int(max(1, min(int(k), D)))

    e = Z.pow(2)
    denom = e.sum(dim=1, keepdim=True).clamp_min(EPS)
    frac = e / denom

    mean_frac = frac.mean(dim=0)
    idx = torch.topk(mean_frac, k=kk, largest=True).indices.detach().cpu().tolist()
    idx = [int(i) for i in idx]

    mass = frac[:, idx].sum(dim=1).detach().cpu().numpy().astype(np.float32)

    stats = {
        "k": kk,
        "mass_mean": float(np.mean(mass)),
        "mass_median": float(np.median(mass)),
        "mass_p10": float(np.quantile(mass, 0.10)),
        "mass_p90": float(np.quantile(mass, 0.90)),
    }

    if stats["mass_median"] < float(min_median_mass):
        return [], stats

    return idx, stats
    
def _topk_activated_set(Z, k):
    if Z is None or Z.numel() == 0:
        return set()
    scores = (Z.to(dtype=torch.float32) ** 2).mean(dim=0)
    return _topk_set_from_scores(scores, k)

def _topk_activated_list_abs(Z, k):
    if Z is None or Z.numel() == 0:
        return []
    scores = Z.to(dtype=torch.float32).abs().mean(dim=0)
    return _topk_list_from_scores(scores, k)

def _compute_Wd_subspace(model, layer_idx, vec_idx):
    mlp = model.model.layers[layer_idx].mlp
    Wd = mlp.down_proj.weight.detach().to(dtype=torch.float32)
    B = Wd[:, vec_idx]
    Q, _R = torch.linalg.qr(B, mode="reduced")
    return Q.contiguous()

def _k_for_energy_frac(X, fracs=(0.25, 0.75, 0.99)):
    if X is None or X.numel() == 0:
        return [0 for _ in fracs]
    X = X.to(dtype=torch.float32)
    if X.ndim == 1:
        X = X.unsqueeze(0)

    e = (X ** 2).mean(dim=0) # per dim energy
    total = float(e.sum().clamp_min(EPS).item())

    e_sorted, _ = torch.sort(e, descending=True)
    cdf = torch.cumsum(e_sorted, dim=0) / total

    ks = []
    for f in fracs:
        f = float(f)
        if f <= 0:
            ks.append(0)
            continue
        if f >= 1:
            ks.append(int(cdf.numel()))
            continue
        idx = int(torch.searchsorted(cdf, torch.tensor(f, device=cdf.device), right=False).item())
        ks.append(min(idx + 1, int(cdf.numel())))
    return ks

def _k_for_energy_frac_str(X, fracs=(0.25, 0.75, 0.99)):
    if X is None or X.numel() == 0:
        return "[]"
    if X.ndim == 1:
        X = X.unsqueeze(0)
    ks = []
    for i in range(int(X.size(0))):
        ks.append(_k_for_energy_frac(X[i:i+1], fracs=fracs))
    k = torch.tensor(ks, dtype=torch.float32)
    mu = k.mean(dim=0)
    sd = k.std(dim=0, unbiased=False)
    parts = [_fmt_mu_sd(mu[j].item(), sd[j].item()) for j in range(int(mu.numel()))]
    return _print_list(parts)

def _mean_std_scalar_str(x):
    if not torch.is_tensor(x):
        x = torch.as_tensor(x)
    x = x.to(dtype=torch.float32)
    mu = float(x.mean().item())
    sd = float(x.std(unbiased=False).item())
    return _fmt_mu_sd(mu, sd)

def _mean_std_scalar_float_str(x, mu_digits=2, sd_digits=2):
    x = x.to(dtype=torch.float32)
    mu = float(x.mean().item())
    sd = float(x.std(unbiased=False).item())
    return _fmt_mu_sd_float(mu, sd, mu_digits=mu_digits, sd_digits=sd_digits)

def _fmt_mu_sd_float(mu, sd, mu_digits=2, sd_digits=2):
    mu_f = float(mu)
    sd_f = float(sd)
    return f"{mu_f:.{int(mu_digits)}f}±{sd_f:.{int(sd_digits)}f}"

def _fmt_mu_sd(mu, sd):
    mu_i = int(round(float(mu)))
    sd_f = float(sd)
    if sd_f < 0.05:
        sd_s = "0"
    elif sd_f < 100:
        sd_s = str(int(round(sd_f)))
    else:
        exp = int(math.floor(math.log10(sd_f)))
        mant = int(round(sd_f / 10 ** exp))
        if mant == 10:
            mant, exp = 1, exp + 1
        sd_s = f"{mant}e{exp}"
    return f"{mu_i}±{sd_s}"

def _reduce_headwise(xs):
    if not xs:
        return 0.0, 0.0
    X = torch.stack(xs, dim=0).to(dtype=torch.float32) # [N, H]
    head_mu = X.mean(dim=0) # [H]
    mu = float(head_mu.mean().item())
    var = float(head_mu.var(unbiased=False).item())
    return mu, var

def _reduce_headwise_vec(xh):
    xh = xh.to(dtype=torch.float32) # [H,]
    mu = float(xh.mean().item())
    var = float(xh.var(unbiased=False).item())
    return mu, var

def _headwise_cloud_radius_mu_var(vecs_h):
    X = torch.stack(vecs_h, dim=0) # [N, H, D]
    N, H, D = int(X.size(0)), int(X.size(1)), int(X.size(2))
    spreads = []
    for h in range(H):
        spreads.append(_cloud_radius(X[:, h, :]))
    spreads = torch.tensor(spreads, dtype=torch.float32) # [H]
    return _reduce_headwise_vec(spreads)

def _rank_in_row_abs(w, idx):
    absw = w.abs()
    order = torch.argsort(absw, descending=True)
    return int((order == int(idx)).nonzero(as_tuple=False).item()) + 1

def _rms(x, dim=-1, keepdim=False, eps=EPS):
    return (x.pow(2).mean(dim=dim, keepdim=keepdim) + eps).sqrt()

def _pos_count_stats(Z):
    assert Z.ndim == 2
    cnt = (Z > 0).sum(dim=1).to(dtype=torch.float32)
    mu = float(cnt.mean().item())
    sd = float(cnt.std(unbiased=False).item())
    D = int(Z.size(1))
    return mu, sd, D

def _pos_mu_sd_str(Z):
    mu, sd, D = _pos_count_stats(Z)
    return _fmt_mu_sd(mu, sd)

def _mean_vec_norm(X):
    if X is None or X.numel() == 0:
        return 0.0
    return float(X.norm(dim=-1).mean().item())

def _vec_norm_mu_sd_str(X):
    X = X.to(dtype=torch.float32)
    norms = X.norm(dim=1)
    mu = float(norms.mean().item())
    sd = float(norms.std(unbiased=False).item())
    return _fmt_mu_sd(mu, sd)

def _mean_or_zero(xs): return float(np.mean(xs)) if xs else 0.0

def _cloud_radius(Z):
    if Z is None or Z.numel() == 0:
        return 0.0
    Z2 = Z.reshape(-1, Z.shape[-1]) # [N, D]
    if Z2.size(0) < 2 or Z2.size(-1) == 0:
        return 0.0
    Z2 = F.normalize(Z2, dim=-1) # discard influence of length
    Zc = Z2 - Z2.mean(dim=0, keepdim=True)
    D = float(Zc.size(-1)) # D
    return float((Zc.pow(2).sum(dim=-1).mean() / D).sqrt().item())

def _component_direction_stats(R, A, M):
    stats = {
        "spread_residual": _cloud_radius(R),
        "spread_attn": _cloud_radius(A),
        "spread_mlp": _cloud_radius(M),
    }
    return stats

def _mean_activation_entropy(Z):
    Z = Z.to(dtype=torch.float32)
    assert Z.ndim == 2
    Z2 = (Z ** 2).clamp_min(0.0)
    denom = Z2.sum(dim=1, keepdim=True).clamp_min(EPS)
    p = Z2 / denom
    H = -(p * (p + EPS).log()).sum(dim=1)
    return float(H.mean().item())

def _topk_vals_mu_sd_str(Z, k=3, mode="abs"):
    Z = Z.to(dtype=torch.float32)
    assert Z.ndim == 2
    k = int(max(0, min(int(k), int(Z.size(1)))))

    if mode == "pos":
        score = torch.clamp(Z, min=0.0)
        vals, _ = torch.topk(score, k=k, dim=1, largest=True)
    elif mode == "abs":
        score = Z.abs()
        _, idx = torch.topk(score, k=k, dim=1, largest=True)
        vals = Z.gather(1, idx)
    else:
        raise ValueError

    mu = vals.mean(dim=0)
    sd = vals.std(dim=0, unbiased=False)
    parts = [_fmt_mu_sd(mu[j].item(), sd[j].item()) for j in range(int(mu.numel()))]
    return _print_list(parts)

def _mean_topk_column_norm(Wd, idx_set):
    if not idx_set:
        return 0.0
    idx = torch.tensor(sorted(idx_set), dtype=torch.long, device=Wd.device)
    return float(Wd[:, idx].norm(dim=0).mean().item())

def _row_norm_rank_desc(W):
    W = W.to(dtype=torch.float32)
    norms = W.norm(dim=1)
    order = torch.argsort(norms, descending=True)
    rank = torch.empty_like(order)
    rank[order] = torch.arange(1, order.numel() + 1, device=order.device)
    return norms, rank

def _vec_neg_topk(vec, k=3):
    v = vec.detach().to(dtype=torch.float32)
    neg_mask = v < 0
    if int(neg_mask.sum().item()) == 0:
        return [], []
    neg_idx_all = neg_mask.nonzero(as_tuple=False).view(-1)
    neg_vals_all = v[neg_idx_all]
    kk = min(int(k), int(neg_vals_all.numel()))
    _, order = torch.topk(neg_vals_all.abs(), k=kk, largest=True)
    neg_idx = neg_idx_all[order]
    neg_vals = neg_vals_all[order]
    return [int(i) for i in neg_idx.tolist()], [float(v) for v in neg_vals.tolist()]

def _select_topk_dims_from_rows(X, W_list, probe_idx, topk=2, topk_per_row=3):
    probe_idx = [int(i) for i in probe_idx]
    topk_per_row = int(topk_per_row)
    D = int(X.size(1))

    counts = np.zeros((D,), dtype=np.int64)
    energy_sum = np.zeros((D,), dtype=np.float64)

    for W in W_list:
        for ridx in probe_idx:
            w = W[int(ridx), :].to(dtype=torch.float32)
            e, _what = _dot_contrib_energy_per_dim(X, w, eps=EPS)
            top_idx = _topk_idx_from_np(e, k=topk_per_row)
            for j in top_idx:
                counts[int(j)] += 1
                energy_sum[int(j)] += float(e[int(j)])

    order = np.lexsort((-energy_sum, -counts))
    topk_idx = [int(order[i]) for i in range(int(topk))]
    return topk_idx, counts, energy_sum

def _dot_contrib_energy_per_dim(X, w_row, eps=EPS):
    X = X.to(dtype=torch.float32)
    w = w_row.to(dtype=torch.float32, device=X.device)

    Xhat = F.normalize(X, dim=1)
    what = F.normalize(w, dim=0)

    C = Xhat * what.view(1, -1) # [N, D]
    energy = C.pow(2).mean(dim=0) # [D]
    energy = energy.detach().cpu().numpy()
    what = what.detach().cpu().numpy()

    return energy, what
    
def _k_at_cdf_threshold(mass_sorted, thr):
    cdf = np.cumsum(mass_sorted)
    thr = float(thr)
    thr = max(0.0, min(1.0, thr))
    k = int(np.searchsorted(cdf, thr, side="left")) + 1
    return int(min(k, int(mass_sorted.size)))

def _majority_sign_over_threshold(X, dim_idx, thr=0.75):
    col = X[:, int(dim_idx)]
    frac_pos = float((col > 0).to(dtype=torch.float32).mean().item())
    frac_neg = float((col < 0).to(dtype=torch.float32).mean().item())
    thr = float(thr)
    if frac_pos >= thr:
        return "+"
    if frac_neg >= thr:
        return "-"
    return "∅"

def _squash_rank_axis(ranks, D, thr, tail_frac=0.10):
    D = int(max(1, D))
    r = ranks.astype(np.float32)
    thr = int(max(1, min(int(thr), D - 1)))
    tail_frac = float(max(1e-6, min(float(tail_frac), 0.99)))

    head_w = (1.0 - tail_frac) * float(D)
    tail_w = tail_frac * float(D)

    x = np.empty_like(r, dtype=np.float32)
    head = (r <= thr)
    x[head] = (r[head] / float(thr)) * head_w

    tail = ~head
    denom = float(max(1, (D - 1 - thr)))
    x[tail] = head_w + ((r[tail] - float(thr)) / denom) * tail_w
    return x

# hooks

def _collect_residual_decomp_to_layer(model, layer_idx, tok_idxs, tokenized):
    L = int(layer_idx)
    tok_idxs = [int(t) for t in tok_idxs]
    run_cache = {}

    comps = []
    comps.append(("embed", "embed"))
    for i in range(0, L+1):
        comps.append((f"attn_{i}", f"L{i}.attn"))
        if i <= L - 1:
            comps.append((f"mlp_{i}", f"L{i}.mlp"))
    
    buckets = {key: {t: [] for t in tok_idxs} for key, _lbl in comps}
    comp_labels = {key: lbl for key, lbl in comps}

    handles = []

    # get embed states
    h_emb = model.model.layers[0].register_forward_pre_hook(
        lambda m, a, k, _c=run_cache: _c.__setitem__("embed", _get_hidden_from_hook_args(a, k).detach().float().cpu()),
        with_kwargs=True,
    )
    handles.append(h_emb)

    # get attn out and mlp out
    for i in range(0, L+1):
        attn = model.model.layers[i].self_attn
        mlp = model.model.layers[i].mlp

        def _mk_attn_hook(ii):
            def _hook(_module, args, output, _c=run_cache):
                _c[f"attn_{ii}"] = output[0].detach().float().cpu()
            return _hook

        def _mk_mlp_hook(ii):
            def _hook(_module, args, output, _c=run_cache):
                _c[f"mlp_{ii}"] = output.detach().float().cpu()
            return _hook

        handles.append(attn.register_forward_hook(_mk_attn_hook(i)))
        if i <= L - 1:
            handles.append(mlp.register_forward_hook(_mk_mlp_hook(i)))

    try:
        for input_ids, base_pos in tqdm(
            tokenized,
            desc=f"Collecting residual decomp to Xpre at L={L}",
            leave=False,
        ):
            run_cache.clear()
            _ = prefill(model, input_ids, base_pos)

            for key, _lbl in comps:
                if key not in run_cache:
                    raise RuntimeError(f"[residual] Missing cache key: {key}")

            for key, _lbl in comps:
                X = run_cache[key][0]
                S = int(X.size(0))
                for t in tok_idxs:
                    if t >= S:
                        continue
                    buckets[key][t].append(X[t].clone())

    finally:
        for h in handles:
            try:
                h.remove()
            except Exception:
                pass

    out = {
        "labels": comp_labels,
        "data": {},
    }
    for key, _lbl in comps:
        out["data"][key] = {}
        for t in tok_idxs:
            vecs = buckets[key][t]
            if vecs:
                out["data"][key][t] = torch.stack(vecs, dim=0) # [N, D]
    return out

def _collect_raw_components_for_layer(model, layer_idx, tok_idxs, tokenized):
    cache_raw = {}
    store = {}
    handles = []
    handles += _register_block_raw_captures(model, layer_idx, cache_raw)
    handles += _capture_qkv_multi(
        model,
        [layer_idx],
        store,
        capture_attn_out=True,
        capture_mlp_out=True,
    )

    R_tok = {t: [] for t in tok_idxs}
    A_tok = copy.deepcopy(R_tok); M_tok = copy.deepcopy(R_tok); Y_tok = copy.deepcopy(R_tok)

    try:
        for input_ids, base_pos in tqdm(
            tokenized,
            desc=f"Collecting raw R/A/M at L={layer_idx}",
            leave=False,
        ):
            for L in list(store.keys()):
                store[L].clear()
            _ = prefill(model, input_ids, base_pos)

            if "raw_L" not in cache_raw or not cache_raw["raw_L"]:
                continue
            raw_L = cache_raw["raw_L"][-1][0]

            entry = store.get(layer_idx, None)
            if entry is None:
                continue
            attn_out = entry.get("attn_out", None)
            mlp_out = entry.get("mlp_out", None)
            if attn_out is None or mlp_out is None:
                continue
            attn_out = attn_out[0]
            mlp_out = mlp_out[0]

            S = raw_L.shape[0]
            for t in tok_idxs:
                if t >= S:
                    continue
                r = raw_L[t].clone()
                a = attn_out[t].clone()
                m = mlp_out[t].clone()
                y = r + a + m
                R_tok[t].append(r)
                A_tok[t].append(a)
                M_tok[t].append(m)
                Y_tok[t].append(y)

    finally:
        for h in handles:
            try:
                h.remove()
            except Exception:
                pass

    out = {}
    for name, bucket in [
        ("R", R_tok),
        ("A", A_tok),
        ("M", M_tok),
        ("Y", Y_tok),
    ]:
        out[name] = {}
        for t, vecs in bucket.items():
            if vecs:
                out[name][t] = torch.stack(vecs, dim=0)
    return out

def _collect_component_mean_activations(
    model,
    tokenized,
    layer_idx, 
    kind,
):
    layer_idx = int(layer_idx)
    if kind not in ("attn", "mlp"):
        raise ValueError
    store = {}
    handles = _capture_qkv_multi(
        model,
        [layer_idx],
        store,
        capture_attn_out=(kind == "attn"),
        capture_mlp_out=(kind == "mlp"),
    )

    try:
        min_len = min(8, min(ids.shape[1] for (ids, _bp) in tokenized))
        acc = None
        n = 0
        for input_ids, base_pos in tqdm(
            tokenized,
            desc=f"Collecting {kind} internals at L={layer_idx}",
            leave=False,
        ):
            store.get(layer_idx, {}).clear()
            _ = prefill(model, input_ids, base_pos)
            entry = store.get(layer_idx, None)
            if not entry:
                continue

            key = "attn_out" if kind == "attn" else "mlp_out"
            Y = entry.get(key, None)
            if Y is None:
                continue
            Y0 = Y[0, :min_len, :].to(dtype=torch.float32).cpu()

            if acc is None:
                acc = torch.zeros_like(Y0)
            acc += Y0
            n += 1

        if acc is None or n == 0:
            return None

        return (acc / float(n)).numpy().astype(np.float32)
    finally:
        for h in handles:
            h.remove()

def _collect_mlp_internals_for_layer(model, layer_idx, tok_idxs, tokenized):
    mlp = model.model.layers[layer_idx].mlp
    attn = model.model.layers[layer_idx].self_attn
    ln = model.model.layers[layer_idx].post_attention_layernorm
    cache = {}

    def _ln_prehook(_module, args, _cache=cache):
        _cache["ln_in"] = args[0].detach().float().cpu()
    h_ln = ln.register_forward_pre_hook(_ln_prehook)

    def _mlp_hook(_module, inputs, output, _cache=cache):
        x = inputs[0]
        with torch.no_grad():
            g = _module.gate_proj(x)
            u = _module.up_proj(x)
            a = _module.act_fn(g)
            z = a * u
            _cache["x"] = x.detach().float().cpu()
            _cache["g"] = g.detach().float().cpu()
            _cache["u"] = u.detach().float().cpu()
            _cache["a"] = a.detach().float().cpu()
            _cache["z"] = z.detach().float().cpu()
            _cache["y"] = output.detach().float().cpu()

    h = mlp.register_forward_hook(_mlp_hook)

    X_tok = {t: [] for t in tok_idxs}
    G_tok = copy.deepcopy(X_tok)
    U_tok = copy.deepcopy(X_tok)
    A_tok = copy.deepcopy(X_tok)
    Z_tok = copy.deepcopy(X_tok)
    Y_tok = copy.deepcopy(X_tok)
    LN_in_tok = copy.deepcopy(X_tok)

    try:
        for input_ids, base_pos in tqdm(
            tokenized,
            desc=f"Collecting MLP internals at L={layer_idx}",
            leave=False,
        ):
            cache.clear()
            _ = prefill(model, input_ids, base_pos)
            assert all(k in cache for k in ["x", "g", "u", "a", "z", "y", "ln_in"])

            x = cache["x"][0]
            g = cache["g"][0]
            u = cache["u"][0]
            a = cache["a"][0]
            z = cache["z"][0]
            y = cache["y"][0]
            ln_in = cache["ln_in"][0]
            S = int(x.shape[0])
            for t in tok_idxs:
                assert t < S
                X_tok[t].append(x[t].clone())
                G_tok[t].append(g[t].clone())
                U_tok[t].append(u[t].clone())
                A_tok[t].append(a[t].clone())
                Z_tok[t].append(z[t].clone())
                Y_tok[t].append(y[t].clone())
                LN_in_tok[t].append(ln_in[t].clone())

    finally:
        for _h in [h, h_ln]:
            try:
                _h.remove()
            except Exception:
                pass

    out = {"X": {}, "G": {}, "U": {}, "A": {}, "Z": {}, "Y": {}, "LN_in": {}}
    for name, bucket in [
        ("X", X_tok),
        ("G", G_tok),
        ("U", U_tok),
        ("A", A_tok),
        ("Z", Z_tok),
        ("Y", Y_tok),
        ("LN_in", LN_in_tok),
    ]:
        for t, vecs in bucket.items():
            if vecs:
                out[name][t] = torch.stack(vecs, dim=0)

    return out

def _collect_mlp_grid_mean_tensors(
    model,
    tokenized,
    layer_idx,
    max_tok=9,
):
    L = int(layer_idx)
    blk = model.model.layers[L]
    mlp = blk.mlp
    ln = blk.post_attention_layernorm

    cache = {}
    handles = []

    def _ln_prehook(_module, args, _cache=cache):
        _cache["rms_in"] = args[0].detach()

    def _mlp_hook(_module, inputs, output, _cache=cache):
        x = inputs[0]
        with torch.no_grad():
            g = _module.gate_proj(x)
            u = _module.up_proj(x)
            a = _module.act_fn(g)
            z = a * u
            y = output

            _cache["rms_out"] = x.detach()
            _cache["gate_out"] = g.detach()
            _cache["up_out"] = u.detach()
            _cache["act_out"] = a.detach()
            _cache["down_in"] = z.detach()
            _cache["down_out"] = y.detach()

    h1 = ln.register_forward_pre_hook(_ln_prehook)
    h2 = mlp.register_forward_hook(_mlp_hook)
    handles.extend([h1, h2])

    keys = ["rms_in", "rms_out", "up_out", "gate_out", "act_out", "down_in", "down_out"]
    acc = {k: None for k in keys}
    # Sum-of-squares for per-dim std (all keys)
    acc_sq = {k: None for k in keys}
    # Per-sample L2 norms: sum and sum-of-squares for mean/std of ||X||
    norm_acc = {k: None for k in keys}
    norm_sq_acc = {k: None for k in keys}
    # Accumulate per-sample indicators for mean-of-frac.
    gate_pos_acc = None
    nogamma_acc = None       # mean gate without gamma
    nogamma_pos_acc = None   # per-sample (gate_nogamma > 0)
    W_gate_t = mlp.gate_proj.weight.detach().float()  # (d_ffn, d_model), on device
    n = 0

    try:
        for input_ids, base_pos in tqdm(
            tokenized,
            desc=f"Collecting MLP grid means at L={L}",
        ):
            cache.clear()
            T = min(max_tok, input_ids.shape[1])
            input_ids_t = input_ids[:, :T]
            base_pos_t = base_pos[:, :T]
            _ = prefill(model, input_ids_t, base_pos_t)
            if not all(k in cache for k in keys):
                continue

            B = 0
            for k in keys:
                X = cache[k][B, :, :].to(dtype=torch.float32)
                if acc[k] is None:
                    acc[k] = torch.zeros_like(X, device=X.device, dtype=torch.float32)
                    acc_sq[k] = torch.zeros_like(X, device=X.device, dtype=torch.float32)
                    norm_acc[k] = torch.zeros(X.shape[0], device=X.device, dtype=torch.float32)
                    norm_sq_acc[k] = torch.zeros(X.shape[0], device=X.device, dtype=torch.float32)
                acc[k] += X
                acc_sq[k] += X ** 2
                norms = torch.norm(X, dim=-1)  # (T,)
                norm_acc[k] += norms
                norm_sq_acc[k] += norms ** 2

            gate_pos = (cache["gate_out"][B, :T, :].float() > 0).float()
            if gate_pos_acc is None:
                gate_pos_acc = torch.zeros_like(gate_pos)
            gate_pos_acc += gate_pos

            # Gate without gamma: W_gate @ (x / RMS(x))
            x = cache["rms_in"][B, :T, :].float()
            rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + 1e-6)
            x_normed = x / rms
            gate_ng = x_normed @ W_gate_t.T  # (T, d_ffn)
            if nogamma_acc is None:
                nogamma_acc = torch.zeros_like(gate_ng)
                nogamma_pos_acc = torch.zeros_like(gate_ng)
            nogamma_acc += gate_ng
            nogamma_pos_acc += (gate_ng > 0).float()
            n += 1

        if n == 0:
            return None

        acts = {}
        for k in keys:
            acts[k] = (acc[k] / float(n)).detach().cpu().numpy().astype(np.float32)
            acts[k + "_sq"] = (acc_sq[k] / float(n)).detach().cpu().numpy().astype(np.float32)
            acts[k + "_norm_mean"] = (norm_acc[k] / float(n)).detach().cpu().numpy().astype(np.float32)
            acts[k + "_norm_sq"] = (norm_sq_acc[k] / float(n)).detach().cpu().numpy().astype(np.float32)
        acts["gate_pos_frac"] = (gate_pos_acc / float(n)).detach().cpu().numpy().astype(np.float32)
        acts["gate_nogamma"] = (nogamma_acc / float(n)).detach().cpu().numpy().astype(np.float32)
        acts["nogamma_pos_frac"] = (nogamma_pos_acc / float(n)).detach().cpu().numpy().astype(np.float32)
 
        W_up = mlp.up_proj.weight.detach().float().cpu().numpy().astype(np.float32)
        W_gate = mlp.gate_proj.weight.detach().float().cpu().numpy().astype(np.float32)
        W_down = mlp.down_proj.weight.detach().float().cpu().numpy().astype(np.float32)

        projs = {
            "up_proj": W_up,
            "gate_proj": W_gate,
            "down_proj": W_down,
        }

        return {"acts": acts, "projs": projs, "n": int(n)}

    finally:
        for h in handles:
            h.remove()

def _collect_mlp_in_gradients_for_single_zdim(
    model,
    layer_idx,
    tok_idx,
    tokenized,
    z_dim,
):
    mlp = model.model.layers[layer_idx].mlp
    grads = []
    cache = {}
    z_dim = int(z_dim)

    def _mlp_prehook(_module, args):
        x = args[0]
        x2 = x.detach().clone().requires_grad_(True)
        cache["x"] = x2
        return (x2,)

    h_pre = mlp.register_forward_pre_hook(_mlp_prehook)

    try:
        with _no_param_grads(model):
            for input_ids, base_pos in tqdm(
                tokenized,
                desc=f"[decompose_mlp_in] grads @ L={layer_idx} tok={tok_idx} z_dim={z_dim}",
                leave=False,
            ):
                cache.clear()
                model.zero_grad(set_to_none=True)

                _ = model(
                    input_ids=input_ids.to(next(model.parameters()).device),
                    position_ids=base_pos.to(next(model.parameters()).device),
                    use_cache=False,
                    output_attentions=False,
                    output_hidden_states=False,
                )

                x = cache.get("x", None)
                if x is None:
                    continue

                g = mlp.gate_proj(x)
                u = mlp.up_proj(x)
                a = mlp.act_fn(g)
                z = a * u

                z0 = z[:, tok_idx, z_dim].to(dtype=torch.float32)
                f = (z0 ** 2).sum()
                f.backward()

                gx = x.grad[:, tok_idx, :].detach().float().cpu()
                grads.append(gx[0].clone())

    finally:
        try:
            h_pre.remove()
        except Exception:
            pass

    if not grads:
        return None

    return torch.stack(grads, dim=0)

# Parsing functions

def parse_overrides(s):
    """'12=0,42=1' -> [(12,0),(42,1)]"""
    if not s: return []
    out = []
    for part in s.split(","):
        if not part: continue
        ti, rp = part.split("=")
        out.append((int(ti), int(rp)))
    return out

def _parse_component_spec(spec):
    if spec is None:
        return None, None
    s = str(spec).strip()
    if not s:
        return None, None
    s_low = s.lower()

    if s_low == "embed":
        return "embed", "embed"

    if "." in s_low:
        a, b = s_low.split(".", 1)
        if a in ("attn", "mlp") and b.isdigit():
            idx = int(b)
            key = f"{a}_{idx}"
            return key, f"{a}.{idx}"
    
    raise ValueError(f"Invalid component spec: {spec}")

def _append_suffix(path, suffix):
    if not suffix:
        return path
    root, ext = os.path.splitext(path)
    return f"{root}{suffix}{ext}"

# Forward & capture functions

@torch.no_grad()
def prefill(model, input_ids, position_ids, return_hidden_states: bool = False):
    device = next(model.parameters()).device
    out = model(
        input_ids=input_ids.to(device),
        position_ids=position_ids.to(device),
        use_cache=False,
        output_attentions=True,
        output_hidden_states=True,
    )
    if return_hidden_states:
        return out.attentions, out.hidden_states
    return out.attentions # tuple(len=layers) of [B, H, Q, K]

def _capture_qkv_multi(model, layer_idxs, cache, capture_attn_out=False, capture_mlp_out=False):
    handles = []
    for L in layer_idxs:
        attn = model.model.layers[L].self_attn
        num_heads = model.config.num_attention_heads
        num_kv = model.config.num_key_value_heads
        num_groups = max(1, num_heads // max(1, num_kv))
        head_dim = model.config.head_dim

        def _mk_hook(L, attn_layer):
            def hook(_module, args, kwargs):
                hidden_states = kwargs["hidden_states"]
                cos, sin = kwargs["position_embeddings"]
                B, S, _ = hidden_states.shape

                q = attn_layer.q_proj(hidden_states).view(B, S, num_heads, head_dim)
                k = attn_layer.k_proj(hidden_states).view(B, S, num_kv, head_dim)
                v = attn_layer.v_proj(hidden_states).view(B, S, num_kv, head_dim)
                q = attn_layer.q_norm(q).transpose(1, 2).contiguous()
                k = attn_layer.k_norm(k).transpose(1, 2).contiguous()
                v = v.transpose(1, 2).contiguous()

                from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                if num_kv != num_heads:
                    k = repeat_kv(k, num_groups)
                    v = repeat_kv(v, num_groups)
                cache[L] = {
                    "q": q.detach().float().cpu(),
                    "k": k.detach().float().cpu(),
                    "v": v.detach().float().cpu(),
                    "residual": hidden_states.detach().float().cpu(),
                }
            return hook

        h_pre = attn.register_forward_pre_hook(_mk_hook(L, attn), with_kwargs=True)
        handles.append(h_pre)

        if capture_attn_out:
            def _mk_fwd_hook(L_):
                def fwd_hook(_module, args, output):
                    attn_out = output[0]
                    cache[L_]["attn_out"] = attn_out.detach().float().cpu()
                return fwd_hook
            h_fwd = attn.register_forward_hook(_mk_fwd_hook(L))
            handles.append(h_fwd)

        if capture_mlp_out:
            mlp = model.model.layers[L].mlp
            def _mk_mlp_fwd_hook(L_):
                def fwd_hook(_module, args, output, _cache=cache):
                    entry = _cache.setdefault(L_, {})
                    entry["mlp_out"] = output.detach().float().cpu()
                return fwd_hook
            h_mlp = mlp.register_forward_hook(_mk_mlp_fwd_hook(L))
            handles.append(h_mlp)

    return handles

def _scan_sink_attention_only(model, tokenized, scan_layers):
    per_layer_acc = {
        L: {"sink_attn_h": []}
        for L in scan_layers
    }

    min_len = min(ids.shape[1] for (ids, _bp) in tokenized)
    last_q = min_len - 1

    for input_ids, base_pos in tqdm(tokenized, desc="Scanning (attn only)", position=0, leave=False):
        attns = prefill(model, input_ids, base_pos)

        for L in scan_layers:
            hm_all = _pick_all_heads_with_caches(model, attns, L)
            sink_qmean_per_head = hm_all[:, 4:, 0].mean(dim=1)
            per_layer_acc[L]["sink_attn_h"].append(sink_qmean_per_head.detach().cpu())
            
    stats = []
    for L in sorted(per_layer_acc.keys()):
        acc = per_layer_acc[L]
        sink_mu, sink_var = _reduce_headwise(acc["sink_attn_h"])
        stats.append({
            "sink_attn": sink_mu,
            "sink_attn_var": sink_var,
            "layer": L,
        })

    return stats

@contextmanager
def _no_param_grads(model):
    req = []
    for p in model.parameters():
        req.append(p.requires_grad)
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p, r in zip(model.parameters(), req):
            p.requires_grad_(r)

def compute_cosine_series(q, k, head_idx, k_sink_idx, q_positions):
    kv = k[0, head_idx, k_sink_idx]
    kn = F.normalize(kv, dim=0)

    series = []
    for qi in q_positions:
        qv = q[0, head_idx, qi]
        qn = F.normalize(qv, dim=0)
        cos = float(torch.dot(qn, kn))
        series.append((qi, cos))
    return series, float(kv.norm().item())

# Run functions

def pick_head(attentions, layer_idx, head_idx):
    attn_l = attentions[layer_idx]
    return attn_l[0, head_idx].detach().float().cpu().numpy()

def _pick_head_with_caches(model, attns, layer_idx, head_idx):
    if hasattr(model, "_lower_attn_cache") and (layer_idx in model._lower_attn_cache):
        return pick_head(model._lower_attn_cache, layer_idx, head_idx)
    return pick_head(attns, layer_idx, head_idx)

def _pick_all_heads_with_caches(model, attns, layer_idx):
    src = model._lower_attn_cache \
        if (hasattr(model, "_lower_attn_cache") and (layer_idx in model._lower_attn_cache)) \
        else attns
    a = src[layer_idx] # [B, H, Q, K]
    return a[0].detach().float().cpu()

# plots
def _tok0_special_dims_from_act(A, mult_global=50.0, mult_dim=5.0, positive_only=False):
    A = np.asarray(A, dtype=np.float32)
    if A.ndim != 2 or A.shape[0] < 2:
        return []

    if positive_only:
        tok0 = A[0, :]
        # Only consider dims where tok0 is positive
        pos_mask_tok0 = tok0 > 0.0

        # Global mean over all positive entries
        pos_all = A[A > 0.0]
        global_mean = float(np.mean(pos_all)) if pos_all.size > 0 else 1e-12
        thr_global = float(mult_global) * max(1e-12, global_mean)
        c_global = tok0 >= thr_global

        # Per-dim mean over positive values of other tokens
        others = A[1:, :]
        others_pos = np.where(others > 0.0, others, 0.0)
        others_pos_count = np.sum(others > 0.0, axis=0).astype(np.float32)
        others_pos_count = np.maximum(others_pos_count, 1.0)
        dim_mean_non0 = np.sum(others_pos, axis=0) / others_pos_count
        thr_dim = float(mult_dim) * np.maximum(1e-12, dim_mean_non0)
        c_dim = tok0 >= thr_dim

        idx = np.where(pos_mask_tok0 & c_global & c_dim)[0]
    else:
        absA = np.abs(A)
        tok0 = absA[0, :]

        global_mean = float(np.mean(absA))
        thr_global = float(mult_global) * max(1e-12, global_mean)
        c_global = tok0 >= thr_global

        dim_mean_non0 = np.mean(absA[1:, :], axis=0)
        thr_dim = float(mult_dim) * np.maximum(1e-12, dim_mean_non0)
        c_dim = tok0 >= thr_dim

        idx = np.where(c_global & c_dim)[0]
    return idx.astype(np.int32).tolist()


def _special_dims_binned_ticks(special_dims, D, n_bins):
    special_dims = sorted(set(int(d) for d in special_dims if 0 <= int(d) < int(D)))
    if not special_dims:
        return []

    n_bins = max(1, int(n_bins))
    edges = np.linspace(0, D, n_bins + 1)
    ticks = []
    for b in range(n_bins):
        lo = int(math.floor(edges[b]))
        hi = int(math.floor(edges[b + 1]))
        if b == n_bins - 1:
            in_bin = [d for d in special_dims if lo <= d < D]
        else:
            in_bin = [d for d in special_dims if lo <= d < hi]
        if in_bin:
            ticks.append(in_bin[0])
    return ticks


def _rank_act_outlier_dims(A, mult_global=50.0, mult_dim=5.0, positive_only=False):
    A = np.asarray(A, dtype=np.float32)
    if A.ndim != 2 or A.shape[0] < 1:
        return []

    tok0_abs = np.abs(A[0, :])
    special = _tok0_special_dims_from_act(A, mult_global=float(mult_global), mult_dim=float(mult_dim), positive_only=bool(positive_only))
    ranked = sorted(
        set(int(d) for d in special if 0 <= int(d) < int(A.shape[1])),
        key=lambda d: -float(tok0_abs[int(d)]),
    )
    return ranked


def _filter_ranked_act_outliers_by_top1(A, ranked_dims, min_rel_to_top1):
    A = np.asarray(A, dtype=np.float32)
    if A.ndim != 2 or A.shape[0] < 1:
        return []

    D = int(A.shape[1])
    ranked = [int(d) for d in (ranked_dims or []) if 0 <= int(d) < D]
    if not ranked:
        return []

    tok0_abs = np.abs(A[0, :])
    top1 = float(tok0_abs[int(ranked[0])])
    rel = float(min_rel_to_top1)
    if top1 > 0.0 and rel > 0.0:
        thr = rel * top1
        ranked = [int(d) for d in ranked if float(tok0_abs[int(d)]) > thr]
    return ranked


def _rank_proj_dims_from_focus_vectors(
    M,
    focus_input_dims,
    focus_scalars,
    min_rel_to_top1,
):
    M = np.asarray(M, dtype=np.float32)
    if M.ndim != 2:
        return []
    R, D = int(M.shape[0]), int(M.shape[1])
    focus = [int(d) for d in (focus_input_dims or []) if 0 <= int(d) < D]
    if not focus:
        return []

    if isinstance(focus_scalars, dict):
        x_focus = np.asarray([float(focus_scalars.get(int(d), 0.0)) for d in focus], dtype=np.float32)
    elif focus_scalars is None:
        x_focus = np.ones((len(focus),), dtype=np.float32)
    else:
        ws = np.asarray(focus_scalars, dtype=np.float32).reshape(-1)
        if ws.size == len(focus):
            x_focus = ws.astype(np.float32)
        else:
            x_focus = np.ones((len(focus),), dtype=np.float32)

    contrib = M[:, focus] * x_focus[np.newaxis, :]
    scores = np.abs(np.sum(contrib, axis=1))

    ranked = np.argsort(-scores).astype(np.int32).tolist()
    ranked = [int(r) for r in ranked if 0 <= int(r) < R]
    if not ranked:
        return []

    top1 = float(scores[int(ranked[0])])
    rel = float(min_rel_to_top1)
    if top1 > 0.0 and rel > 0.0:
        thr = rel * top1
        ranked = [int(r) for r in ranked if float(scores[int(r)]) > thr]
    return ranked

def _select_spaced_outlier_dims(ranked_dims, axis_size, max_keep=4, min_dist=None):
    axis_size = int(axis_size)
    if axis_size <= 0:
        return []

    keep = int(max(0, max_keep))
    if keep == 0:
        return []

    if min_dist is None:
        min_dist = max(1, int(math.ceil(axis_size / 8.0)))
    else:
        min_dist = max(1, int(min_dist))

    chosen = []
    for d in ranked_dims:
        di = int(d)
        if di < 0 or di >= axis_size:
            continue
        if not chosen:
            chosen.append(di)
            if len(chosen) >= keep:
                break
            continue

        if min(abs(di - sj) for sj in chosen) >= min_dist:
            chosen.append(di)
            if len(chosen) >= keep:
                break
    return chosen


def _dims_title_block(ranked_dims, label="top dims", max_show=12, per_line=4):
    dims = [int(d) for d in (ranked_dims or [])]
    if not dims:
        return f"{label}: none"

    keep = int(max(1, max_show))
    chunk = int(max(1, per_line))
    shown = [str(int(d)) for d in dims[:keep]]
    if len(dims) > keep:
        remaining = len(dims) - keep
        shown.append(f"[+{remaining}]")

    lines = []
    for i in range(0, len(shown), chunk):
        lines.append(" > ".join(shown[i:i + chunk]))

    if not lines:
        return f"{label}: none"
    lines[0] = f"{label}: {lines[0]}"
    return "\n".join(lines)


def _set_panel_title(ax, name, subtitle, fontsize=10):
    # Place name and subtitle at fixed axes coordinates so all panels share a common top line.
    ax.set_title("")
    ax.text2D(
        0.5,
        1.07,
        str(name),
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=fontsize,
        clip_on=False,
    )
    ax.text2D(
        0.5,
        1.03,
        str(subtitle),
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=fontsize,
        clip_on=False,
    )


def _focus_input_dims_from_act(A, max_keep):
    A = np.asarray(A, dtype=np.float32)
    if A.ndim != 2 or A.shape[0] < 1:
        return []
    keep = int(max(1, min(int(max_keep), int(A.shape[1]))))
    tok0_abs = np.abs(A[0, :])
    special = _tok0_special_dims_from_act(A, mult_global=50.0, mult_dim=5.0)
    outlier_order = sorted(
        set(int(d) for d in special if 0 <= int(d) < int(A.shape[1])),
        key=lambda d: -float(tok0_abs[int(d)]),
    )
    tok0_order = np.argsort(-tok0_abs).astype(np.int32).tolist()

    chosen = []
    chosen_set = set()
    for d in outlier_order:
        if len(chosen) >= keep:
            break
        chosen.append(int(d))
        chosen_set.add(int(d))

    if len(chosen) < keep:
        for d in tok0_order:
            di = int(d)
            if di in chosen_set:
                continue
            chosen.append(di)
            chosen_set.add(di)
            if len(chosen) >= keep:
                break
    return chosen


def _pick_proj_background_input_dims(M, focus_dims, total_bins=8, total_target=8):
    M = np.asarray(M, dtype=np.float32)
    _R, D = int(M.shape[0]), int(M.shape[1])
    focus_set = set(int(d) for d in (focus_dims or []) if 0 <= int(d) < D)
    target_total = int(max(0, total_target))
    n_bg = int(max(0, min(D, target_total - len(focus_set))))
    if n_bg == 0 or D == 0:
        return []

    n_bins = int(max(1, total_bins))
    edges = np.linspace(0, D, n_bins + 1)

    def _bin_of_dim(dim_idx):
        pos = int(np.searchsorted(edges, int(dim_idx), side="right") - 1)
        return int(min(max(pos, 0), n_bins - 1))

    occupied_bins = set(_bin_of_dim(d) for d in focus_set)

    def _pick_mid_in_bin(bin_idx, used):
        lo = int(math.floor(edges[bin_idx]))
        hi = int(math.floor(edges[bin_idx + 1]))
        if bin_idx == n_bins - 1:
            hi = D
        lo = max(0, min(lo, D - 1))
        hi = max(lo + 1, min(hi, D))
        mid = int((lo + hi - 1) // 2)
        if mid not in focus_set and mid not in used:
            return mid
        for off in range(1, max(mid - lo, hi - 1 - mid) + 1):
            left = mid - off
            right = mid + off
            if lo <= left < hi and left not in focus_set and left not in used:
                return int(left)
            if lo <= right < hi and right not in focus_set and right not in used:
                return int(right)
        return None

    bg = []
    used = set()
    for b in range(n_bins):
        if b in occupied_bins:
            continue
        picked = _pick_mid_in_bin(b, used)
        if picked is None:
            continue
        bg.append(int(picked))
        used.add(int(picked))
        if len(bg) >= n_bg:
            break

    if len(bg) < n_bg:
        for b in range(n_bins):
            picked = _pick_mid_in_bin(b, used)
            if picked is None:
                continue
            bg.append(int(picked))
            used.add(int(picked))
            if len(bg) >= n_bg:
                break

    if len(bg) < n_bg:
        fallback = np.linspace(0, max(0, D - 1), max(1, target_total)).astype(np.int32).tolist()
        for cc in fallback:
            ci = int(cc)
            if ci in focus_set or ci in used:
                continue
            bg.append(ci)
            used.add(ci)
            if len(bg) >= n_bg:
                break

    return bg

def _plot_act3d_lines(ax, A, name, max_dims_act=4096, mult_global=50.0, mult_dim=5.0, positive_only=False):
    A = np.asarray(A, dtype=np.float32)
    T, D = int(A.shape[0]), int(A.shape[1])
    ranked_special = _rank_act_outlier_dims(A, mult_global=float(mult_global), mult_dim=float(mult_dim), positive_only=bool(positive_only))
    ranked_special = _filter_ranked_act_outliers_by_top1(
        A,
        ranked_special,
        0.10,
    )
    y_ticks = _select_spaced_outlier_dims(
        ranked_special,
        axis_size=D,
        max_keep=4,
        min_dist=max(1, int(math.ceil(D / 8.0))),
    )
    title_topk = 4
    title_dims = [int(d) for d in ranked_special[:title_topk]]
    y_idx = np.arange(0, D, dtype=np.int32)
    if y_idx.size == 0:
        y_idx = np.arange(0, D, dtype=np.int32)

    ax.plot(
        np.zeros_like(y_idx, dtype=np.int32),
        y_idx,
        A[0, y_idx],
        color="magenta",
        linewidth=2.0,
        alpha=0.95,
    )

    for t in range(1, T):
        xs = np.full_like(y_idx, t, dtype=np.int32)
        ys = y_idx
        zs = A[t, y_idx]
        ax.plot(xs, ys, zs, color="royalblue", linewidth=0.9, alpha=0.95)

    _set_panel_title(ax, name, _dims_title_block(ranked_special, label="outliers", max_show=title_topk, per_line=4), fontsize=10)
    ax.set_xlabel("token idx")
    ax.set_ylabel("dim")
    ax.set_zlabel("activation value")
    ax.view_init(elev=22, azim=-60)

    if y_ticks:
        ax.set_yticks(y_ticks)
        ax.set_yticklabels(
            [str(int(d)) for d in y_ticks],
            fontsize=8,
            fontweight="bold",
        )
        ax.yaxis.set_tick_params(pad=-5)
    else:
        ax.set_yticks([])
        ax.yaxis.set_major_locator(ticker.NullLocator())

    ax.set_xticks(list(range(T)))
    ax.set_xticklabels([str(i) for i in range(T)], fontsize=8)
    return title_dims


def _plot_proj3d_lines(
    ax,
    M,
    name,
    input_special_dims=None,
    input_special_scalars=None,
    input_label="input dim",
    output_label="output dim",
    max_dims_proj=4096,
    *,
    max_keep,
    z_label="weight",
    output_candidate_dims=None,
):
    M = np.asarray(M, dtype=np.float32)
    R, D = int(M.shape[0]), int(M.shape[1])  # [out_dim, in_dim]

    keep = int(max(1, min(int(max_keep), D)))
    dims = [int(d) for d in (input_special_dims or []) if 0 <= int(d) < D]

    focus_dims = [int(d) for d in dims[:keep]]
    focus_set = set(focus_dims)

    # --- y-tick selection (always use default absolute-contribution ranking) ---
    out_cands = [int(d) for d in (output_candidate_dims or []) if 0 <= int(d) < R]
    if focus_dims:
        ranked_special_y = _rank_proj_dims_from_focus_vectors(
            M,
            focus_dims,
            input_special_scalars,
            0.10,
        )
        ranked_title_y = ranked_special_y
    else:
        ranked_special_y = []
        ranked_title_y = []

    min_dist = max(1, int(math.ceil(R / 8.0)))
    max_y = 4
    y_ticks = []
    for d in ranked_special_y:
        di = int(d)
        if di < 0 or di >= R or di in y_ticks:
            continue
        if not y_ticks or min(abs(di - sj) for sj in y_ticks) >= min_dist:
            y_ticks.append(di)
        if len(y_ticks) >= max_y:
            break

    y_idx = np.arange(0, R, dtype=np.int32)
    if y_idx.size == 0:
        y_idx = np.arange(0, R, dtype=np.int32)

    # --- background column selection ---
    if out_cands and focus_dims:
        # Pick non-focus input dims that have the highest energy at the top
        # output dims from the default (absolute) ranking.  These are the
        # "competing paths" — columns that also drive the big output dims,
        # making them non-selective to the focus inputs.
        default_ranked_y = _rank_proj_dims_from_focus_vectors(
            M, focus_dims, input_special_scalars, 0.10,
        )
        # Top output dims by absolute contribution (e.g. 1838)
        top_abs_y = [int(d) for d in default_ranked_y[:4] if 0 <= int(d) < R]
        if top_abs_y:
            # For these output dims, find the non-focus input dims with largest weight
            sub = np.abs(M[top_abs_y, :])  # [len(top_abs_y), D]
            col_scores = np.max(sub, axis=0)  # [D]
            col_ranked = np.argsort(-col_scores).tolist()
            bg_dims = []
            n_bg = 8
            for ci in col_ranked:
                ci = int(ci)
                if ci in focus_set:
                    continue
                if not bg_dims or min(abs(ci - b) for b in bg_dims) >= max(1, D // 16):
                    bg_dims.append(ci)
                if len(bg_dims) >= n_bg:
                    break
        else:
            bg_dims = _pick_proj_background_input_dims(M, focus_dims, total_bins=8, total_target=8)
    else:
        bg_dims = _pick_proj_background_input_dims(
            M,
            focus_dims,
            total_bins=8,
            total_target=8,
        )

    for cc in bg_dims:
        ys = y_idx
        xs = np.full_like(y_idx, int(cc), dtype=np.int32)
        zs = M[y_idx, int(cc)]
        ax.plot(xs, ys, zs, color="seagreen", linewidth=1.2, alpha=0.90)

    for cc in focus_dims:
        ys = y_idx
        xs = np.full_like(y_idx, int(cc), dtype=np.int32)
        zs = M[y_idx, int(cc)]
        ax.plot(xs, ys, zs, color="magenta", linewidth=1.9, alpha=0.95)

    _set_panel_title(
        ax,
        name,
        _dims_title_block(ranked_title_y, label="top dims", max_show=4, per_line=4),
        fontsize=10,
    )
    ax.set_xlabel(input_label)
    ax.set_ylabel(output_label)
    ax.set_zlabel(z_label)
    ax.view_init(elev=22, azim=-60)

    if focus_dims:
        ax.set_xticks(focus_dims)
        ax.set_xticklabels(
            [str(int(d)) for d in focus_dims],
            fontsize=7,
            fontweight="bold",
        )
    else:
        ax.set_xticks([])

    if y_ticks:
        ax.set_yticks(y_ticks)
        ax.set_yticklabels([str(int(r)) for r in y_ticks], fontsize=7, fontweight="bold")
    else:
        ax.set_yticks([])
        ax.yaxis.set_major_locator(ticker.NullLocator())
    return np.asarray(focus_dims, dtype=np.int32)


def _plot_mlp_grid_3d(
    acts,
    projs,
    out_path,
    title,
    max_dims_act=4096,
    max_dims_proj=4096,
    *,
    max_keep,
):
    order = [
        "rms_in",
        "rms_out",
        "up_proj",
        "gate_proj",
        "up_out",
        "gate_out",
        "act_out",
        "down_in",
        "down_proj",
        "down_out",
    ]
    proj_prev = {
        "up_proj": "rms_out",
        "gate_proj": "rms_out",
        "down_proj": "down_in",
    }
    # Proj panels that use output-side candidates for competing-path background
    proj_next = {
        "up_proj": "up_out",
        "gate_proj": "gate_out",
        "down_proj": "down_out",
    }

    _default_mult = (50.0, 5.0)

    fig = plt.figure(figsize=(22.0, 9.8))
    act_special_cache = {}

    # gate_out: only positive values matter (SiLU kills negatives)
    _positive_only_stages = {"gate_out"}

    # Pre-compute activation outliers so proj panels can use next-stage info
    mg, md = _default_mult
    for key in order:
        if key in acts:
            A = np.asarray(acts[key], dtype=np.float32)
            po = key in _positive_only_stages
            ranked = _rank_act_outlier_dims(A, mult_global=mg, mult_dim=md, positive_only=po)
            ranked = _filter_ranked_act_outliers_by_top1(A, ranked, 0.10)
            act_special_cache[key] = [int(d) for d in ranked[:4]]

    for i, key in enumerate(order):
        r, c = divmod(i, 5)
        ax = fig.add_subplot(2, 5, r * 5 + c + 1, projection="3d")

        if key in acts:
            _plot_act3d_lines(
                ax,
                acts[key],
                key,
                max_dims_act=max_dims_act,
                mult_global=mg,
                mult_dim=md,
                positive_only=(key in _positive_only_stages),
            )
            continue

        if key in projs:
            prev_key = proj_prev.get(key, None)
            if prev_key in act_special_cache:
                dims = [int(d) for d in act_special_cache.get(prev_key, [])]
            elif prev_key in acts:
                dims = _focus_input_dims_from_act(acts[prev_key], max_keep=int(max(1, max_keep)))
            else:
                dims = []

            input_special_scalars = None
            if prev_key in acts:
                A_prev = np.asarray(acts[prev_key], dtype=np.float32)
                if A_prev.ndim == 2 and A_prev.shape[0] >= 1:
                    tok0_prev = A_prev[0, :]
                    input_special_scalars = {
                        int(d): float(tok0_prev[int(d)])
                        for d in dims
                        if 0 <= int(d) < int(tok0_prev.shape[0])
                    }

            # Get output-side candidate dims for y-tick selection if available
            next_key = proj_next.get(key, None)
            out_cands = None
            if next_key is not None and next_key in act_special_cache:
                out_cands = act_special_cache[next_key]

            M_show = np.asarray(projs[key], dtype=np.float32)
            in_label = f"{prev_key} dim (input)" if prev_key is not None else "input dim"
            out_label = f"{key.replace('_proj', '_out')} dim (output)"
            panel_name = key
            _plot_proj3d_lines(
                ax,
                M_show,
                panel_name,
                input_special_dims=dims,
                input_special_scalars=input_special_scalars,
                input_label=in_label,
                output_label=out_label,
                max_dims_proj=max_dims_proj,
                max_keep=int(max(1, max_keep)),
                z_label="weight",
                output_candidate_dims=out_cands,
            )
            continue

        ax.set_axis_off()

    fig.suptitle(title, fontsize=12, y=0.995)
    fig.tight_layout(rect=[0.01, 0.02, 0.99, 0.97])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _print_mlp_downproj_outlier_contrib_stacked(
    acts,
    projs,
    out_path,
    title,
):
    Z = np.asarray(acts["down_in"], dtype=np.float32)
    Y = np.asarray(acts["down_out"], dtype=np.float32)
    W = np.asarray(projs["down_proj"], dtype=np.float32)

    if Z.ndim != 2 or Y.ndim != 2 or W.ndim != 2:
        return False
    
    if int(W.shape[1]) != int(Z.shape[1]) or int(W.shape[0]) != int(Y.shape[1]):
        print("[print_mlp_downproj_outlier_contrib_stacked] Shape mismatch.")
        return False

    tok_ref = 0
    tok_cmp = 8
    if int(Z.shape[0]) <= tok_cmp or int(Y.shape[0]) <= tok_cmp:
        print("[print_mlp_downproj_outlier_contrib_stacked] Too few tokens.")
        return False

    z0 = Z[tok_ref, :]
    y0 = Y[tok_ref, :]
    z8 = Z[tok_cmp, :]
    y8 = Y[tok_cmp, :]

    outlier_dims = _filter_ranked_act_outliers_by_top1(
        Y,
        _rank_act_outlier_dims(Y, mult_global=50.0, mult_dim=5.0),
        0.10,
    )
    outlier_dims = [int(d) for d in outlier_dims]
    outlier_dims = sorted(outlier_dims, key=lambda d: -float(np.abs(y0[int(d)])))
    if not outlier_dims:
        print("[print_mlp_downproj_outlier_contrib_stacked] No outlier dimensions found.")
        return False

    ranked_top_dims = np.argsort(-np.abs(y0)).astype(np.int32).tolist()
    ranked_top_dims = [int(d) for d in ranked_top_dims if 0 <= int(d) < int(W.shape[0])]

    row_top_k = 4
    contrib_top_k = 8
    outlier_dims = [int(d) for d in outlier_dims[:row_top_k]]
    ranked_top_dims = [int(d) for d in ranked_top_dims[:row_top_k]]

    k = int(min(len(outlier_dims), len(ranked_top_dims)))
    if k < 1:
        print("[print_mlp_downproj_outlier_contrib_stacked] No top k dimensions found.")
        return False

    outlier_dims = outlier_dims[:k]
    ranked_top_dims = ranked_top_dims[:k]

    def _top_contrib_payload(target_dim, contrib_top_k):
        contrib_0 = W[int(target_dim), :] * z0
        contrib_8 = W[int(target_dim), :] * z8
        abs_contrib_0 = np.abs(contrib_0)
        abs_contrib_8 = np.abs(contrib_8)

        top_k_eff = int(min(int(contrib_top_k), int(abs_contrib_0.size), int(abs_contrib_8.size)))
        top_idx_0 = np.argsort(-abs_contrib_0).astype(np.int32).tolist()[:top_k_eff]
        top_idx_8 = np.argsort(-abs_contrib_8).astype(np.int32).tolist()[:top_k_eff]

        mean_val_0 = float(np.mean(abs_contrib_0))
        mean_val_8 = float(np.mean(abs_contrib_8))

        bar_vals_0 = np.asarray(
            [float(abs_contrib_0[int(j)]) for j in top_idx_0] + [mean_val_0],
            dtype=np.float32,
        )
        bar_vals_8 = np.asarray(
            [float(abs_contrib_8[int(j)]) for j in top_idx_8] + [mean_val_8],
            dtype=np.float32,
        )
        bar_lbls = [str(i + 1) for i in range(top_k_eff)] + ["mean"]
        return bar_vals_0, top_idx_0, bar_vals_8, top_idx_8, bar_lbls

    def _draw_contrib_bar(
        ax, 
        bar_vals_0, 
        top_dims_0,
        bar_vals_8,
        top_dims_8,
        rank_lbls, 
        main_color_0,
        main_color_8,
        *,
        show_legend=False,
    ):
        xpos = np.arange(bar_vals_0.size, dtype=np.int32)
        width = 0.24
        colors_0 = [main_color_0] * (bar_vals_0.size - 1) + ["#c0392b"]
        colors_8 = [main_color_8] * (bar_vals_8.size - 1) + ["#e67e22"]

        bars_0 = ax.bar(
            xpos - (width / 2.0), 
            bar_vals_0, 
            width=width, 
            color=colors_0, 
            alpha=0.95, 
            edgecolor="none",
            label="token 0",
        )
        bars_8 = ax.bar(
            xpos + (width / 2.0), 
            bar_vals_8, 
            width=width, 
            color=colors_8, 
            alpha=0.90, 
            edgecolor="none",
            label="token 8",
        )
        ax.axhline(0.0, color="black", linewidth=0.8, zorder=3)
        y_lo = 0.0
        y_hi = float(max(np.max(bar_vals_0), np.max(bar_vals_8)))
        y_span = max(EPS, y_hi - y_lo)
        y_pad = 0.16 * y_span

        ax.set_ylim(0.0, y_hi + y_pad)
        ax.set_xticks(xpos)
        ax.set_xticklabels(rank_lbls, fontsize=8)
        ax.set_ylabel("|Contribution|", fontsize=9)
        if show_legend:
            ax.legend(loc="best", frameon=False, fontsize=8)

        txt_off = max(EPS, 0.02 * y_span)
        for rect, di, vv in zip(bars_0, top_dims_0, bar_vals_0):
            xc = float(rect.get_x() + rect.get_width() / 2.0)
            yc = float(vv + txt_off)
            va = "bottom"
            ax.text(
                xc,
                yc,
                str(int(di)),
                ha="center",
                va=va,
                fontsize=6,
                rotation=90,
                color=main_color_0,
                clip_on=True,
            )
        for rect, di, vv in zip(bars_8, top_dims_8, bar_vals_8):
            xc = float(rect.get_x() + rect.get_width() / 2.0)
            yc = float(vv + txt_off)
            va = "bottom"
            ax.text(
                xc,
                yc,
                str(int(di)),
                ha="center",
                va=va,
                fontsize=6,
                rotation=90,
                color=main_color_8,
                clip_on=True,
            )

    fig_w = 16.0
    fig_h = max(3.8, 2.9 * k)
    fig, axes = plt.subplots(k, 2, figsize=(fig_w, fig_h), sharex=False, squeeze=False)

    for i, (out_dim, top_dim) in enumerate(zip(outlier_dims, ranked_top_dims)):
        ax_l = axes[i, 0]
        bar_vals_l_0, top_dims_l_0, bar_vals_l_8, top_dims_l_8, bar_lbls_l = _top_contrib_payload(out_dim, contrib_top_k)
        _draw_contrib_bar(
            ax_l, 
            bar_vals_l_0, 
            top_dims_l_0,
            bar_vals_l_8, 
            top_dims_l_8,
            bar_lbls_l, 
            "#1f4e79", 
            "#117a65", 
            show_legend=(i==0)
        )
        y_val_0 = float(y0[int(out_dim)])
        y_val_8 = float(y8[int(out_dim)])
        
        ax_l.set_title(
            f"outlier_rank={i + 1} dim={int(out_dim)} down_out_value_0={y_val_0:.6f} down_out_value_8={y_val_8:.6f}",
            fontsize=10,
        )

        ax_r = axes[i, 1]
        bar_vals_r_0, top_dims_r_0, bar_vals_r_8, top_dims_r_8, bar_lbls_r = _top_contrib_payload(top_dim, contrib_top_k)
        _draw_contrib_bar(
            ax_r, 
            bar_vals_r_0, 
            top_dims_r_0,
            bar_vals_r_8, 
            top_dims_r_8,
            bar_lbls_r, 
            "#117a65", 
            "#48c9b0", 
            show_legend=(i==0)
        )
        y_top_val_0 = float(y0[int(top_dim)])
        y_top_val_8 = float(y8[int(top_dim)])
        ax_r.set_title(
            f"top_rank={i + 1} dim={int(top_dim)} down_out_value_0={y_top_val_0:.6f} down_out_value_8={y_top_val_8:.6f}",
            fontsize=10,
        )

    axes[-1, 0].set_xlabel("down_in index (d_ffn)")
    axes[-1, 1].set_xlabel("down_in index (d_ffn)")

    fig.suptitle(title, fontsize=12, y=0.995)
    fig.tight_layout(rect=[0, 0.0, 1, 0.985])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return True


def _plot_down_out_magnitude_alignment(
    acts,
    projs,
    out_dims,
    out_path,
    title,
):
    """1-row grid per output dim: E[||down_in||], cos(E[down_in], W), E[dot(down_in, W)].

    Uses per-sample norm stats for ||down_in|| (mean-of-per-sample).
    Cos sim is computed on mean vector (noted as approximate).
    Dot product mean is exact by linearity.
    Error bars on tok0 where available.
    """
    Z = np.asarray(acts["down_in"], dtype=np.float32)
    Z_sq = np.asarray(acts.get("down_in_sq", Z ** 2), dtype=np.float32)
    Z_norm_mean = np.asarray(acts.get("down_in_norm_mean", None))
    Z_norm_sq = np.asarray(acts.get("down_in_norm_sq", None))
    W = np.asarray(projs["down_proj"], dtype=np.float32)

    T = Z.shape[0]
    n_dims = len(out_dims)
    if n_dims < 1 or T < 2:
        return False

    tok0_color = "#e74c3c"
    other_color = "#888888"

    fig, axes = plt.subplots(n_dims, 3, figsize=(14.0, max(3.5, 3.0 * n_dims)),
                             squeeze=False)

    xpos = np.arange(T, dtype=np.float64)

    def _draw_bar(ax, vals, ylabel, panel_title, stds=None):
        colors = [tok0_color if t == 0 else other_color for t in range(T)]
        alphas_l = [0.95 if t == 0 else max(0.4, 0.8 - 0.05 * t) for t in range(T)]
        for t in range(T):
            yerr = float(stds[t]) if (stds is not None and t == 0) else None
            ax.bar(xpos[t], vals[t], width=0.7, color=colors[t],
                   alpha=alphas_l[t], edgecolor="none",
                   yerr=yerr, capsize=3 if yerr else 0)
        ax.axhline(0.0, color="black", linewidth=0.8, zorder=3)
        hi_vals = vals + stds if stds is not None else vals
        lo_vals = vals - stds if stds is not None else vals
        y_lo = min(0.0, float(np.min(lo_vals)))
        y_hi = float(np.max(hi_vals))
        y_span = max(EPS, y_hi - y_lo)
        ax.set_ylim(y_lo - 0.05 * y_span, y_hi + 0.15 * y_span)
        ax.set_xticks(xpos)
        ax.set_xticklabels([str(t) for t in range(T)], fontsize=8)
        ax.set_xlabel("token idx", fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.set_title(panel_title, fontsize=9)
        ax.grid(True, axis="y", linewidth=0.3, alpha=0.25)

    for di, odim in enumerate(out_dims):
        odim = int(odim)
        w_row = W[odim, :]
        w_norm = float(np.linalg.norm(w_row))

        # Use per-sample norm means if available, else fallback to norm-of-mean
        if Z_norm_mean is not None:
            magnitudes = Z_norm_mean  # (T,) — E[||X||]
            mag_std = np.sqrt(np.maximum(Z_norm_sq - Z_norm_mean ** 2, 0.0))
        else:
            magnitudes = np.array([float(np.linalg.norm(Z[t, :])) for t in range(T)])
            mag_std = None

        # Cos sim on mean vector (approximate, noted in title)
        cosines = np.array([
            float(np.dot(Z[t, :], w_row) / (np.linalg.norm(Z[t, :]) * w_norm + 1e-12))
            for t in range(T)
        ])

        # Dot product (exact by linearity), with std
        dots = np.array([float(np.dot(Z[t, :], w_row)) for t in range(T)])
        w2 = w_row ** 2
        dot_std = np.array([
            float(np.sqrt(np.maximum(np.dot(Z_sq[t, :] - Z[t, :] ** 2, w2), 0.0)))
            for t in range(T)])

        _draw_bar(axes[di, 0], magnitudes, "E[||down_in||]", f"dim {odim}: magnitude", stds=mag_std)
        _draw_bar(axes[di, 1], cosines, "cosine sim", f"dim {odim}: cos(E[down_in], W) (approx)")
        _draw_bar(axes[di, 2], dots, "dot product", f"dim {odim}: down_out[tok,{odim}]", stds=dot_std)

    fig.suptitle(title, fontsize=12, y=0.995)
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.98])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return True


def _plot_down_out_gate_analysis(
    acts,
    projs,
    out_dims,
    out_path,
    title,
    ablated_acts=None,
):
    """Per output dim: ungated vs gated projection onto W[dim,:].

    Left panel: original (causal) attention.
    Right panel: self-attend-only (ablated) attention, if ablated_acts provided;
                 otherwise gating ratio.

    Error bars show std of per-sample dot product (computed from E[X^2] - E[X]^2,
    assuming dim independence for the dot product variance).
    """
    up_out = np.asarray(acts["up_out"], dtype=np.float32)
    down_in = np.asarray(acts["down_in"], dtype=np.float32)
    up_out_sq = np.asarray(acts.get("up_out_sq", up_out ** 2), dtype=np.float32)
    down_in_sq = np.asarray(acts.get("down_in_sq", down_in ** 2), dtype=np.float32)
    W = np.asarray(projs["down_proj"], dtype=np.float32)

    T = up_out.shape[0]
    n_dims = len(out_dims)
    if n_dims < 1 or T < 2:
        return False

    def _compute_dots(uo, di, uo_sq, di_sq, w_row):
        w2 = w_row ** 2
        ungated = np.array([float(np.dot(uo[t, :], w_row)) for t in range(T)])
        gated = np.array([float(np.dot(di[t, :], w_row)) for t in range(T)])
        ungated_std = np.array([
            float(np.sqrt(np.maximum(np.dot(uo_sq[t, :] - uo[t, :] ** 2, w2), 0.0)))
            for t in range(T)])
        gated_std = np.array([
            float(np.sqrt(np.maximum(np.dot(di_sq[t, :] - di[t, :] ** 2, w2), 0.0)))
            for t in range(T)])
        return ungated, gated, ungated_std, gated_std

    has_ablated = ablated_acts is not None
    if has_ablated:
        abl_up = np.asarray(ablated_acts["up_out"], dtype=np.float32)
        abl_di = np.asarray(ablated_acts["down_in"], dtype=np.float32)
        abl_up_sq = np.asarray(ablated_acts.get("up_out_sq", abl_up ** 2), dtype=np.float32)
        abl_di_sq = np.asarray(ablated_acts.get("down_in_sq", abl_di ** 2), dtype=np.float32)

    fig, axes = plt.subplots(n_dims, 2, figsize=(12.0, max(3.5, 3.5 * n_dims)),
                             squeeze=False)

    xpos = np.arange(T, dtype=np.float64)

    for di_idx, odim in enumerate(out_dims):
        odim = int(odim)
        w_row = W[odim, :]

        ungated, gated, ungated_std, gated_std = _compute_dots(
            up_out, down_in, up_out_sq, down_in_sq, w_row)

        def _draw_panel(ax, ung, gat, ung_std, gat_std, panel_title):
            width = 0.35
            ax.bar(xpos - width / 2, ung, width=width, yerr=ung_std,
                   color="#3498db", alpha=0.85, edgecolor="none",
                   capsize=3, label="ungated (up_out · W)")
            ax.bar(xpos + width / 2, gat, width=width, yerr=gat_std,
                   color="#e74c3c", alpha=0.85, edgecolor="none",
                   capsize=3, label="gated (down_in · W)")
            ax.axhline(0.0, color="black", linewidth=0.8, zorder=3)
            all_v = np.concatenate([ung + ung_std, ung - ung_std,
                                    gat + gat_std, gat - gat_std])
            y_lo = min(0.0, float(np.min(all_v)))
            y_hi = float(np.max(all_v))
            y_span = max(EPS, y_hi - y_lo)
            ax.set_ylim(y_lo - 0.05 * y_span, y_hi + 0.15 * y_span)
            ax.set_xticks(xpos)
            ax.set_xticklabels([str(t) for t in range(T)], fontsize=8)
            ax.set_xlabel("token idx", fontsize=8)
            ax.set_ylabel("dot product", fontsize=8)
            ax.set_title(panel_title, fontsize=9)
            ax.legend(fontsize=7, loc="best", frameon=False)
            ax.grid(True, axis="y", linewidth=0.3, alpha=0.25)

        # Panel 1: original (causal) attention
        _draw_panel(axes[di_idx, 0], ungated, gated, ungated_std, gated_std,
                     f"dim {odim}: original (causal) — mean ± std")

        # Panel 2: ablated or ratio fallback
        if has_ablated:
            abl_ungated, abl_gated, abl_ungated_std, abl_gated_std = _compute_dots(
                abl_up, abl_di, abl_up_sq, abl_di_sq, w_row)
            _draw_panel(axes[di_idx, 1], abl_ungated, abl_gated, abl_ungated_std, abl_gated_std,
                         f"dim {odim}: self-attend only — mean ± std")
        else:
            # Fallback: gating ratio
            ratio = gated / (np.abs(ungated) + 1e-12)
            tok0_color = "#e74c3c"
            other_color = "#888888"
            ax2 = axes[di_idx, 1]
            for t in range(T):
                clr = tok0_color if t == 0 else other_color
                alph = 0.95 if t == 0 else max(0.4, 0.8 - 0.05 * t)
                ax2.bar(xpos[t], ratio[t], width=0.7, color=clr,
                        alpha=alph, edgecolor="none")
            ax2.axhline(0.0, color="black", linewidth=0.8, zorder=3)
            y_lo_r = min(0.0, float(np.min(ratio)))
            y_hi_r = float(np.max(ratio))
            y_span_r = max(EPS, y_hi_r - y_lo_r)
            ax2.set_ylim(y_lo_r - 0.05 * y_span_r, y_hi_r + 0.15 * y_span_r)
            ax2.set_xticks(xpos)
            ax2.set_xticklabels([str(t) for t in range(T)], fontsize=8)
            ax2.set_xlabel("token idx", fontsize=8)
            ax2.set_ylabel("ratio", fontsize=8)
            ax2.set_title(f"dim {odim}: gating ratio (gated / |ungated|)", fontsize=9)
            ax2.grid(True, axis="y", linewidth=0.3, alpha=0.25)

    fig.suptitle(title, fontsize=12, y=0.995)
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.98])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return True




def _install_self_attend_only_hooks(model, attn_layer_idxs):
    """Install hooks that force specified attention layers to self-attend only.

    Modifies the attention mask so each token can only attend to itself.
    Returns list of hook handles (caller must remove them).
    """
    handles = []
    for L in attn_layer_idxs:
        attn_mod = model.model.layers[L].self_attn

        def _mask_hook(_mod, args, kwargs):
            # attention_mask may be positional arg[2] or keyword
            args = list(args)
            mask = None
            mask_in_kwargs = "attention_mask" in kwargs
            if len(args) > 2:
                mask = args[2]
            elif mask_in_kwargs:
                mask = kwargs["attention_mask"]

            if mask is not None:
                T_q = mask.shape[-2]
                T_k = mask.shape[-1]
                # Create diagonal-only mask: large negative on off-diagonal
                diag_mask = torch.full(
                    (T_q, T_k), torch.finfo(mask.dtype).min,
                    device=mask.device, dtype=mask.dtype,
                )
                for i in range(min(T_q, T_k)):
                    diag_mask[i, i] = 0.0
                new_mask = diag_mask.unsqueeze(0).unsqueeze(0).expand_as(mask)
                if len(args) > 2:
                    args[2] = new_mask
                else:
                    kwargs["attention_mask"] = new_mask
            return args, kwargs

        h = attn_mod.register_forward_pre_hook(_mask_hook, with_kwargs=True)
        handles.append(h)
    return handles


def _collect_gate_with_ablation(
    model,
    tokenized,
    layer_idx,
    attn_ablate_idxs=None,
    projs=None,
    out_dims=None,
    max_tok=9,
):
    """Collect gate_out, optionally with self-attend-only ablation.

    If attn_ablate_idxs is None or empty, collects under normal causal attention.

    Returns dict with:
      'gate_pos_frac' (T, d_ffn) — per-dim frac(gate>0)
      'n' — sample count
    If projs and out_dims provided, also returns per-sample energy fractions:
      'up_efrac'   — {odim: {k: (T,) array}} mean-of-per-sample up^2 energy frac
      'gate_efrac' — {odim: {k: (T,) array}} mean-of-per-sample SiLU(gate)^2 energy frac
    """
    L = int(layer_idx)
    blk = model.model.layers[L]
    cache = {}

    def _mlp_hook(_mod, inputs, output, _c=cache):
        x = inputs[0]
        with torch.no_grad():
            _c["gate_out"] = _mod.gate_proj(x).detach()
            _c["up_out"] = _mod.up_proj(x).detach()

    h_mlp = blk.mlp.register_forward_hook(_mlp_hook)
    ablate_handles = []
    if attn_ablate_idxs:
        ablate_handles = _install_self_attend_only_hooks(model, attn_ablate_idxs)
    desc = f"Collecting gate (ablated attn {attn_ablate_idxs})" if attn_ablate_idxs else f"Collecting gate (original)"

    gate_pos_acc = None
    n = 0

    # Precompute W_down top-k rankings if needed
    ks = [10, 20, 50, 100, 200, 500]
    w_tops = {}  # odim -> np array of sorted indices
    if projs is not None and out_dims is not None:
        W_down = np.asarray(projs["down_proj"], dtype=np.float32)
        for odim in out_dims:
            w_row = W_down[int(odim), :]
            w_tops[int(odim)] = np.argsort(-np.abs(w_row))

    # Accumulators for per-sample energy fractions (mean and sq for std)
    up_efrac_acc = {}    # {odim: {k: np array (max_tok,)}}
    up_efrac_sq = {}
    gate_efrac_acc = {}
    gate_efrac_sq = {}
    # Per-sample frac(gate>0) variance at W_down top-k
    gate_pos_topk_acc = {}
    gate_pos_topk_sq = {}
    for odim in (out_dims or []):
        odim = int(odim)
        up_efrac_acc[odim] = {k: np.zeros(max_tok) for k in ks}
        up_efrac_sq[odim] = {k: np.zeros(max_tok) for k in ks}
        gate_efrac_acc[odim] = {k: np.zeros(max_tok) for k in ks}
        gate_efrac_sq[odim] = {k: np.zeros(max_tok) for k in ks}
        gate_pos_topk_acc[odim] = {k: np.zeros(max_tok) for k in ks}
        gate_pos_topk_sq[odim] = {k: np.zeros(max_tok) for k in ks}

    def _silu_np(x):
        return x / (1.0 + np.exp(-np.clip(x, -50, 50)))

    try:
        for input_ids, base_pos in tqdm(
            tokenized, desc=desc,
        ):
            cache.clear()
            T = min(max_tok, input_ids.shape[1])
            _ = prefill(model, input_ids[:, :T], base_pos[:, :T])
            if "gate_out" not in cache:
                continue

            go = cache["gate_out"][0, :T, :].float().cpu().numpy()
            uo = cache["up_out"][0, :T, :].float().cpu().numpy()
            pos = (go > 0).astype(np.float32)
            if gate_pos_acc is None:
                gate_pos_acc = np.zeros_like(pos)
            gate_pos_acc += pos

            # Accumulate per-sample energy fractions and gate_pos at top-k
            for odim in (out_dims or []):
                odim = int(odim)
                w_top = w_tops[odim]
                for t in range(T):
                    # up_out energy fraction
                    up_energy = uo[t] ** 2
                    up_total = np.sum(up_energy)
                    if up_total > 1e-20:
                        for k in ks:
                            ef = np.sum(up_energy[w_top[:k]]) / up_total
                            up_efrac_acc[odim][k][t] += ef
                            up_efrac_sq[odim][k][t] += ef ** 2

                    # SiLU(gate) energy fraction
                    sg = _silu_np(go[t])
                    gate_energy = sg ** 2
                    gate_total = np.sum(gate_energy)
                    if gate_total > 1e-20:
                        for k in ks:
                            ef = np.sum(gate_energy[w_top[:k]]) / gate_total
                            gate_efrac_acc[odim][k][t] += ef
                            gate_efrac_sq[odim][k][t] += ef ** 2

                    # frac(gate>0) at top-k
                    pos_t = pos[t]
                    for k in ks:
                        f = float(np.mean(pos_t[w_top[:k]]))
                        gate_pos_topk_acc[odim][k][t] += f
                        gate_pos_topk_sq[odim][k][t] += f ** 2

            n += 1

        if n == 0:
            return None

        result = {"gate_pos_frac": gate_pos_acc / n, "n": n}
        if out_dims is not None:
            def _mean_std(acc, sq, odim_int):
                m = {k: acc[odim_int][k] / n for k in ks}
                s = {k: np.sqrt(np.maximum(sq[odim_int][k] / n - (acc[odim_int][k] / n) ** 2, 0.0)) for k in ks}
                return m, s

            result["up_efrac"] = {}
            result["up_efrac_std"] = {}
            result["gate_efrac"] = {}
            result["gate_efrac_std"] = {}
            result["gate_pos_topk"] = {}
            result["gate_pos_topk_std"] = {}
            for odim in out_dims:
                oi = int(odim)
                result["up_efrac"][oi], result["up_efrac_std"][oi] = _mean_std(up_efrac_acc, up_efrac_sq, oi)
                result["gate_efrac"][oi], result["gate_efrac_std"][oi] = _mean_std(gate_efrac_acc, gate_efrac_sq, oi)
                result["gate_pos_topk"][oi], result["gate_pos_topk_std"][oi] = _mean_std(gate_pos_topk_acc, gate_pos_topk_sq, oi)
            result["ks"] = ks
        return result

    finally:
        h_mlp.remove()
        for h in ablate_handles:
            h.remove()


def _plot_contribution_analysis(
    orig_data,
    ablated_data,
    projs,
    out_dims,
    attn_ablate_idxs,
    out_path,
    title,
    max_tok=9,
):
    """Activation-only energy fractions and frac(gate>0) at W_down top-k.

    Three panels per output dim (all use mean-of-per-sample):
      Left:   up_out energy fraction at W_down top-k dims
      Middle: SiLU(gate) energy fraction at W_down top-k dims
      Right:  frac(gate > 0) at W_down top-k dims
    Baseline: k/d_ffn (left, middle) or 0.5 (right).
    """
    W_down = np.asarray(projs["down_proj"], dtype=np.float32)
    d_model, d_ffn = W_down.shape
    T = orig_data["gate_pos_frac"].shape[0]
    toks = [0, 1, 4, 8]
    toks = [t for t in toks if t < T]
    tok_colors = {0: "#e74c3c", 1: "#666666", 4: "#999999", 8: "#bbbbbb"}

    ks = orig_data.get("ks", [10, 20, 50, 100, 200, 500])

    n_dims = len(out_dims)
    fig, axes = plt.subplots(n_dims, 3, figsize=(21.0, 6.0 * n_dims), squeeze=False)

    for di, odim in enumerate(out_dims):
        odim = int(odim)
        w_row = W_down[odim, :]
        w_top = np.argsort(-np.abs(w_row))

        # Baseline: uniform → k/d_ffn
        baseline = [k / d_ffn for k in ks]

        def _plot_panel(ax, data_key, std_key, panel_title, ylabel, baseline_vals, baseline_label):
            for t in toks:
                for data, ls, suffix in [(orig_data, "-", "original"), (ablated_data, "--", "self-attn")]:
                    vals = [float(data[data_key][odim][k][t]) for k in ks]
                    color = tok_colors.get(t, "#aaaaaa")
                    marker = "o" if ls == "-" else "s"
                    alpha = 0.85 if ls == "-" else 0.6
                    yerr = None
                    capsize = 0
                    if t == 0:
                        yerr = [float(data[std_key][odim][k][t]) for k in ks]
                        capsize = 3
                    ax.errorbar(range(len(ks)), vals, yerr=yerr,
                                marker=marker, markersize=4, linestyle=ls,
                                color=color, alpha=alpha, capsize=capsize,
                                label=f"tok{t} {suffix}")
            if baseline_vals is not None:
                ax.plot(range(len(ks)), baseline_vals, marker="x", markersize=5,
                        linestyle=":", color="#2ecc71", linewidth=2, alpha=0.8,
                        label=baseline_label)
            ax.set_xticks(range(len(ks)))
            ax.set_xticklabels([str(k) for k in ks], fontsize=8, rotation=45)
            ax.set_title(f"dim {odim}: {panel_title}", fontsize=10)
            ax.set_xlabel(f"top-k by |W_down[{odim},d]|")
            ax.set_ylabel(ylabel, fontsize=8)
            ax.grid(True, linewidth=0.3, alpha=0.3)
            ax.legend(fontsize=6, ncol=2, loc="best", frameon=False)

        _plot_panel(axes[di, 0], "up_efrac", "up_efrac_std",
                    "up_out energy frac at W_down top-k", "energy fraction",
                    baseline, "uniform (k/d_ffn)")
        _plot_panel(axes[di, 1], "gate_efrac", "gate_efrac_std",
                    "SiLU(gate) energy frac at W_down top-k", "energy fraction",
                    baseline, "uniform (k/d_ffn)")
        _plot_panel(axes[di, 2], "gate_pos_topk", "gate_pos_topk_std",
                    "frac(gate > 0) at W_down top-k", "frac(gate > 0)",
                    None, None)
        axes[di, 2].axhline(0.5, color="#2ecc71", linestyle=":", linewidth=2,
                             alpha=0.8, label="chance (0.5)")
        axes[di, 2].legend(fontsize=6, ncol=2, loc="best", frameon=False)

    ablate_str = ",".join(str(i) for i in attn_ablate_idxs)
    fig.suptitle(f"{title}\n(ablate attn [{ablate_str}])",
                 fontsize=12, y=0.995)
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.97])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return True


def _plot_weight_distribution(
    projs,
    out_dims,
    out_path,
    title,
    gamma=None,
):
    """Plot W_down row distribution for each output dim.

    Layout: one row per output dim, single panel:
      sorted |W_down[odim, :]| with cumulative energy overlay
    """
    W_down = np.asarray(projs["down_proj"], dtype=np.float32)
    d_model, d_ffn = W_down.shape[0], W_down.shape[1]

    n_dims = len(out_dims)
    fig, axes = plt.subplots(n_dims, 1, figsize=(8.0, 5.0 * n_dims), squeeze=False)

    for di, odim in enumerate(out_dims):
        odim = int(odim)
        w_row = W_down[odim, :]

        ax = axes[di, 0]
        sorted_abs = np.sort(np.abs(w_row))[::-1]
        ax.plot(sorted_abs, color="#e74c3c", linewidth=1.0)
        ax.set_xlabel("rank")
        ax.set_ylabel(f"|W_down[{odim}, d]|")
        ax.set_title(f"dim {odim}: sorted |W_down| (d_ffn={d_ffn})", fontsize=10)
        ax.grid(True, alpha=0.2)

        cum_energy = np.cumsum(sorted_abs ** 2) / np.sum(w_row ** 2)
        ax2 = ax.twinx()
        ax2.plot(cum_energy, color="gray", alpha=0.5, linestyle="--")
        ax2.set_ylabel("cumulative energy", color="gray", fontsize=8)

        # Annotate energy milestones
        max_abs = np.max(np.abs(w_row))
        mean_abs = np.mean(np.abs(w_row))
        for frac in [0.5, 0.9]:
            n_d = int(np.searchsorted(cum_energy, frac)) + 1
            ax.axvline(n_d, color="gray", alpha=0.3, linestyle=":")
            ax.text(n_d + 50, sorted_abs[0] * 0.9,
                    f"{frac*100:.0f}%@{n_d}", fontsize=7, color="gray")

        ax.text(0.98, 0.55,
                f"max/mean={max_abs/mean_abs:.1f}x",
                transform=ax.transAxes, fontsize=8, va="top", ha="right",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    fig.suptitle(title, fontsize=12, y=0.995)
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.97])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return True




def _plot_attn_cos(pack, out_path, title):
    """Plot cosine similarity of each component vs tok0, per token.

    One panel per component (excluding 'sum'). Shows cos(comp[tok0], comp[tok_i]).
    """
    comp_names = pack["component_names"]
    # Exclude 'sum' — we want individual components
    plot_names = [n for n in comp_names if n != "sum"]
    n_panels = len(plot_names)
    if n_panels < 1:
        return False

    T = int(pack[plot_names[0]].shape[0])
    if T < 2:
        return False

    tok0_color = "#e74c3c"
    other_color = "#888888"
    xpos = np.arange(T, dtype=np.float64)

    fig, axes = plt.subplots(1, n_panels, figsize=(4.5 * n_panels, 4.0), squeeze=False)

    for ci, name in enumerate(plot_names):
        arr = np.asarray(pack[name], dtype=np.float32)  # (T, D)
        ref = arr[0, :]
        ref_norm = float(np.linalg.norm(ref))

        cos_vals = np.array([
            float(np.dot(ref, arr[t, :]) / (ref_norm * np.linalg.norm(arr[t, :]) + 1e-12))
            for t in range(T)
        ])

        ax = axes[0, ci]
        colors = [tok0_color if t == 0 else other_color for t in range(T)]
        alphas = [0.95 if t == 0 else max(0.4, 0.8 - 0.05 * t) for t in range(T)]
        for t in range(T):
            ax.bar(xpos[t], cos_vals[t], width=0.7, color=colors[t],
                   alpha=alphas[t], edgecolor="none")

        ax.axhline(0.0, color="black", linewidth=0.8, zorder=3)
        y_lo = min(0.0, float(np.min(cos_vals)))
        y_hi = max(1.0, float(np.max(cos_vals)))
        ax.set_ylim(y_lo - 0.05, y_hi + 0.05)
        ax.set_xticks(xpos)
        ax.set_xticklabels([str(t) for t in range(T)], fontsize=8)
        ax.set_xlabel("token idx", fontsize=8)
        ax.set_ylabel("cosine sim vs tok0", fontsize=8)
        ax.set_title(f"cos({name}[tok0], {name}[tok_i])", fontsize=9)
        ax.grid(True, axis="y", linewidth=0.3, alpha=0.25)

    fig.suptitle(title, fontsize=12, y=0.995)
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.98])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return True


def _plot_mlp_down_in_decomposition(
    acts,
    out_path,
    title,
):
    """Bar plot showing how down_in outlier dims are created from gate_out * act_out * up_out.

    For each down_in outlier dim, shows 4 grouped bars per token:
    gate_out, act_out, up_out, down_in (= act_out * up_out).
    """
    for k in ("gate_out", "act_out", "up_out", "down_in"):
        if k not in acts:
            return False

    gate = np.asarray(acts["gate_out"], dtype=np.float32)
    act = np.asarray(acts["act_out"], dtype=np.float32)
    up = np.asarray(acts["up_out"], dtype=np.float32)
    down_in = np.asarray(acts["down_in"], dtype=np.float32)
    # Per-dim E[X²] for std computation
    sq = {}
    for k in ("gate_out", "act_out", "up_out", "down_in"):
        sq[k] = np.asarray(acts.get(k + "_sq", acts[k] ** 2), dtype=np.float32)

    if gate.ndim != 2 or gate.shape[0] < 2:
        return False

    T, D = int(down_in.shape[0]), int(down_in.shape[1])

    outlier_dims = _filter_ranked_act_outliers_by_top1(
        down_in,
        _rank_act_outlier_dims(down_in, mult_global=50.0, mult_dim=5.0),
        0.10,
    )
    outlier_dims = [int(d) for d in outlier_dims]
    if not outlier_dims:
        return False

    max_panels = 4
    outlier_dims = outlier_dims[:max_panels]
    n_panels = len(outlier_dims)

    fig, axes = plt.subplots(1, n_panels, figsize=(5.0 * n_panels, 4.5), squeeze=False)

    labels = ["gate_out", "act_out", "up_out", "down_in"]
    colors = ["#9b59b6", "#e74c3c", "#3498db", "#2c3e50"]
    n_bars = len(labels)
    width = 0.18

    for pi, dim_idx in enumerate(outlier_dims):
        ax = axes[0, pi]
        dim_idx = int(dim_idx)

        vals = {
            "gate_out": gate[:, dim_idx],
            "act_out": act[:, dim_idx],
            "up_out": up[:, dim_idx],
            "down_in": down_in[:, dim_idx],
        }
        stds = {}
        for k in labels:
            arr_mean = acts[k]
            arr_sq_v = sq[k]
            stds[k] = np.sqrt(np.maximum(arr_sq_v[:, dim_idx] - arr_mean[:, dim_idx] ** 2, 0.0))

        xpos = np.arange(T, dtype=np.float64)
        for bi, label in enumerate(labels):
            offset = (bi - (n_bars - 1) / 2.0) * width
            bar_vals = vals[label]
            # Error bars only for tok0
            yerr = np.array([float(stds[label][t]) if t == 0 else 0.0 for t in range(T)])
            ax.bar(
                xpos + offset,
                bar_vals,
                width=width,
                yerr=yerr,
                capsize=2,
                color=colors[bi],
                alpha=0.90,
                edgecolor="none",
                label=label if pi == 0 else None,
            )

        ax.axhline(0.0, color="black", linewidth=0.6, zorder=3)
        ax.set_xticks(xpos)
        ax.set_xticklabels([str(int(t)) for t in range(T)], fontsize=8)
        ax.set_xlabel("token idx", fontsize=9)
        ax.set_ylabel("activation value", fontsize=9)
        ax.set_title(f"dim {dim_idx}", fontsize=10)
        ax.grid(True, axis="y", linewidth=0.3, alpha=0.25)

    if n_panels > 0:
        axes[0, 0].legend(loc="best", frameon=False, fontsize=8)

    fig.suptitle(title, fontsize=12, y=0.995)
    fig.tight_layout(rect=[0, 0.0, 1, 0.975])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return True


def _plot_mlp_rms_dim_across_tokens(
    acts,
    dims,
    out_path,
    title,
):
    """Bar plot: rms_in and rms_out values at specific dims across all tokens.
    Multiple dims are arranged vertically (one row per dim)."""
    if "rms_in" not in acts or "rms_out" not in acts:
        return False

    rms_in = np.asarray(acts["rms_in"], dtype=np.float32)
    rms_out = np.asarray(acts["rms_out"], dtype=np.float32)

    if rms_in.ndim != 2 or rms_out.ndim != 2:
        return False

    T = int(rms_in.shape[0])
    n_dims = len(dims)
    if n_dims < 1:
        return False

    fig, axes = plt.subplots(n_dims, 1, figsize=(7.0, max(4.0, 3.5 * n_dims)), squeeze=False)

    xpos = np.arange(T, dtype=np.float64)
    width = 0.35

    for pi, dim_idx in enumerate(dims):
        dim_idx = int(dim_idx)
        ax = axes[pi, 0]

        vals_in = rms_in[:, dim_idx]
        vals_out = rms_out[:, dim_idx]

        ax.bar(xpos - width / 2, vals_in, width=width, color="#3498db",
               alpha=0.90, edgecolor="none", label="rms_in" if pi == 0 else None)
        ax.bar(xpos + width / 2, vals_out, width=width, color="#e74c3c",
               alpha=0.90, edgecolor="none", label="rms_out" if pi == 0 else None)
        ax.axhline(0.0, color="black", linewidth=0.8, zorder=3)

        all_vals = np.concatenate([vals_in, vals_out])
        y_lo = float(np.min(all_vals))
        y_hi = float(np.max(all_vals))
        y_span = max(EPS, y_hi - y_lo)
        y_pad = 0.20 * y_span
        ax.set_ylim(y_lo - y_pad, y_hi + y_pad)
        ax.set_xticks(xpos)
        ax.set_xticklabels([str(int(t)) for t in range(T)], fontsize=8)
        ax.set_xlabel("token idx", fontsize=9)
        ax.set_ylabel("value", fontsize=9)
        ax.set_title(f"dim {dim_idx}", fontsize=10)
        ax.grid(True, axis="y", linewidth=0.3, alpha=0.25)

    axes[0, 0].legend(loc="best", frameon=False, fontsize=8)

    fig.suptitle(title, fontsize=12, y=0.995)
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.975])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return True


def _plot_mlp_rms_in_l2_norm(
    acts,
    out_path,
    title,
):
    """Bar plot: per-token E[||rms_in||] with std error bars on tok0.

    Uses per-sample norm stats (mean-of-per-sample norms).
    """
    if "rms_in" not in acts:
        return False

    rms_in = np.asarray(acts["rms_in"], dtype=np.float32)
    if rms_in.ndim != 2:
        return False

    T = int(rms_in.shape[0])
    xpos = np.arange(T, dtype=np.float64)

    # Use per-sample norm means if available
    norm_mean = acts.get("rms_in_norm_mean")
    norm_sq = acts.get("rms_in_norm_sq")
    if norm_mean is not None:
        l2_norms = np.asarray(norm_mean, dtype=np.float32)
        norm_std = np.sqrt(np.maximum(np.asarray(norm_sq, dtype=np.float32) - l2_norms ** 2, 0.0))
    else:
        l2_norms = np.linalg.norm(rms_in, axis=1)
        norm_std = None

    fig, ax = plt.subplots(1, 1, figsize=(7.0, 4.0))
    bar_colors = ["#e74c3c"] + ["#888888"] * (T - 1)
    for t in range(T):
        yerr = float(norm_std[t]) if (norm_std is not None and t == 0) else None
        ax.bar(xpos[t], l2_norms[t], width=0.6, color=bar_colors[t],
               alpha=0.90, edgecolor="none",
               yerr=yerr, capsize=3 if yerr else 0)

    hi_vals = l2_norms + norm_std if norm_std is not None else l2_norms
    y_hi = float(np.max(hi_vals))
    y_pad = 0.15 * max(EPS, y_hi)
    ax.set_ylim(0.0, y_hi + y_pad)
    ax.set_xticks(xpos)
    ax.set_xticklabels([str(int(t)) for t in range(T)], fontsize=8)
    ax.set_xlabel("token idx", fontsize=9)
    ax.set_ylabel("E[||rms_in||]", fontsize=9)
    ax.grid(True, axis="y", linewidth=0.3, alpha=0.25)

    fig.suptitle(title, fontsize=12, y=0.995)
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.975])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return True


def _collect_residual_stream_components(model, tokenized, target, max_tok=9):
    """Collect mean of each residual-stream component up to a target point.

    target: str like "mlp.1" or "attn.2".
      "mlp.L"  -> components are embed, attn0, mlp0, ..., attnL, sum  (sum = rms_in of mlp.L)
      "attn.L" -> components are embed, attn0, mlp0, ..., mlp{L-1}, sum  (sum = input to attn.L's layernorm)

    Returns dict with "component_names" (ordered list), each name -> (T, D) array, and "n".
    """
    kind, L = target.split(".")
    L = int(L)
    cache = {}
    handles = []

    if kind == "mlp":
        # Need attn0..attnL and mlp0..mlp{L-1}
        max_attn = L
        max_mlp = L - 1
    elif kind == "attn":
        # Need attn0..attn{L-1} and mlp0..mlp{L-1}
        max_attn = L - 1
        max_mlp = L - 1
    else:
        raise ValueError(f"target must be 'mlp.L' or 'attn.L', got {target!r}")

    for li in range(max(max_attn, max_mlp) + 1):
        blk = model.model.layers[li]

        if li <= max_attn:
            def _attn_hook(_module, inputs, output, _li=li, _cache=cache):
                _cache[f"attn{_li}_out"] = output[0].detach()
            h_a = blk.self_attn.register_forward_hook(_attn_hook)
            handles.append(h_a)

        if li <= max_mlp:
            def _mlp_hook(_module, inputs, output, _li=li, _cache=cache):
                _cache[f"mlp{_li}_out"] = output.detach()
            h_m = blk.mlp.register_forward_hook(_mlp_hook)
            handles.append(h_m)

    # Build ordered component names
    comp_names = ["embed"]
    for li in range(max(max_attn, max_mlp) + 1):
        if li <= max_attn:
            comp_names.append(f"attn{li}_out")
        if li <= max_mlp:
            comp_names.append(f"mlp{li}_out")
    comp_names.append("sum")

    accs = {name: None for name in comp_names}
    n = 0

    try:
        for input_ids, base_pos in tqdm(
            tokenized, desc=f"Collecting residual stream components up to {target}",
        ):
            cache.clear()
            T = min(max_tok, input_ids.shape[1])
            input_ids_t = input_ids[:, :T]
            base_pos_t = base_pos[:, :T]

            with torch.no_grad():
                emb = model.model.embed_tokens(input_ids_t)
                emb = emb[0, :, :].to(dtype=torch.float32)

            _ = prefill(model, input_ids_t, base_pos_t)

            # Check all expected keys present
            expected_keys = [k for k in comp_names if k not in ("embed", "sum")]
            if not all(k in cache for k in expected_keys):
                continue

            vals = {"embed": emb.cpu()}
            residual = emb.cpu().clone()
            for k in expected_keys:
                v = cache[k][0, :, :].to(dtype=torch.float32).cpu()
                vals[k] = v
                residual = residual + v
            vals["sum"] = residual

            for name in comp_names:
                v = vals[name]
                if accs[name] is None:
                    accs[name] = torch.zeros_like(v)
                accs[name] += v
            n += 1

        if n == 0:
            return None

        result = {"n": n, "component_names": comp_names}
        for name in comp_names:
            result[name] = (accs[name] / float(n)).detach().cpu().numpy().astype(np.float32)
        return result
    finally:
        for h in handles:
            h.remove()


def _collect_embed_and_post_attn(model, tokenized, layer_idx, max_tok=9):
    """Collect mean embedding and post-attention residual (embed + attn_out) per token."""
    L = int(layer_idx)
    blk = model.model.layers[L]

    cache = {}
    handles = []

    def _attn_hook(_module, inputs, output, _cache=cache):
        # input to the attention block's layernorm is the residual
        attn_out = output[0].detach()  # attention output (before residual add)
        _cache["attn_out"] = attn_out

    def _ln_prehook(_module, args, _cache=cache):
        # pre-hook on post_attention_layernorm sees residual + attn_out
        _cache["post_attn_residual"] = args[0].detach()

    h1 = blk.self_attn.register_forward_hook(_attn_hook)
    h2 = blk.post_attention_layernorm.register_forward_pre_hook(_ln_prehook)
    handles.extend([h1, h2])

    embed_acc = None
    attn_out_acc = None
    post_attn_acc = None
    n = 0

    try:
        for input_ids, base_pos in tqdm(
            tokenized, desc=f"Collecting embed+post_attn at L={L}",
        ):
            cache.clear()
            T = min(max_tok, input_ids.shape[1])
            input_ids_t = input_ids[:, :T]
            base_pos_t = base_pos[:, :T]

            with torch.no_grad():
                emb = model.model.embed_tokens(input_ids_t)  # (1, T, D)
                emb = emb[0, :, :].to(dtype=torch.float32)  # (T, D)

            _ = prefill(model, input_ids_t, base_pos_t)

            if "post_attn_residual" not in cache or "attn_out" not in cache:
                continue

            attn_out = cache["attn_out"][0, :, :].to(dtype=torch.float32)  # (T, D)
            post_attn = cache["post_attn_residual"][0, :, :].to(dtype=torch.float32)  # (T, D)

            if embed_acc is None:
                embed_acc = torch.zeros_like(emb)
                attn_out_acc = torch.zeros_like(attn_out)
                post_attn_acc = torch.zeros_like(post_attn)
            embed_acc += emb
            attn_out_acc += attn_out
            post_attn_acc += post_attn
            n += 1

        if n == 0:
            return None

        return {
            "embed": (embed_acc / float(n)).detach().cpu().numpy().astype(np.float32),
            "attn_out": (attn_out_acc / float(n)).detach().cpu().numpy().astype(np.float32),
            "post_attn": (post_attn_acc / float(n)).detach().cpu().numpy().astype(np.float32),
            "n": n,
        }
    finally:
        for h in handles:
            h.remove()


def _find_tok0_small_dims(post_attn, ratio=0.25):
    """Find dims where |tok0| < ratio * mean(|tok1..T|)."""
    pa = np.asarray(post_attn, dtype=np.float32)
    T = int(pa.shape[0])
    if T < 2:
        return []
    abs_tok0 = np.abs(pa[0, :])
    abs_others_mean = np.mean(np.abs(pa[1:, :]), axis=0)
    mask = abs_tok0 < ratio * abs_others_mean
    # rank by how large the others are (most interesting first)
    candidates = np.where(mask)[0].tolist()
    candidates.sort(key=lambda d: -float(abs_others_mean[d]))
    return candidates


def _plot_dim_after_attn(pack, dims, out_path, title):
    """Bar plot: each residual stream component at given dims, stacked vertically.

    pack: dict from _collect_residual_stream_components.
    """
    comp_names = pack["component_names"]
    n_comps = len(comp_names)
    n_dims = len(dims)
    if n_dims < 1:
        return False

    T = int(pack["embed"].shape[0])

    # Color palette
    base_colors = [
        "#3498db",  # blue - embed
        "#2ecc71",  # green - attn
        "#e67e22",  # orange - mlp
        "#9b59b6",  # purple - attn
        "#1abc9c",  # teal - mlp
        "#e74c3c",  # red - attn
        "#f39c12",  # yellow - mlp
        "#34495e",  # dark gray - attn
        "#d35400",  # dark orange - mlp
        "#8e44ad",  # dark purple - attn
        "#16a085",  # dark teal - mlp
    ]
    colors = []
    ci = 0
    for name in comp_names:
        if name == "sum":
            colors.append("#2c3e50")
        else:
            colors.append(base_colors[ci % len(base_colors)])
            ci += 1

    fig, axes = plt.subplots(n_dims, 1,
                             figsize=(max(8.0, 1.2 * T), max(4.0, 3.5 * n_dims)),
                             squeeze=False)

    xpos = np.arange(T, dtype=np.float64)
    width = 0.8 / n_comps

    for pi, dim_idx in enumerate(dims):
        dim_idx = int(dim_idx)
        ax = axes[pi, 0]

        all_vals = []
        for bi, name in enumerate(comp_names):
            vals = np.asarray(pack[name][:, dim_idx], dtype=np.float32)
            all_vals.append(vals)
            offset = (bi - (n_comps - 1) / 2.0) * width
            ax.bar(xpos + offset, vals, width=width, color=colors[bi],
                   alpha=0.90, edgecolor="none",
                   label=name if pi == 0 else None)

        ax.axhline(0.0, color="black", linewidth=0.8, zorder=3)

        concat = np.concatenate(all_vals)
        y_lo = float(np.min(concat))
        y_hi = float(np.max(concat))
        y_span = max(EPS, y_hi - y_lo)
        y_pad = 0.20 * y_span
        ax.set_ylim(y_lo - y_pad, y_hi + y_pad)
        ax.set_xticks(xpos)
        ax.set_xticklabels([str(int(t)) for t in range(T)], fontsize=8)
        ax.set_xlabel("token idx", fontsize=9)
        ax.set_ylabel("value", fontsize=9)
        ax.set_title(f"dim {dim_idx}", fontsize=10)
        ax.grid(True, axis="y", linewidth=0.3, alpha=0.25)

    axes[0, 0].legend(loc="best", frameon=False, fontsize=7, ncol=min(n_comps, 4))

    fig.suptitle(title, fontsize=12, y=0.995)
    fig.tight_layout(rect=[0.01, 0.02, 0.99, 0.975])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return True



def _plot_projection_histogram_before_after_stacked(
    p_before_list,
    p_after_list,
    labels,
    out_path,
    title,
    bins=60,
):
    assert len(p_before_list) == len(p_after_list) == len(labels)
    k = int(len(labels))

    fig, axes = plt.subplots(k, 1, figsize=(9.5, max(3.2, 2.6 * k)), sharex=False)
    if k == 1:
        axes = [axes]

    for i, (pbef, paft, lab) in enumerate(zip(p_before_list, p_after_list, labels)):
        ax = axes[i]
        pbef = np.asarray(pbef, dtype=np.float32)
        paft = np.asarray(paft, dtype=np.float32)

        lo = float(min(pbef.min(), paft.min()))
        hi = float(max(pbef.max(), paft.max()))
        edges = np.linspace(lo, hi, int(bins))

        ax.hist(pbef, bins=edges, density=True, alpha=0.55, label="before")
        ax.hist(paft, bins=edges, density=True, alpha=0.55, label="after")
        ax.axvline(0.0, color="black", linewidth=0.8)

        ax.set_ylabel("density")
        ax.set_title(str(lab), loc="left", fontsize=10)
        ax.grid(True, which="major", axis="both", linewidth=0.4, alpha=0.25)
        if i == 0:
            ax.legend(loc="best", frameon=False, fontsize=9)

    axes[-1].set_xlabel("projection value at coordinate")
    fig.suptitle(title, fontsize=12, y=0.995)
    fig.tight_layout(rect=[0, 0.0, 1, 0.985])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

def _plot_activations_3d(
    mean_act,
    out_path,
    title,
    max_dims=4096,
):
    A = np.asarray(mean_act, dtype=np.float32)
    S, D = int(A.shape[0]), int(A.shape[1])
    norms = np.linalg.norm(A, axis=1)
    t_star = int(np.argmax(norms))

    step = max(1, int(math.ceil(D / float(max_dims))))
    y_idx = np.arange(0, D, step, dtype=np.int32)
    spike_mult = 50.0
    spike_dims = []

    fig = plt.figure(figsize=(12.5, 4.6))
    ax = fig.add_subplot(111, projection="3d")
    for t in range(S):
        xs = np.full_like(y_idx, t, dtype=np.int32)
        ys = y_idx
        zs = A[t, y_idx]

        color = "magenta" if t == t_star else "royalblue"
        lw = 2.0 if t == t_star else 0.9
        ax.plot(xs, ys, zs, color=color, linewidth=lw, alpha=0.95)

        if t == t_star:
            mu = float(np.mean(np.abs(A[t, :])))
            thr = spike_mult * max(1e-12, mu)
            sp = np.where(np.abs(A[t, :]) >= thr)[0]
            if sp.size:
                sp = sp[(sp % step) == 0]
                spike_dims.extend(sp.tolist())

    ax.set_xlabel("token index")
    ax.set_ylabel("hidden dim")
    ax.set_zlabel("activation value")
    ax.set_title(title)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=22, azim=-60)

    if spike_dims:
        spike_dims = sorted(set(spike_dims))
        spike_dims = [d for i, d in enumerate(spike_dims) if i == 0 or (d - spike_dims[i-1]) >= 256]
        print(f"[plot_activations] Spike dims: {spike_dims}")
        ax.set_yticks(spike_dims)
        ax.set_yticklabels([str(d) for d in spike_dims], fontsize=9)
        ax.yaxis.set_tick_params(pad=-5)
    else:
        ax.set_yticks([])
        ax.yaxis.set_major_locator(ticker.NullLocator())
    
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

def _plot_projection_histogram_stacked(
    p0_list, 
    pb_list,
    labels, 
    out_path, 
    title, 
    bins=60
):
    assert len(p0_list) == len(pb_list) == len(labels)
    k = int(len(labels))

    fig, axes = plt.subplots(k, 1, figsize=(9.5, max(3.2, 2.6 * k)), sharex=False)
    if k == 1:
        axes = [axes]

    for i, (p0, pb, lab) in enumerate(zip(p0_list, pb_list, labels)):
        ax = axes[i]
        p0 = np.asarray(p0, dtype=np.float32)
        pb = np.asarray(pb, dtype=np.float32)

        lo = float(min(p0.min(), pb.min()))
        hi = float(max(p0.max(), pb.max()))
        edges = np.linspace(lo, hi, int(bins))

        ax.hist(p0, bins=edges, density=True, alpha=0.55, label="tok0")
        ax.hist(pb, bins=edges, density=True, alpha=0.55, label="not-tok0")
        ax.axvline(0.0, color="black", linewidth=0.8)

        ax.set_ylabel("density")
        ax.set_title(str(lab), loc="left", fontsize=10)
        ax.grid(True, which="major", axis="both", linewidth=0.4, alpha=0.25)
        if i == 0:
            ax.legend(loc="best", frameon=False, fontsize=9)

    axes[-1].set_xlabel(r"$v_1^\top(x-\mu_b)$")
    
    fig.suptitle(title, fontsize=12, y=0.995)
    fig.tight_layout(rect=[0, 0.0, 1, 0.985])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

def _plot_grad_second_moment_spectrum_stacked(
    lambdas_list, 
    labels,
    out_path, 
    title, 
    max_k=256
):
    assert len(lambdas_list) == len(labels)
    k = int(len(labels))

    fig, axes = plt.subplots(k, 1, figsize=(10.5, max(4.0, 2.8 * k)), sharex=False)
    if k == 1:
        axes = [axes]

    for i, (lam, lab) in enumerate(zip(lambdas_list, labels)):
        ax = axes[i]
        lam = np.asarray(lam, dtype=np.float64)
        lam = lam[np.isfinite(lam)]
        lam = lam[lam > 0]

        K = int(min(int(max_k), int(lam.size)))
        xs = np.arange(1, K+1, dtype=np.int32)
        y = lam[:K]
        cdf = np.cumsum(y) / max(1e-12, float(np.sum(lam)))

        ax.plot(xs, y, marker="o", linewidth=1.0, markersize=3)
        ax.set_yscale("log")
        ax.set_ylabel(r"$\lambda_i$  (log)")
        ax.grid(True, which="both", linewidth=0.4, alpha=0.35)

        axr = ax.twinx()
        axr.plot(xs, cdf, marker="o", linewidth=1.0, markersize=3)
        axr.set_ylim(0.0, 1.02)
        axr.set_ylabel(r"CDF")
        axr.grid(False)

        ax.set_title(str(lab), loc="left", fontsize=10)

        ax.set_xlabel("eigen index (k)")
        ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True, nbins=10))

    fig.suptitle(title, fontsize=12, y=0.995)
    fig.tight_layout(rect=[0, 0.0, 1, 0.985])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

def _plot_residual_dim_heatmaps(dim_list, comp_names, tok0_mat, diff_mat, out_path, title):
    assert len(dim_list) == tok0_mat.shape[0] == diff_mat.shape[0]
    C = int(len(comp_names))
    R = int(len(dim_list))

    fig, axes = plt.subplots(R, 1, figsize=(max(10, 0.55 * C), 1.6 * R), sharex=True)
    if R == 1:
        axes = [axes]

    def _row_norm(v):
        v = v.astype(np.float32)
        vmax = float(np.max(v))
        vmin = float(np.min(v))
        return vmin, vmax

    for di, d in enumerate(dim_list):
        ax = axes[di]

        row_tok0 = tok0_mat[di:di+1, :]

        vmin1, vmax1 = _row_norm(row_tok0)
        _ = ax.imshow(
            row_tok0,
            aspect="auto",
            interpolation="nearest",
            vmin=vmin1,
            vmax=vmax1,
            extent=(-0.5, C - 0.5, -0.5, 0.5),
        )

        diff_vec = diff_mat[di, :].astype(np.float32)
        max_abs = float(np.max(np.abs(diff_vec)))
        if max_abs < EPS:
            max_abs = 1e-6

        y_base = 0.70
        y_span = 0.45
        xs = np.arange(C, dtype=np.float32)
        heights = (diff_vec / max_abs) * y_span
        
        ax.bar(
            xs,
            heights,
            width=0.35,
            bottom=y_base,
            alpha=0.9,
            edgecolor="none",
            clip_on=False,
        )

        ax.set_yticks([0])
        ax.set_yticklabels(["tok0"], fontsize=9)

        ax.set_title(
            f"dim={int(d)} | heat=tok0 mean | bars=(tok0-tok8) mean",
            fontsize=10,
            loc="left",
        )
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(left=False)

        ax.set_xlim(-0.5, C - 0.5)
        ax.set_ylim(-0.5, 1.05)

    axes[-1].set_xticks(list(range(C)))
    axes[-1].set_xticklabels(comp_names, rotation=65, ha="right", fontsize=8)

    fig.suptitle(title, fontsize=12, y=0.995)
    fig.tight_layout(rect=[0, 0.0, 1, 0.985])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

def _plot_per_gate_mean_contrib(Srms, gamma_base, gamma_alt, Wg, out_path, title):
    Srms = Srms.to(dtype=torch.float32)
    gb = gamma_base.to(dtype=torch.float32).view(1, -1)
    ga = gamma_alt.to(dtype=torch.float32).view(1, -1)

    Xb = Srms * gb
    Xa = Srms * ga

    Gb = Xb @ Wg.t()
    Ga = Xa @ Wg.t()

    mu_b = Gb.mean(dim=0).detach().cpu().numpy() # [D]
    sd_b = Gb.std(dim=0, unbiased=False).detach().cpu().numpy()
    mu_a = Ga.mean(dim=0).detach().cpu().numpy()
    sd_a = Ga.std(dim=0, unbiased=False).detach().cpu().numpy()

    idx = np.arange(mu_b.shape[0])
    # idx = np.argsort(mu_b)

    x = np.arange(len(idx))
    plt.figure(figsize=(12, 3.8))
    plt.errorbar(
        x, mu_b[idx], yerr=sd_b[idx],
        fmt=".", elinewidth=0.5, capsize=1, label="baseline (gamma)"
    )
    plt.errorbar(
        x, mu_a[idx], yerr=sd_a[idx],
        fmt=".", elinewidth=0.5, capsize=1, label="no_gamma_top1+2"
    )
    plt.axhline(0.0, color="black", linewidth=0.8)
    plt.xlabel("gate neurons")
    plt.ylabel("mean contribution ± std")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

def _plot_z_topk_energy_stacks(
    Z_list,
    tok_labels,
    topk,
    out_path,
    title,
):
    norms_mu = []
    parts = []
    parts_idx = []

    for Z in Z_list:
        Z = Z.to(dtype=torch.float32)
        nm = float(Z.norm(dim=1).mean().item())
        norms_mu.append(nm)

        e = (Z.pow(2))
        frac = e / e.sum(dim=1, keepdim=True).clamp_min(EPS)
        mass = frac.mean(dim=0).detach().cpu().numpy().astype(np.float32)

        order = np.argsort(-mass)
        k_eff = int(min(topk, order.shape[0]))
        idx = [int(i) for i in order[:k_eff].tolist()]
        top_mass = [float(mass[i]) for i in idx]
        rest = float(max(0.0, 1.0 - sum(top_mass)))

        parts_idx.append(idx)
        parts.append(top_mass + [rest])

    y = np.arange(len(tok_labels), dtype=np.int32)

    fig, axes = plt.subplots(
        2, 1, figsize=(13.0, 6.4), sharey=True,
        gridspec_kw={"height_ratios": [2.0, 1.6]}
    )
    ax_full, ax_zoom = axes

    cmap = plt.get_cmap("viridis")
    top_colors = [cmap(t) for t in np.linspace(0.15, 0.85, topk)]
    rest_face = (0.92, 0.92, 0.92, 1.0)
    rest_edge = (0.45, 0.45, 0.45, 1.0)

    def _draw(ax, xlim=None, show_labels=True):
        for i, (nm, fracs, idxs) in enumerate(zip(norms_mu, parts, parts_idx)):
            left = 0.0

            for j, f in enumerate(fracs[:-1]):
                w = float(nm) * float(f)
                ax.barh(i, w, left=left, height=0.62, color=top_colors[j], alpha=0.92, edgecolor="white", linewidth=0.6)

                if show_labels and (j < 6) and (w > 0.06 * max(1.0, nm)):
                    ax.text(left + 0.5 * w, i, str(int(idxs[j])), ha="center", va="center", fontsize=8, color="black")

                left += w
        
            w_rest = float(nm) * float(fracs[-1])
            ax.barh(i, w_rest, left=left, height=0.62, color=rest_face, alpha=1.0, edgecolor=rest_edge, linewidth=0.9, hatch="///")
            left += w_rest

            ax.text(left + 0.01 * max(1.0, left), i, f"||Z||≈{nm:.1f}", va="center", ha="left", fontsize=9, color="black")

        ax.set_yticks(y)
        ax.set_yticklabels(tok_labels, fontsize=10)
        ax.set_ylabel("token", fontsize=10)
        ax.grid(True, axis="x", linewidth=0.4, alpha=0.18)
        ax.grid(False, axis="y")
        ax.tick_params(axis="y", pad=6)

        if xlim is not None:
            ax.set_xlim(0.0, float(xlim))

    ax_full.set_title(title, fontsize=11, loc="center", pad=10)
    ax_full.set_xlabel("mean ||Z|| (stacked by top-k energy dims + rest)", labelpad=10)
    _draw(ax_full, xlim=None, show_labels=True)

    zoom_ref = max(norms_mu[1:])
    ax_zoom.set_xlabel("mean ||Z|| (zoom to tok1/tok8 scale)", labelpad=10)
    _draw(ax_zoom, xlim=zoom_ref * 1.15, show_labels=True)

    fig.subplots_adjust(left=0.12, right=0.98, top=0.90, bottom=0.10, hspace=0.30)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

def _plot_wg_row_energy_stack(X, Wg, row_idxs, out_path, title, squash_boundary=16, topk=3):
    fig, axes = plt.subplots(len(row_idxs), 1, figsize=(12, 7.5), sharex=False, squeeze=False)
    axes = axes[:, 0]

    for ax, ridx in zip(axes, row_idxs):
        w = Wg[int(ridx), :].to(dtype=torch.float32)
        energy, what = _dot_contrib_energy_per_dim(X, w, eps=EPS)

        order = np.argsort(-energy)
        e_sorted = energy[order]
        what_sorted = what[order]

        D = int(e_sorted.shape[0])
        ranks = np.arange(D)

        denom = float(np.sum(e_sorted))
        mass = (e_sorted / denom).astype(np.float32)

        k25 = _k_at_cdf_threshold(mass, 0.25)
        k50 = _k_at_cdf_threshold(mass, 0.50)
        k75 = _k_at_cdf_threshold(mass, 0.75)
        
        thr = int(max(1, min(int(squash_boundary), D-1)))
        x = _squash_rank_axis(ranks, D=D, thr=thr, tail_frac=0.10)

        b25 = int(min(max(0, k25), D-1))
        b50 = int(min(max(0, k50), D-1))
        b75 = int(min(max(0, k75), D-1))

        cur = 0
        if b25 > 0:
            ax.axvspan(x[0], x[b25], alpha=0.10, color="tab:green", label="top .25 mass")
            cur = b25

        if b50 > 0:
            if b50 == cur and cur > 0:
                ax.axvspan(x[0], x[cur], alpha=0.10, color="tab:orange", label="top .50 mass")
            elif b50 > cur:
                ax.axvspan(x[cur], x[b50], alpha=0.10, color="tab:orange", label="top .50 mass")
                cur = b50

        if b75 > 0:
            if b75 == cur and cur > 0:
                ax.axvspan(x[0], x[cur], alpha=0.10, color="tab:red", label="top .75 mass")
            elif b75 > cur:
                ax.axvspan(x[cur], x[b75], alpha=0.10, color="tab:red", label="top .75 mass")
                cur = b75

        kk = int(min(int(topk), int(e_sorted.shape[0])))
        top_idx = order[:kk]

        parts = []
        for i in top_idx.tolist():
            wsgn = "+" if what[i] >= 0 else "-"
            xsgn = _majority_sign_over_threshold(X, int(i), thr=0.75)
            parts.append(f"{int(i)}({wsgn}/{xsgn})")

        top_str = " | top{} idx: {}".format(
            kk,
            " > ".join(parts)
        )

        ax.plot(x, e_sorted, linewidth=1.0, label=f"row={int(ridx)}{top_str}")

        ax.set_ylabel("E[c^2]")
        # ax.set_yscale("log")
        top_energy = float(e_sorted[0])
        ax.set_yscale("symlog", linthresh=top_energy * 1e-2, linscale=1.0)
        ax.set_xlim(0.0, float(D))

        tick_ranks = [0, 1, 2, 4, 8, thr, b25, b50, b75, D-1]
        tick_ranks = sorted(set(int(r) for r in tick_ranks if 0 <= int(r) < D))
        tick_pos = _squash_rank_axis(np.array(tick_ranks), D=D, thr=thr, tail_frac=0.10)
        ax.set_xticks(tick_pos.tolist())
        ax.set_xticklabels([str(int(r)) for r in tick_ranks], fontsize=9)

        handles, labels = ax.get_legend_handles_labels()
        seen = set()
        h2, l2 = [], []
        for h, l in zip(handles, labels):
            if l in seen:
                continue
            seen.add(l)
            h2.append(h)
            l2.append(l)
        ax.legend(h2, l2, loc="upper right", fontsize=8, frameon=False)
        ax.grid(True, linewidth=0.3, alpha=0.4)

    axes[-1].set_xlabel(f"dim rank by contrib energy (desc)")

    fig.suptitle(title, fontsize=12, y=0.995)
    fig.tight_layout(rect=[0,0.0,1,0.985])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

def _plot_ablation_delta_bars(
    comp_names,
    deltas_mu_sd,
    out_path,
    title,
    out_log_norm_ref=None,
    norm_stack=None,
    stack_idx=None,
):
    metrics = [
        # ("wg_dot", "Δz cos(X_postLN, Wg_rows)"),
        ("wu_dot", "Δz cos(X_postLN, Wu_rows)"),
        ("g_stack", "||G|| with energy split (3 dims + Rest)"),
        ("u_stack", "||U|| with energy split (3 dims + Rest)"),
        # ("z_frac", "Relative Δ (Z frac @ top3)"),
        ("z_stack", "||Z|| with energy split (3 dims + Rest)"),
        ("out_log_norm", "×  (baseline=1)")
    ]
    K = len(comp_names)

    fig, axes = plt.subplots(
        len(metrics),
        1,
        figsize=(13.5, max(12, 1.30 * K)),
        sharey=True,
    )
    if len(metrics) == 1:
        axes = [axes]

    y = np.arange(K, dtype=np.int32)

    def _draw_stack(ax, stack_key, xlabel):
        assert norm_stack is not None and stack_idx is not None
        idx3 = [int(i) for i in stack_idx]
        parts = np.asarray(norm_stack[stack_key], dtype=np.float32)
        left = np.zeros((K,), dtype=np.float32)

        cmap = plt.get_cmap("viridis")
        cols = [cmap(t) for t in np.linspace(0.20, 0.80, 3)]
        rest_face = (0.92, 0.92, 0.92, 1.0)
        rest_edge = (0.45, 0.45, 0.45, 1.0)

        for j in range(3):
            w = parts[:, j]
            ax.barh(y, w, left=left, height=0.68, alpha=0.92, edgecolor="white", linewidth=0.6, color=cols[j])
            for i in range(K):
                if w[i] > 0.10 * max(1e-6, float(parts[i].sum())):
                    ax.text(left[i] + 0.5 * w[i], y[i], str(idx3[j]), ha="center", va="center", fontsize=8, color="black")
            left += w

        w = parts[:, 3]
        ax.barh(y, w, left=left, height=0.68, alpha=1.0, edgecolor=rest_edge, linewidth=0.9, color=rest_face, hatch="//")

        ax.set_xlabel(xlabel)
        ax.grid(True, axis="x", linewidth=0.4, alpha=0.35)
        ax.grid(False, axis="y")
        ax.set_yticks(y)
        ax.set_yticklabels(comp_names, fontsize=8)
        ax.set_ylabel("Residual term", fontsize=9)

    for i, (mkey, ylab) in enumerate(metrics):
        ax = axes[i]

        if mkey in ("g_stack", "u_stack", "z_stack"):
            if mkey == "g_stack":
                _draw_stack(ax, "g", ylab)
            elif mkey == "u_stack":
                _draw_stack(ax, "u", ylab)
            elif mkey == "z_stack":
                _draw_stack(ax, "z", ylab)
            continue

        mu, sd = deltas_mu_sd[mkey]
        mu = np.asarray(mu, dtype=np.float32)
        sd = np.asarray(sd, dtype=np.float32)

        ax.barh(y, mu, height=0.68, alpha=0.90, edgecolor="none")

        ax.errorbar(
            mu,
            y,
            xerr=sd,
            fmt="none",
            ecolor="black",
            elinewidth=0.8,
            capsize=2,
            alpha=0.55,
        )

        if mkey == "out_log_norm":
            ax.axvline(1.0, color="black", linewidth=0.9, linestyle="--")
            if out_log_norm_ref is not None:
                ref = float(out_log_norm_ref)
                ax.axvline(ref, color=(0.35, 0.35, 0.35), linewidth=1.2, linestyle=":")
                xmax = float(np.nanmax(mu + sd))
                if ref < 0.05 * max(1e-6, xmax):
                    ax.text(0.01 * max(1.0, xmax), y[-1] + 0.2, f"attn_ref={ref:.3g}",
                            fontsize=8, ha="left", va="bottom", color=(0.25, 0.25, 0.25))
                else:
                    ax.text(ref, y[-1] + 0.2, f"attn_ref={ref:.3g}", fontsize=8, ha="center",
                            va="bottom", color=(0.25, 0.25, 0.25))
        else:
            ax.axvline(0.0, color="black", linewidth=0.8)

        if mkey in ("wg_dot", "wu_dot"):
            pre_key = mkey + "_pre"
            if pre_key in deltas_mu_sd:
                mu_pre, _ = deltas_mu_sd[pre_key]
                mu_pre = np.asarray(mu_pre, dtype=np.float32)
                ax.barh(y, mu_pre, height=0.34, alpha=0.85, edgecolor="none", color="orange")

            ax.xaxis.set_major_locator(ticker.MultipleLocator(1.0))
            ax.xaxis.set_minor_locator(ticker.MultipleLocator(0.5))

        ax.set_xlabel(ylab)
        ax.grid(True, axis="x", linewidth=0.4, alpha=0.35)
        ax.grid(False, axis="y")

        ax.set_yticks(y)
        ax.set_yticklabels(comp_names, fontsize=8)
        ax.set_ylabel("Residual term", fontsize=9)

    fig.suptitle(title, fontsize=12, y=0.995)
    fig.subplots_adjust(left=0.38, hspace=0.28)
    fig.tight_layout(rect=[0, 0.0, 1, 0.985])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

def _plot_wg_col_distrib(Wg, top_idx, out_path, title, highlight_rows=None):
    col = Wg[:, int(top_idx)].to(dtype=torch.float32).detach().cpu().numpy()
    plt.figure(figsize=(7, 3.5))
    counts, bins, _ = plt.hist(col, bins=200, alpha=0.6, label="all rows")
    plt.axvline(0.0, color="black", linewidth=0.8)

    if highlight_rows:
        ymax = float(np.max(counts))
        for r in highlight_rows:
            r = int(r)
            if 0 <= r < col.shape[0]:
                x = float(col[r])
                plt.axvline(x, linestyle="--", linewidth=1.0)
                plt.text(x, 0.95 * ymax, f"j={r}", rotation=90, va="top", ha="right", fontsize=8)

    plt.xlabel(f"Wg[:, {int(top_idx)}] value")
    plt.ylabel("count")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

def _plot_progression_multi(series, outdir, key, ylabel, title, fname, mode=None):
    if not series:
        return

    layers_all = sorted({s["layer"] for _lbl, stats in series for s in stats})
    if not layers_all:
        return

    plt.figure(figsize=(12, 6))
    ax = plt.gca()

    for lbl, stats in series:
        if not stats:
            continue
        
        by = {s["layer"]: s for s in stats}
        y = [by[L][key] for L in layers_all if L in by]
        x = [L for L in layers_all if L in by]

        yerr = None
        if len(stats) > 0 and (key + "_var") in stats[0]:
            yerr = [math.sqrt(max(0.0, float(by[L].get(key + "_var", 0.0)))) for L in x]

        if yerr is not None:
            ax.errorbar(x, y, yerr=yerr, marker="o", linewidth=1.0, elinewidth=0.8, capsize=2, label=lbl)
        else:
            ax.plot(x, y, marker="o", label=lbl)

    ax.set_xlabel("Layer")
    ax.set_ylabel(ylabel)

    if mode == "cos": 
        ax.set_ylim(-1, 1)
    elif mode == "prob":
        ax.set_ylim(0, 1)
    elif mode == "res":
        ax.set_ylim(0, 10)
    elif mode == "spread":
        vals = []
        for _lbl, _stats in series:
            for s in _stats:
                v = s[key]
                vals.append(float(v))
        vmax = max(vals)
        ax.set_ylim(0.0, vmax * 1.15)
    else:
        pass # autoscale

    ax.set_title(title)
    ax.legend(loc="best", frameon=False, fontsize=8)

    ax.grid(True, which="major", axis="both", linewidth=0.5, alpha=0.35)
    ax.grid(True, which="minor", axis="both", linewidth=0.3, alpha=0.10)

    if mode == "cos":
        ax.yaxis.set_major_locator(ticker.MultipleLocator(0.2))
        ax.yaxis.set_minor_locator(ticker.MultipleLocator(0.1))
    elif mode == "prob":
        ax.yaxis.set_major_locator(ticker.MultipleLocator(0.1))
        ax.yaxis.set_minor_locator(ticker.MultipleLocator(0.05))

    if len(layers_all) > 0:
        ax.set_xlim(min(layers_all), max(layers_all))
        ax.set_xticks(layers_all)
        ax.set_xticklabels([str(L) for L in layers_all], rotation=0)

    plt.tight_layout()
    plt.savefig(os.path.join(outdir, fname), dpi=300)
    plt.close()

def _plot_progression_multi_interleaved_block_norms(
    series,
    outdir,
    title,
    fname,
    key_attn="attn_out_norm",
    key_mlp="out_norm",
    key_hidden="hid_out_norm",
):
    if not series:
        return

    layers_all = sorted({s["layer"] for _lbl, stats in series for s in (stats or [])})
    if not layers_all:
        return

    fig, (ax_a, ax_m) = plt.subplots(
        2, 1,
        figsize=(12, 7.6),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.15]}
    )

    all_y = []

    def _yerr_from_var(stats_by_layer, L, key):
        v = stats_by_layer[L].get(key + "_var", None)
        if v is None:
            return None

        vv = float(v)
        if vv < 0 or not math.isfinite(vv):
            return None
        return math.sqrt(vv)

    for lbl, stats in series:
        if not stats:
            continue

        by = {s["layer"]: s for s in stats}
        x, ya, ym = [], [], []
        ya_err, ym_err = [], []

        for L in layers_all:
            if L not in by:
                continue
            x.append(int(L))
            ya.append(float(by[L][key_attn]))
            ym.append(float(by[L][key_mlp]))

            e_a = _yerr_from_var(by, L, key_attn)
            e_m = _yerr_from_var(by, L, key_mlp)
            ya_err.append(e_a)
            ym_err.append(e_m)

        assert len(ya_err) > 0 and all(e is not None for e in ya_err)
        assert len(ym_err) > 0 and all(e is not None for e in ym_err)

        for v in ya + ym:
            if math.isfinite(float(v)):
                all_y.append(float(v))

        ya_e = [0.0 if e is None else float(e) for e in ya_err]
        l = ax_a.errorbar(
            x, ya, yerr=ya_e,
            marker="o",
            linewidth=1.2, 
            markersize=4,
            elinewidth=0.8,
            capsize=2,
            label=str(lbl),
        )
        color = l.lines[0].get_color()

        ym_e = [0.0 if e is None else float(e) for e in ym_err]
        ax_m.errorbar(
            x, ym, yerr=ym_e,
            marker="o",
            linewidth=1.2,
            markersize=4,
            elinewidth=0.8,
            capsize=2,
            color=color,
            label=str(lbl),
        )

    for _i, (_lbl, stats) in enumerate(series):
        if not stats:
            continue
        by = {s["layer"]: s for s in stats}
        xh, yh, yh_err = [], [], []

        for L in layers_all:
            if L not in by:
                continue
            v = by[L].get(key_hidden, float("nan"))
            if math.isnan(float(v)):
                continue
            xh.append(int(L))
            yh.append(v)
            e_h = _yerr_from_var(by, L, key_hidden)
            yh_err.append(e_h)

        if xh:
            assert len(yh_err) > 0 and all(e is not None for e in yh_err)

        for v in yh:
            if math.isfinite(float(v)):
                all_y.append(float(v))

        if xh:
            style = dict(color="black", linestyle="--", linewidth=2.0, marker="s", markersize=4, alpha=0.95)
            yh_e = [0.0 if e is None else float(e) for e in yh_err]
            ax_m.errorbar(
                xh,
                yh,
                yerr=yh_e,
                elinewidth=0.9,
                capsize=2,
                label="hidden",
                **style,
            )
        break

    ax_a.set_ylabel("Log ||attn_out||")
    ax_m.set_ylabel("Log ||mlp_out|| / hidden")
    ax_a.set_title(title)
    ax_m.set_xlabel("Layer")

    for ax in (ax_a, ax_m):
        ax.grid(True, which="major", axis="both", linewidth=0.5, alpha=0.35)
        ax.set_xticks(layers_all)
        ax.set_xlim(min(layers_all), max(layers_all))

    if all_y:
        y_max = float(np.max(np.asarray(all_y, dtype=np.float32)))
        ax_a.set_ylim(0.0, y_max + 1.0)
        ax_m.set_ylim(0.0, y_max + 1.0)

    ax_a.legend(loc="best", frameon=False, fontsize=8)
    ax_m.legend(loc="best", frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(outdir, fname), dpi=300)
    plt.close(fig)

def _plot_bias_energy_3d(bias_sets, out_path, x_label):
    Ys = [Y for (Y, _t) in bias_sets if Y is not None]
    if not Ys:
        return
    max_fb = max(float(Y[:, 0].max()) for Y in Ys)
    R_bias = max_fb * 1.05
    
    fig = plt.figure(figsize=(12, 3.5))
    for idx, (Y, title) in enumerate(bias_sets):
        if Y is None:
            continue
        ax = fig.add_subplot(1, 3, idx + 1, projection="3d")
        frac_bias = Y[:, 0]
        ax.scatter(Y[:, 0], Y[:, 1], Y[:, 2], s=8)

        local_bias_mean = float(frac_bias.mean())
        yy, zz = np.meshgrid(
            np.linspace(0.0, 1.0, 2),
            np.linspace(0.0, 1.0, 2),
        )
        xx = np.full_like(yy, local_bias_mean)
        ax.plot_surface(xx, yy, zz, alpha=0.12, color="green")
        ax.set_title(title)

        ax.set_xlim(0.0, R_bias)
        ax.set_ylim(0.0, 1.0)
        ax.set_zlim(0.0, 1.0)
        ax.set_xlabel(x_label)
        ax.set_ylabel("residual PC1")
        ax.set_zlabel("residual PC2")

    fig.subplots_adjust(wspace=0.35, right=0.97, left=0.10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

def _plot_pullback_contrib_two_panel(
    comp_names,
    share_tok0_mu,
    share_tok0_sd,
    delta_mu,
    delta_sd,
    out_path,
    title
):
    K = int(len(comp_names))
    x = np.arange(K, dtype=np.int32)

    share_tok0_mu = np.asarray(share_tok0_mu, dtype=np.float32)
    share_tok0_sd = np.asarray(share_tok0_sd, dtype=np.float32)

    delta_mu = np.asarray(delta_mu, dtype=np.float32)
    delta_sd = np.asarray(delta_sd, dtype=np.float32)

    fig, axes = plt.subplots(2, 1, figsize=(max(12.0, 0.55 * K), 6.8), sharex=True)
    ax1, ax2 = axes

    ax1.bar(x, share_tok0_mu, alpha=0.90, edgecolor="none")
    ax1.errorbar(x, share_tok0_mu, yerr=share_tok0_sd, fmt="none", ecolor="black", elinewidth=0.8, capsize=2, alpha=0.55)
    ax1.axhline(0.0, color="black", linewidth=0.8)
    ax1.set_ylabel("share @ tok0")
    ax1.set_title("Signed additive share onto sink subspace in residual space (tok0)", fontsize=11)
    ax1.grid(True, axis="y", linewidth=0.35, alpha=0.25)

    ax2.bar(x, delta_mu, alpha=0.90, edgecolor="none")
    ax2.errorbar(x, delta_mu, yerr=delta_sd, fmt="none", ecolor="black", elinewidth=0.8, capsize=2, alpha=0.55)
    ax2.axhline(0.0, color="black", linewidth=0.8)
    ax2.set_ylabel("Δ share (tok0 - tok8)")
    ax2.set_title("Projection share delta (tok0 - tok8)", fontsize=11)
    ax2.grid(True, axis="y", linewidth=0.35, alpha=0.25)

    ax2.set_xticks(x.tolist())
    ax2.set_xticklabels(comp_names, rotation=65, ha="right", fontsize=8)

    fig.suptitle(title, fontsize=12, y=0.995)
    fig.tight_layout(rect=[0, 0.02, 1, 0.98])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

def _plot_heatmap_grid(attn_maps, titles, out_path, rows=4, suffix="", suptitle="Attention heatmaps"):
    n = len(attn_maps)
    if n == 0:
        return
    cols = math.ceil(n / rows)
    fig, axes = plt.subplots(rows, cols, figsize=(3.0*cols, 2.6*rows), squeeze=False)

    vmin = min(float(np.min(m)) for m in attn_maps)
    vmax = max(float(np.max(m)) for m in attn_maps)
    for i in range(rows*cols):
        r, c = divmod(i, cols)
        ax = axes[r][c]
        if i < n:
            im = ax.imshow(
                attn_maps[i], aspect="auto", origin="lower", interpolation="nearest",
                vmin=vmin, vmax=vmax
            )
            ax.set_title(titles[i], fontsize=9)
            ax.set_xlabel("K")
            ax.set_ylabel("Q")
            ax.invert_yaxis()

            ax.xaxis.set_major_locator(ticker.MultipleLocator(5))
            ax.yaxis.set_major_locator(ticker.MultipleLocator(5))
        else:
            ax.axis("off")
    
    fig.tight_layout(rect=[0, 0.01, 0.88, 0.95])
    cbar_ax = fig.add_axes([0.90, 0.10, 0.02, 0.80])
    fig.colorbar(im, cax=cbar_ax, label="Attention prob")
    fig.suptitle(suptitle, fontsize=12, y=0.985)
    fig.savefig(_append_suffix(out_path, suffix), bbox_inches="tight", dpi=300)
    plt.close(fig)

def _print_list(lst):
    return "[" + ", ".join(lst) + "]"

def _pad_list(xs, k):
    xs = list(xs)
    return xs + [""] * (k - len(xs))

def _print_metrics_table(metrics, col_names, title=None, col_w=20):
    if title:
        print(title)
    if not metrics:
        print("[metrics] (empty)")
        return
    assert all(len(vals) == len(col_names) for _rn, vals, _k in metrics), \
        "Each metrics row must have the same number of values as col_names"
    
    row_name_w = max(len(r[0]) for r in metrics)
    print(" " * (row_name_w + 2) + "".join(name.rjust(col_w) for name in col_names))
    for row_name, vals, kind in metrics:
        print(row_name.ljust(row_name_w) + "  " + "".join(_fmt(v, kind).rjust(col_w) for v in vals))

def _fmt(v, kind):
    if v is None:
        return "N/A"
    if isinstance(v, str):
        return v
    if kind == "sci":
        return f"{float(v):.4e}"
    return f"{float(v):.4f}"

def _get(key, comp):
    return [float(s[key]) for s in comp]

@torch.no_grad()
def _forward_basic(model, input_ids, position_ids):
    device = next(model.parameters()).device
    return model(
        input_ids=input_ids.to(device),
        position_ids=position_ids.to(device),
        use_cache=False,
        output_attentions=False,
        output_hidden_states=False,
    )


def _repeat_heads_to_num_heads(X, num_heads):
    if X is None:
        return None
    if int(X.size(1)) == int(num_heads):
        return X
    num_src = int(X.size(1))
    groups = max(1, int(num_heads) // max(1, num_src))
    return X.repeat_interleave(groups, dim=1)


def _to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if torch.is_tensor(obj):
        return obj.detach().cpu().tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def _write_json(path, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(payload), f, indent=2, ensure_ascii=True)


def _safe_mean(xs):
    if not xs:
        return 0.0
    return float(np.mean(np.asarray(xs, dtype=np.float32)))


def _plot_res_attn_topdim_scores(score_items, out_path, title, topk=12):
    items = list(score_items[:int(max(1, topk))])
    if not items:
        return False

    dims = [str(int(d)) for d, _s in items]
    vals = [float(s) for _d, s in items]

    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    xpos = np.arange(len(items), dtype=np.float32)
    ax.bar(xpos, vals, color="#8e44ad", alpha=0.90, edgecolor="none")
    ax.set_xticks(xpos)
    ax.set_xticklabels(dims, rotation=45, ha="right")
    ax.set_xlabel("d_model dim")
    ax.set_ylabel("aggregate score")
    ax.set_title(title)
    ax.grid(True, axis="y", linewidth=0.3, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return True


def _plot_res_attn_focus_traces(pre_means, attn_means, focus_dims, out_path, title):
    layers = sorted(set(pre_means.keys()) & set(attn_means.keys()))
    if not layers or not focus_dims:
        return False

    probe_toks = [0, 1, 8]
    tok_colors = {0: "#e74c3c", 1: "#7f8c8d", 8: "#2980b9"}
    n_rows = len(focus_dims)
    fig, axes = plt.subplots(
        n_rows, 2,
        figsize=(13.5, max(3.8, 3.2 * n_rows)),
        squeeze=False,
        sharex=True,
    )

    for ridx, dim_idx in enumerate(focus_dims):
        dim_idx = int(dim_idx)
        for cidx, (panel_key, panel_lbl, means_map) in enumerate([
            ("pre", "pre-attn residual", pre_means),
            ("attn", "attn input (after input RMSNorm)", attn_means),
        ]):
            ax = axes[ridx, cidx]
            vals_all = []
            for tok_idx in probe_toks:
                ys = []
                for L in layers:
                    A = np.asarray(means_map[L], dtype=np.float32)
                    if tok_idx >= int(A.shape[0]) or dim_idx >= int(A.shape[1]):
                        ys.append(np.nan)
                    else:
                        ys.append(float(A[tok_idx, dim_idx]))
                vals_all.extend([y for y in ys if math.isfinite(y)])
                ax.plot(
                    layers,
                    ys,
                    marker="o",
                    linewidth=1.2,
                    color=tok_colors[int(tok_idx)],
                    label=f"tok{tok_idx}" if ridx == 0 and cidx == 0 else None,
                )
            if vals_all:
                y_lo = float(min(vals_all))
                y_hi = float(max(vals_all))
                y_span = max(EPS, y_hi - y_lo)
                ax.set_ylim(y_lo - 0.12 * y_span, y_hi + 0.16 * y_span)
            ax.axhline(0.0, color="black", linewidth=0.6, zorder=3)
            ax.set_title(f"dim {dim_idx} | {panel_lbl}", fontsize=10)
            ax.set_ylabel("mean activation value")
            ax.grid(True, axis="y", linewidth=0.3, alpha=0.25)

    for ax in axes[-1]:
        ax.set_xlabel("layer")
        ax.set_xticks(layers)
    axes[0, 0].legend(loc="best", frameon=False, fontsize=8)
    fig.suptitle(title, fontsize=12, y=0.995)
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.97])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return True


def _plot_res_attn_layer_head_heatmap(metric_by_layer, out_path, title, cbar_label, vmin=None, vmax=None):
    if not metric_by_layer:
        return False
    layers = sorted(metric_by_layer.keys())
    if not layers:
        return False
    H = len(metric_by_layer[layers[0]])
    M = np.zeros((len(layers), H), dtype=np.float32)
    for ridx, L in enumerate(layers):
        row = np.asarray(metric_by_layer[L], dtype=np.float32).reshape(-1)
        if row.size != H:
            return False
        M[ridx, :] = row

    fig, ax = plt.subplots(figsize=(max(8.0, 0.28 * H), max(4.8, 0.24 * len(layers))))
    im = ax.imshow(M, aspect="auto", interpolation="nearest", origin="lower", vmin=vmin, vmax=vmax)
    ax.set_xlabel("head")
    ax.set_ylabel("layer")
    ax.set_title(title)
    ax.set_xticks(list(range(H)))
    ax.set_yticks(list(range(len(layers))))
    ax.set_yticklabels([str(int(L)) for L in layers])
    fig.colorbar(im, ax=ax, label=cbar_label)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return True


def _plot_res_attn_qk_alignment(summary, out_path, title):
    layers = sorted(summary["qk_focus_cos"].keys())
    if not layers:
        return False
    y = [_safe_mean(summary["qk_focus_cos"][L]) for L in layers]
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    ax.plot(layers, y, marker="o", color="#8e44ad", linewidth=1.5)
    ax.axhline(0.0, color="black", linewidth=0.6, zorder=3)
    ax.set_xlabel("layer")
    ax.set_ylabel("mean head cosine")
    ax.set_ylim(-1.0, 1.0)
    ax.set_xticks(layers)
    ax.grid(True, axis="both", linewidth=0.3, alpha=0.25)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return True


def _plot_res_attn_qkv_ratios(summary, out_path, title):
    layers = sorted(summary["q_focus_ratio"].keys())
    if not layers:
        return False
    qy = [_safe_mean(summary["q_focus_ratio"][L]) for L in layers]
    ky = [_safe_mean(summary["k_focus_ratio"][L]) for L in layers]
    vy = [_safe_mean(summary["v_focus_ratio"][L]) for L in layers]

    fig, ax = plt.subplots(figsize=(10.8, 4.8))
    ax.plot(layers, qy, marker="o", color="#8e44ad", linewidth=1.4, label="Q focus / full")
    ax.plot(layers, ky, marker="o", color="#2e86de", linewidth=1.4, label="K focus / full")
    ax.plot(layers, vy, marker="o", color="#16a085", linewidth=1.4, label="V focus / full")
    ax.set_xlabel("layer")
    ax.set_ylabel("mean head norm ratio")
    ax.set_xticks(layers)
    ax.grid(True, axis="both", linewidth=0.3, alpha=0.25)
    ax.set_title(title)
    ax.legend(loc="best", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return True


def _plot_res_attn_rope(summary, out_path, title):
    layers = sorted(summary["q_rot_cos"].keys())
    if not layers:
        return False
    q_rot = [_safe_mean(summary["q_rot_cos"][L]) for L in layers]
    k_rot = [_safe_mean(summary["k_rot_cos"][L]) for L in layers]
    pre_align = [_safe_mean(summary["pre_align"][L]) for L in layers]
    post_align = [_safe_mean(summary["post_align"][L]) for L in layers]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), squeeze=False)
    ax0, ax1 = axes[0, 0], axes[0, 1]

    ax0.plot(layers, q_rot, marker="o", color="#8e44ad", linewidth=1.4, label="Q pre/post RoPE cosine")
    ax0.plot(layers, k_rot, marker="o", color="#2e86de", linewidth=1.4, label="K pre/post RoPE cosine")
    ax0.set_ylim(-1.0, 1.0)
    ax0.set_xticks(layers)
    ax0.set_xlabel("layer")
    ax0.set_ylabel("mean head cosine")
    ax0.set_title("rotation size")
    ax0.grid(True, axis="both", linewidth=0.3, alpha=0.25)
    ax0.legend(loc="best", frameon=False, fontsize=8)

    ax1.plot(layers, pre_align, marker="o", color="#7f8c8d", linewidth=1.4, label="pre-RoPE Q/K alignment")
    ax1.plot(layers, post_align, marker="o", color="#e67e22", linewidth=1.4, label="post-RoPE Q/K alignment")
    ax1.set_ylim(-1.0, 1.0)
    ax1.set_xticks(layers)
    ax1.set_xlabel("layer")
    ax1.set_ylabel("mean head cosine")
    ax1.set_title("sink alignment preservation")
    ax1.grid(True, axis="both", linewidth=0.3, alpha=0.25)
    ax1.legend(loc="best", frameon=False, fontsize=8)

    fig.suptitle(title, fontsize=12, y=0.995)
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.97])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return True


def _collect_res_attn_input_means(model, tokenized, layer_idxs, max_tok=9):
    cache = {}
    handles = []
    acc_pre = {int(L): None for L in layer_idxs}
    acc_attn = {int(L): None for L in layer_idxs}
    n = 0

    for L in layer_idxs:
        blk = model.model.layers[L]
        attn = blk.self_attn

        def _mk_blk_prehook(L_):
            def _hook(_module, args, kwargs, _cache=cache):
                entry = _cache.setdefault(int(L_), {})
                entry["pre_attn"] = _get_hidden_from_hook_args(args, kwargs).detach().float().cpu()
            return _hook

        def _mk_attn_prehook(L_):
            def _hook(_module, args, kwargs, _cache=cache):
                entry = _cache.setdefault(int(L_), {})
                entry["attn_in"] = kwargs["hidden_states"].detach().float().cpu()
            return _hook

        handles.append(blk.register_forward_pre_hook(_mk_blk_prehook(L), with_kwargs=True))
        handles.append(attn.register_forward_pre_hook(_mk_attn_prehook(L), with_kwargs=True))

    try:
        for input_ids, base_pos in tqdm(tokenized, desc="res_attn exp1/2: collect attn inputs"):
            if int(input_ids.shape[1]) < int(max_tok):
                continue
            cache.clear()
            _ = _forward_basic(model, input_ids[:, :max_tok], base_pos[:, :max_tok])
            ok = True
            for L in layer_idxs:
                entry = cache.get(int(L), {})
                if "pre_attn" not in entry or "attn_in" not in entry:
                    ok = False
                    break
            if not ok:
                continue

            for L in layer_idxs:
                pre = cache[int(L)]["pre_attn"][0, :max_tok, :].to(dtype=torch.float32)
                attn_in = cache[int(L)]["attn_in"][0, :max_tok, :].to(dtype=torch.float32)
                if acc_pre[int(L)] is None:
                    acc_pre[int(L)] = torch.zeros_like(pre)
                    acc_attn[int(L)] = torch.zeros_like(attn_in)
                acc_pre[int(L)] += pre
                acc_attn[int(L)] += attn_in
            n += 1
    finally:
        for h in handles:
            try:
                h.remove()
            except Exception:
                pass

    if n == 0:
        return None

    pre_means = {}
    attn_means = {}
    for L in layer_idxs:
        pre_means[int(L)] = (acc_pre[int(L)] / float(n)).detach().cpu().numpy().astype(np.float32)
        attn_means[int(L)] = (acc_attn[int(L)] / float(n)).detach().cpu().numpy().astype(np.float32)
    return {"n": int(n), "pre_means": pre_means, "attn_means": attn_means}


def _auto_select_res_attn_focus_dims(attn_means, topn=2, min_rel_to_top1=0.20):
    score_map = {}
    per_layer_ranked = {}

    layers = sorted(attn_means.keys())
    A_all = []
    for L in layers:
        A = np.asarray(attn_means[L], dtype=np.float32)
        A_all.append(A)
        ranked = _filter_ranked_act_outliers_by_top1(
            A,
            _rank_act_outlier_dims(A, mult_global=50.0, mult_dim=5.0),
            min_rel_to_top1,
        )
        ranked = [int(d) for d in ranked[:8]]
        per_layer_ranked[int(L)] = ranked
        if A.shape[0] < 2:
            continue
        tok0_abs = np.abs(A[0, :])
        other_abs = np.mean(np.abs(A[1:, :]), axis=0) + EPS
        for ridx, d in enumerate(ranked):
            gain = float(tok0_abs[int(d)] / other_abs[int(d)])
            score_map[int(d)] = float(score_map.get(int(d), 0.0) + gain / float(ridx + 1))

    if not score_map and A_all:
        A_avg = np.mean(np.stack(A_all, axis=0), axis=0)
        ranked = _filter_ranked_act_outliers_by_top1(
            A_avg,
            _rank_act_outlier_dims(A_avg, mult_global=50.0, mult_dim=5.0),
            min_rel_to_top1,
        )
        for ridx, d in enumerate(ranked[:8]):
            score_map[int(d)] = 1.0 / float(ridx + 1)

    ranked_items = sorted(score_map.items(), key=lambda kv: -float(kv[1]))
    focus_dims = [int(d) for d, _score in ranked_items[:int(max(1, topn))]]
    return {
        "focus_dims": focus_dims,
        "score_items": ranked_items,
        "per_layer_ranked": per_layer_ranked,
    }


def _collect_res_attn_focus_summary(
    model,
    tokenized,
    layer_idxs,
    focus_dims,
    max_tok=9,
    query_token_min=4,
):
    if not focus_dims:
        return None

    cache = {}
    handles = []
    num_heads = int(model.config.num_attention_heads)
    num_kv = int(model.config.num_key_value_heads)
    head_dim = int(model.config.head_dim)

    def _zeros_input():
        return np.zeros((len(focus_dims), 3), dtype=np.float64)

    input_pre_sum = {int(L): _zeros_input() for L in layer_idxs}
    input_attn_sum = {int(L): _zeros_input() for L in layer_idxs}
    q_focus_ratio_sum = {int(L): np.zeros((num_heads,), dtype=np.float64) for L in layer_idxs}
    k_focus_ratio_sum = {int(L): np.zeros((num_heads,), dtype=np.float64) for L in layer_idxs}
    v_focus_ratio_sum = {int(L): np.zeros((num_heads,), dtype=np.float64) for L in layer_idxs}
    qk_focus_cos_sum = {int(L): np.zeros((num_heads,), dtype=np.float64) for L in layer_idxs}
    q_rot_cos_sum = {int(L): np.zeros((num_heads,), dtype=np.float64) for L in layer_idxs}
    k_rot_cos_sum = {int(L): np.zeros((num_heads,), dtype=np.float64) for L in layer_idxs}
    pre_align_sum = {int(L): np.zeros((num_heads,), dtype=np.float64) for L in layer_idxs}
    post_align_sum = {int(L): np.zeros((num_heads,), dtype=np.float64) for L in layer_idxs}
    n = 0

    for L in layer_idxs:
        blk = model.model.layers[L]
        attn = blk.self_attn

        def _mk_blk_prehook(L_):
            def _hook(_module, args, kwargs, _cache=cache):
                entry = _cache.setdefault(int(L_), {})
                entry["pre_attn"] = _get_hidden_from_hook_args(args, kwargs).detach().float().cpu()
            return _hook

        def _mk_attn_prehook(L_, attn_layer):
            def _hook(_module, args, kwargs, _cache=cache):
                hidden_states = kwargs["hidden_states"]
                cos, sin = kwargs["position_embeddings"]
                B, S, _D = hidden_states.shape
                Wq_focus = attn_layer.q_proj.weight[:, focus_dims].to(device=hidden_states.device, dtype=hidden_states.dtype)
                Wk_focus = attn_layer.k_proj.weight[:, focus_dims].to(device=hidden_states.device, dtype=hidden_states.dtype)
                Wv_focus = attn_layer.v_proj.weight[:, focus_dims].to(device=hidden_states.device, dtype=hidden_states.dtype)
                x_focus = hidden_states[:, :, focus_dims]

                q_raw_full = attn_layer.q_proj(hidden_states).view(B, S, num_heads, head_dim)
                k_raw_full = attn_layer.k_proj(hidden_states).view(B, S, num_kv, head_dim)
                v_raw_full = attn_layer.v_proj(hidden_states).view(B, S, num_kv, head_dim)

                q_raw_focus = torch.einsum("bsm,om->bso", x_focus, Wq_focus).view(B, S, num_heads, head_dim)
                k_raw_focus = torch.einsum("bsm,om->bso", x_focus, Wk_focus).view(B, S, num_kv, head_dim)
                v_raw_focus = torch.einsum("bsm,om->bso", x_focus, Wv_focus).view(B, S, num_kv, head_dim)

                q_pre = attn_layer.q_norm(q_raw_full).transpose(1, 2).contiguous()
                k_pre = attn_layer.k_norm(k_raw_full).transpose(1, 2).contiguous()

                q_post, k_post = None, None
                q_post, k_post = q_pre.clone(), k_pre.clone()
                from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
                q_post, k_post = apply_rotary_pos_emb(q_post, k_post, cos, sin)

                q_raw_full = q_raw_full.transpose(1, 2).contiguous()
                k_raw_full = k_raw_full.transpose(1, 2).contiguous()
                v_raw_full = v_raw_full.transpose(1, 2).contiguous()
                q_raw_focus = q_raw_focus.transpose(1, 2).contiguous()
                k_raw_focus = k_raw_focus.transpose(1, 2).contiguous()
                v_raw_focus = v_raw_focus.transpose(1, 2).contiguous()

                k_raw_full = _repeat_heads_to_num_heads(k_raw_full, num_heads)
                v_raw_full = _repeat_heads_to_num_heads(v_raw_full, num_heads)
                k_raw_focus = _repeat_heads_to_num_heads(k_raw_focus, num_heads)
                v_raw_focus = _repeat_heads_to_num_heads(v_raw_focus, num_heads)
                k_pre = _repeat_heads_to_num_heads(k_pre, num_heads)
                k_post = _repeat_heads_to_num_heads(k_post, num_heads)

                entry = _cache.setdefault(int(L_), {})
                entry["attn_in"] = hidden_states.detach().float().cpu()
                entry["q_raw_full"] = q_raw_full.detach().float().cpu()
                entry["k_raw_full"] = k_raw_full.detach().float().cpu()
                entry["v_raw_full"] = v_raw_full.detach().float().cpu()
                entry["q_raw_focus"] = q_raw_focus.detach().float().cpu()
                entry["k_raw_focus"] = k_raw_focus.detach().float().cpu()
                entry["v_raw_focus"] = v_raw_focus.detach().float().cpu()
                entry["q_pre"] = q_pre.detach().float().cpu()
                entry["k_pre"] = k_pre.detach().float().cpu()
                entry["q_post"] = q_post.detach().float().cpu()
                entry["k_post"] = k_post.detach().float().cpu()
            return _hook

        handles.append(blk.register_forward_pre_hook(_mk_blk_prehook(L), with_kwargs=True))
        handles.append(attn.register_forward_pre_hook(_mk_attn_prehook(L, attn), with_kwargs=True))

    try:
        for input_ids, base_pos in tqdm(tokenized, desc="res_attn exp3/4/5: collect qkv/rope"):
            if int(input_ids.shape[1]) < int(max_tok):
                continue
            cache.clear()
            _ = _forward_basic(model, input_ids[:, :max_tok], base_pos[:, :max_tok])

            ok = True
            for L in layer_idxs:
                entry = cache.get(int(L), {})
                need = [
                    "pre_attn", "attn_in",
                    "q_raw_full", "k_raw_full", "v_raw_full",
                    "q_raw_focus", "k_raw_focus", "v_raw_focus",
                    "q_pre", "k_pre", "q_post", "k_post",
                ]
                if not all(k in entry for k in need):
                    ok = False
                    break
            if not ok:
                continue

            for L in layer_idxs:
                entry = cache[int(L)]
                pre = entry["pre_attn"][0, :max_tok, :].to(dtype=torch.float32)
                attn_in = entry["attn_in"][0, :max_tok, :].to(dtype=torch.float32)
                q_full = entry["q_raw_full"][0, :, :max_tok, :].to(dtype=torch.float32)
                k_full = entry["k_raw_full"][0, :, :max_tok, :].to(dtype=torch.float32)
                v_full = entry["v_raw_full"][0, :, :max_tok, :].to(dtype=torch.float32)
                q_focus = entry["q_raw_focus"][0, :, :max_tok, :].to(dtype=torch.float32)
                k_focus = entry["k_raw_focus"][0, :, :max_tok, :].to(dtype=torch.float32)
                v_focus = entry["v_raw_focus"][0, :, :max_tok, :].to(dtype=torch.float32)
                q_pre = entry["q_pre"][0, :, :max_tok, :].to(dtype=torch.float32)
                k_pre = entry["k_pre"][0, :, :max_tok, :].to(dtype=torch.float32)
                q_post = entry["q_post"][0, :, :max_tok, :].to(dtype=torch.float32)
                k_post = entry["k_post"][0, :, :max_tok, :].to(dtype=torch.float32)

                probe_map = [0, 1, 8]
                for didx, d in enumerate(focus_dims):
                    d = int(d)
                    for tidx, tok_idx in enumerate(probe_map):
                        if tok_idx >= int(pre.size(0)):
                            continue
                        input_pre_sum[int(L)][didx, tidx] += float(pre[tok_idx, d].item())
                        input_attn_sum[int(L)][didx, tidx] += float(attn_in[tok_idx, d].item())

                query_positions = [int(q) for q in range(int(query_token_min), int(max_tok))]
                query_positions = [q for q in query_positions if q < int(max_tok)]
                if not query_positions:
                    query_positions = [int(max_tok) - 1]

                q_focus_norm = []
                q_full_norm = []
                q_focus_cos = []
                q_rot = []
                pre_align = []
                post_align = []
                for qpos in query_positions:
                    q_focus_vec = q_focus[:, qpos, :]
                    q_full_vec = q_full[:, qpos, :]
                    k_focus_vec = k_focus[:, 0, :]
                    q_pre_vec = q_pre[:, qpos, :]
                    q_post_vec = q_post[:, qpos, :]
                    k_pre_vec0 = k_pre[:, 0, :]
                    k_post_vec0 = k_post[:, 0, :]

                    q_focus_norm.append(q_focus_vec.norm(dim=1))
                    q_full_norm.append(q_full_vec.norm(dim=1))
                    q_focus_cos.append(F.cosine_similarity(q_focus_vec, k_focus_vec, dim=1))
                    q_rot.append(F.cosine_similarity(q_pre_vec, q_post_vec, dim=1))
                    pre_align.append(F.cosine_similarity(q_pre_vec, k_pre_vec0, dim=1))
                    post_align.append(F.cosine_similarity(q_post_vec, k_post_vec0, dim=1))

                q_focus_ratio_sum[int(L)] += torch.stack(q_focus_norm, dim=0).mean(dim=0).div(
                    torch.stack(q_full_norm, dim=0).mean(dim=0).clamp_min(EPS)
                ).detach().cpu().numpy()
                qk_focus_cos_sum[int(L)] += torch.stack(q_focus_cos, dim=0).mean(dim=0).detach().cpu().numpy()
                q_rot_cos_sum[int(L)] += torch.stack(q_rot, dim=0).mean(dim=0).detach().cpu().numpy()
                pre_align_sum[int(L)] += torch.stack(pre_align, dim=0).mean(dim=0).detach().cpu().numpy()
                post_align_sum[int(L)] += torch.stack(post_align, dim=0).mean(dim=0).detach().cpu().numpy()

                k_focus_ratio_sum[int(L)] += k_focus[:, 0, :].norm(dim=1).div(
                    k_full[:, 0, :].norm(dim=1).clamp_min(EPS)
                ).detach().cpu().numpy()
                v_focus_ratio_sum[int(L)] += v_focus[:, 0, :].norm(dim=1).div(
                    v_full[:, 0, :].norm(dim=1).clamp_min(EPS)
                ).detach().cpu().numpy()
                k_rot_cos_sum[int(L)] += F.cosine_similarity(
                    k_pre[:, 0, :], k_post[:, 0, :], dim=1
                ).detach().cpu().numpy()

            n += 1
    finally:
        for h in handles:
            try:
                h.remove()
            except Exception:
                pass

    if n == 0:
        return None

    summary = {
        "n": int(n),
        "focus_dims": [int(d) for d in focus_dims],
        "input_pre": {},
        "input_attn": {},
        "q_focus_ratio": {},
        "k_focus_ratio": {},
        "v_focus_ratio": {},
        "qk_focus_cos": {},
        "q_rot_cos": {},
        "k_rot_cos": {},
        "pre_align": {},
        "post_align": {},
    }
    for L in layer_idxs:
        summary["input_pre"][int(L)] = (input_pre_sum[int(L)] / float(n)).tolist()
        summary["input_attn"][int(L)] = (input_attn_sum[int(L)] / float(n)).tolist()
        summary["q_focus_ratio"][int(L)] = (q_focus_ratio_sum[int(L)] / float(n)).tolist()
        summary["k_focus_ratio"][int(L)] = (k_focus_ratio_sum[int(L)] / float(n)).tolist()
        summary["v_focus_ratio"][int(L)] = (v_focus_ratio_sum[int(L)] / float(n)).tolist()
        summary["qk_focus_cos"][int(L)] = (qk_focus_cos_sum[int(L)] / float(n)).tolist()
        summary["q_rot_cos"][int(L)] = (q_rot_cos_sum[int(L)] / float(n)).tolist()
        summary["k_rot_cos"][int(L)] = (k_rot_cos_sum[int(L)] / float(n)).tolist()
        summary["pre_align"][int(L)] = (pre_align_sum[int(L)] / float(n)).tolist()
        summary["post_align"][int(L)] = (post_align_sum[int(L)] / float(n)).tolist()
    return summary


def _select_best_res_attn_layers(summary, topk=2):
    items = []
    for L, vals in summary["qk_focus_cos"].items():
        items.append((int(L), _safe_mean(vals)))
    items = sorted(items, key=lambda kv: -float(kv[1]))
    return [int(L) for L, _score in items[:int(max(1, topk))]]


def _install_res_attn_proj_ablation_hooks(
    model,
    layer_idxs,
    focus_dims,
    mode,
    q_token_min=4,
    kv_token_idx=0,
):
    handles = []
    dims = [int(d) for d in focus_dims]
    proj_name = {"q": "q_proj", "k": "k_proj", "v": "v_proj"}[str(mode)]

    for L in layer_idxs:
        attn = model.model.layers[int(L)].self_attn
        proj = getattr(attn, proj_name)

        def _mk_hook(_mode):
            def _hook(_module, args):
                x = args[0]
                x2 = x.clone()
                S = int(x2.size(1))
                if _mode == "q":
                    start = max(0, min(int(q_token_min), S))
                    if start < S:
                        x2[:, start:, dims] = 0.0
                else:
                    if 0 <= int(kv_token_idx) < S:
                        x2[:, int(kv_token_idx), dims] = 0.0
                return (x2,)
            return _hook

        handles.append(proj.register_forward_pre_hook(_mk_hook(str(mode))))
    return handles


def _resolve_res_attn_layer_idxs(model, args):
    if args.res_attn_layers:
        return [int(L) for L in args.res_attn_layers]
    return list(range(int(model.config.num_hidden_layers)))


def _resolve_res_attn_focus_dims(model, tokenized, args, layer_idxs):
    if args.res_attn_focus_dims:
        return {
            "focus_dims": [int(d) for d in args.res_attn_focus_dims],
            "input_pack": None,
            "dim_pack": None,
        }
    input_pack = _collect_res_attn_input_means(
        model,
        tokenized,
        layer_idxs,
        max_tok=int(args.res_attn_max_tok),
    )
    if input_pack is None:
        raise RuntimeError("Failed to collect attention inputs for auto focus-dim selection.")
    dim_pack = _auto_select_res_attn_focus_dims(
        input_pack["attn_means"],
        topn=int(args.res_attn_top_dims),
        min_rel_to_top1=float(args.res_attn_min_rel_to_top1),
    )
    return {
        "focus_dims": [int(d) for d in dim_pack["focus_dims"]],
        "input_pack": input_pack,
        "dim_pack": dim_pack,
    }


def _run_res_attn_exp1(model, tokenized, args):
    layer_idxs = _resolve_res_attn_layer_idxs(model, args)
    input_pack = _collect_res_attn_input_means(
        model,
        tokenized,
        layer_idxs,
        max_tok=int(args.res_attn_max_tok),
    )
    if input_pack is None:
        raise RuntimeError("res_attn exp1: failed to collect attention inputs")
    dim_pack = _auto_select_res_attn_focus_dims(
        input_pack["attn_means"],
        topn=int(args.res_attn_top_dims),
        min_rel_to_top1=float(args.res_attn_min_rel_to_top1),
    )
    focus_dims = [int(d) for d in dim_pack["focus_dims"]]
    _write_json(
        os.path.join(args.outdir, "focus_dims.json"),
        {
            "n": int(input_pack["n"]),
            "focus_dims": focus_dims,
            "score_items": dim_pack["score_items"],
            "per_layer_ranked": dim_pack["per_layer_ranked"],
        },
    )
    _plot_res_attn_topdim_scores(
        dim_pack["score_items"],
        os.path.join(args.outdir, "focus_dim_scores.png"),
        title=f"res_attn exp1: aggregate top dims (N={input_pack['n']})",
        topk=12,
    )
    return {"focus_dims": focus_dims, "n": int(input_pack["n"])}


def _run_res_attn_exp2(model, tokenized, args):
    layer_idxs = _resolve_res_attn_layer_idxs(model, args)
    input_pack = _collect_res_attn_input_means(
        model,
        tokenized,
        layer_idxs,
        max_tok=int(args.res_attn_max_tok),
    )
    if input_pack is None:
        raise RuntimeError("res_attn exp2: failed to collect attention inputs")
    resolved = _resolve_res_attn_focus_dims(model, tokenized, args, layer_idxs)
    focus_dims = resolved["focus_dims"]
    _plot_res_attn_focus_traces(
        input_pack["pre_means"],
        input_pack["attn_means"],
        focus_dims,
        os.path.join(args.outdir, "attn_input_focus_traces.png"),
        title=f"res_attn exp2: focus dims through attention input (N={input_pack['n']})",
    )
    _write_json(
        os.path.join(args.outdir, "attn_input_means.json"),
        {
            "n": int(input_pack["n"]),
            "focus_dims": focus_dims,
            "pre_means": input_pack["pre_means"],
            "attn_means": input_pack["attn_means"],
        },
    )
    return {"focus_dims": focus_dims, "n": int(input_pack["n"])}


def _run_res_attn_exp345(model, tokenized, args):
    layer_idxs = _resolve_res_attn_layer_idxs(model, args)
    resolved = _resolve_res_attn_focus_dims(model, tokenized, args, layer_idxs)
    focus_dims = resolved["focus_dims"]
    summary = _collect_res_attn_focus_summary(
        model,
        tokenized,
        layer_idxs,
        focus_dims,
        max_tok=int(args.res_attn_max_tok),
        query_token_min=int(args.res_attn_query_token_min),
    )
    if summary is None:
        raise RuntimeError("res_attn exp3/4/5: failed to collect qkv/rope summary")
    return focus_dims, summary


def _run_res_attn_exp3(model, tokenized, args):
    focus_dims, summary = _run_res_attn_exp345(model, tokenized, args)
    _write_json(os.path.join(args.outdir, "qk_summary.json"), summary)
    _plot_res_attn_qk_alignment(
        summary,
        os.path.join(args.outdir, "qk_focus_alignment.png"),
        title=f"res_attn exp3: Q/K focus alignment (dims={focus_dims})",
    )
    _plot_res_attn_layer_head_heatmap(
        summary["qk_focus_cos"],
        os.path.join(args.outdir, "qk_focus_alignment_heatmap.png"),
        title="res_attn exp3: Q/K focus alignment by layer/head",
        cbar_label="cos(q_focus, k_focus)",
        vmin=-1.0,
        vmax=1.0,
    )
    return {"focus_dims": focus_dims, "n": int(summary["n"])}


def _run_res_attn_exp4(model, tokenized, args):
    focus_dims, summary = _run_res_attn_exp345(model, tokenized, args)
    _plot_res_attn_qkv_ratios(
        summary,
        os.path.join(args.outdir, "qkv_focus_ratio.png"),
        title=f"res_attn exp4: focus-signal strength in Q/K/V (dims={focus_dims})",
    )
    _plot_res_attn_layer_head_heatmap(
        summary["v_focus_ratio"],
        os.path.join(args.outdir, "v_focus_ratio_heatmap.png"),
        title="res_attn exp4: V focus/full ratio by layer/head",
        cbar_label="||V_focus|| / ||V_full||",
    )
    _write_json(os.path.join(args.outdir, "v_content_summary.json"), summary)
    return {"focus_dims": focus_dims, "n": int(summary["n"])}


def _run_res_attn_exp5(model, tokenized, args):
    focus_dims, summary = _run_res_attn_exp345(model, tokenized, args)
    _plot_res_attn_rope(
        summary,
        os.path.join(args.outdir, "rope_rotation_and_alignment.png"),
        title=f"res_attn exp5: RoPE rotation and alignment preservation (dims={focus_dims})",
    )
    delta_align = {
        int(L): (
            np.asarray(summary["post_align"][L], dtype=np.float32) -
            np.asarray(summary["pre_align"][L], dtype=np.float32)
        ).tolist()
        for L in summary["pre_align"]
    }
    _plot_res_attn_layer_head_heatmap(
        delta_align,
        os.path.join(args.outdir, "rope_alignment_delta_heatmap.png"),
        title="res_attn exp5: post-RoPE alignment minus pre-RoPE alignment",
        cbar_label="delta cosine",
        vmin=-1.0,
        vmax=1.0,
    )
    _write_json(os.path.join(args.outdir, "rope_summary.json"), summary)
    return {"focus_dims": focus_dims, "n": int(summary["n"])}


def _run_res_attn_exp6(model, tokenized, args):
    layer_idxs = _resolve_res_attn_layer_idxs(model, args)
    focus_dims, summary = _run_res_attn_exp345(model, tokenized, args)
    if args.res_attn_ablate_layers:
        best_layers = [int(L) for L in args.res_attn_ablate_layers]
    else:
        best_layers = _select_best_res_attn_layers(summary, topk=int(args.res_attn_best_layers))

    baseline = sorted(_scan_sink_attention_only(model, tokenized, layer_idxs), key=lambda x: x["layer"])
    series = [("baseline", baseline)]
    ablation_payload = {
        "focus_dims": focus_dims,
        "best_layers": best_layers,
        "baseline": baseline,
        "series": {},
    }
    for mode, label in [("q", "Q focus ablated"), ("k", "K focus ablated"), ("v", "V focus ablated")]:
        handles = _install_res_attn_proj_ablation_hooks(
            model,
            best_layers,
            focus_dims,
            mode=mode,
            q_token_min=int(args.res_attn_query_token_min),
            kv_token_idx=0,
        )
        try:
            stats = sorted(_scan_sink_attention_only(model, tokenized, layer_idxs), key=lambda x: x["layer"])
        finally:
            for h in handles:
                try:
                    h.remove()
                except Exception:
                    pass
        series.append((label, stats))
        ablation_payload["series"][str(mode)] = stats

    _plot_progression_multi(
        series,
        args.outdir,
        key="sink_attn",
        ylabel="Attn(Q[q>=4] -> K[0])",
        title=f"res_attn exp6: Q/K/V-only focus ablation (dims={focus_dims}, layers={best_layers})",
        fname="sink_attn_ablation.png",
        mode="prob",
    )
    _write_json(os.path.join(args.outdir, "ablation_summary.json"), ablation_payload)
    return {"focus_dims": focus_dims, "best_layers": best_layers, "n": int(summary["n"])}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="bf16", choices=["auto", "bf16", "fp16", "fp32"])
    p.add_argument("--prompt-file", default="prompt_sets_v512_t32/natural_mixed.txt")
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--head", type=int, default=0)
    # scanning mode
    p.add_argument("--scan", action="store_true")
    p.add_argument("--scan-interval", type=int, default=1, help="Interval to scan layers")
    # print mode
    p.add_argument("--print", dest="print_mode", choices=PRINT_CHOICES, default="qkv")
    p.add_argument("--qpos", default=None, help="Comma-separated list of query positions for --print qkv, eg. '256,512,768")
    p.add_argument("--sink-idx", type=int, nargs="+", default=[0], help="Indices of the sink in qkv mode")
    p.add_argument("--target-idx", type=int, default=None, help="Index of the target token for --print qkv")
    # perturbations
    p.add_argument("--rope", default=None, help="Comma-separated list of token_idx=rope_pos, eg. '12=0,42=1")
    p.add_argument("--mask", default=None, choices=["upper"], help="Causal mask type")
    p.add_argument("--random-init", action="store_true", help="DO NOT load pretrained weights")
    # lower attn metrics
    p.add_argument("--lower-attn", action="store_true", help="Iteratively lower attention on sink key at each layer")
    p.add_argument("--only-stop-layer", type=int, default=None, help="Only apply lower attention to this layer (0-indexed)")
    p.add_argument("--lower-factor", type=float, default=0.5, help="Factor to lower attention by")
    p.add_argument("--only-return-sink-value", action="store_true", help="When lowering attention, replace attention sum with only attn_to_sink * V_sink")
    # subspaces
    p.add_argument("--find-value-subspace", action="store_true", help="Collect V at token 0 and non-sink positions")
    p.add_argument("--find-key-subspace", action="store_true", help="Collect K at token 0 and non-sink positions")
    p.add_argument("--find-mlp-subspace", action="store_true", help="Collect MLP internals at token 0 and non-sink positions")
    p.add_argument("--mlp", nargs="+", choices=["z", "g", "g-row", "g-sign", "u", "residual"], default=None, help="When --find-mlp-subspace, choose which sections to print")
    p.add_argument("--pca-topk", type=int, default=6, help="Top-k PCA for groups of vectors")
    p.add_argument("--plot-activations", default=None, help="Plot 3D activations for mlp.L or attn.L")
    p.add_argument("--plot-dim-after-attn", type=str, nargs="+", default=None,
                   help="Residual stream decomposition. First arg is target like 'mlp.1' or 'attn.2', rest are dim indices.")
    p.add_argument("--plot-down-out-contrib", type=int, nargs="+", default=None,
                   help="For --layer L, show top down_in contributors to given output dims of down_proj.")
    p.add_argument("--plot-attn-cos", action="store_true",
                   help="For --layer L, plot cosine similarity of attn_out and embed vectors vs tok0.")
    p.add_argument(
        "--max-keep",
        type=int,
        default=8,
        help="Max selected input dims per projection (used by MLP plotting).",
    )
    # decomposition of input
    p.add_argument("--decompose-ln", action="store_true", help="For --layer L, decompose the norm input LN(residual + attn + mlp) at L")
    p.add_argument("--decompose-output", action="store_true", help="For --layer L, decompose the output (residual + attn + mlp) at L")
    p.add_argument("--decompose-mlp-in", action="store_true")
    # ablation
    p.add_argument("--ablate-mlp-out", choices=["magnitude", "direction"], default=None, help="Ablate MLP output at token 0.")
    p.add_argument("--vec-idx", type=int, nargs="+", default=None, help="Indices of the vectors to ablate.")
    # attention recalculation ablation
    p.add_argument("--recalculate-attn", type=int, nargs="+", default=None,
                   help="Ablate specified attn layers to self-attend only, then compare gate selectivity.")
    # res_attn experiments
    p.add_argument(
        "--res-attn-exp",
        choices=["1", "2", "3", "4", "5", "6"],
        default=None,
        help="Run a single attention-side sink experiment: 1=focus dims, 2=attn input trace, 3=QK readout, 4=V content, 5=RoPE, 6=Q/K/V ablation.",
    )
    p.add_argument("--res-attn-layers", type=int, nargs="+", default=None, help="Optional subset of layers for a res_attn experiment.")
    p.add_argument("--res-attn-max-tok", type=int, default=9, help="Sequence length used by res_attn experiments.")
    p.add_argument("--res-attn-max-prompts", type=int, default=None, help="Optional prompt cap for faster res_attn runs.")
    p.add_argument("--res-attn-focus-dims", type=int, nargs="+", default=None, help="Manually specify focus d_model dims.")
    p.add_argument("--res-attn-top-dims", type=int, default=2, help="How many focus dims to keep when auto-selecting.")
    p.add_argument("--res-attn-min-rel-to-top1", type=float, default=0.20, help="Keep auto-selected outlier dims above this relative threshold.")
    p.add_argument("--res-attn-query-token-min", type=int, default=4, help="First query token index used in attention-side averages.")
    p.add_argument("--res-attn-best-layers", type=int, default=2, help="Number of strongest Q/K alignment layers to ablate in experiment 6.")
    p.add_argument("--res-attn-ablate-layers", type=int, nargs="+", default=None, help="Override auto-selected ablation layers for experiment 6.")
    # output
    p.add_argument("--outdir", default="results")
    args = p.parse_args()

    _disable_packed_sequence_splitting()
    tok, model = load_model(args.model, args.device, args.dtype, random_init=args.random_init)

    prompts = _load_prompts_from_file(args.prompt_file)
    if args.res_attn_max_prompts is not None:
        prompts = prompts[:int(max(0, args.res_attn_max_prompts))]

    tokenized = []
    for text in prompts:
        input_ids = tokenize(tok, text)
        # Shuffle tokens to remove positional bias from sentence structure
        perm = torch.randperm(input_ids.shape[1])
        input_ids = input_ids[:, perm]
        base_pos = make_position_ids(input_ids.shape[1])
        tokenized.append((input_ids, base_pos))
    print(f"[Tokenized] Shuffled tokens within each prompt")
    print(f"[Tokenized] Tokens[0, 0] is {tokenized[0][0][0, 0]}")
    print(f"[Tokenized] Tokens[0, 0] text is {tok.decode(tokenized[0][0][0, 0])}")

    os.makedirs(args.outdir, exist_ok=True)

    if args.res_attn_exp:
        if args.res_attn_exp == "1":
            result = _run_res_attn_exp1(model, tokenized, args)
            print(f"[res_attn exp1] focus_dims={result['focus_dims']} N={result['n']}")
            return
        if args.res_attn_exp == "2":
            result = _run_res_attn_exp2(model, tokenized, args)
            print(f"[res_attn exp2] focus_dims={result['focus_dims']} N={result['n']}")
            return
        if args.res_attn_exp == "3":
            result = _run_res_attn_exp3(model, tokenized, args)
            print(f"[res_attn exp3] focus_dims={result['focus_dims']} N={result['n']}")
            return
        if args.res_attn_exp == "4":
            result = _run_res_attn_exp4(model, tokenized, args)
            print(f"[res_attn exp4] focus_dims={result['focus_dims']} N={result['n']}")
            return
        if args.res_attn_exp == "5":
            result = _run_res_attn_exp5(model, tokenized, args)
            print(f"[res_attn exp5] focus_dims={result['focus_dims']} N={result['n']}")
            return
        if args.res_attn_exp == "6":
            result = _run_res_attn_exp6(model, tokenized, args)
            print(f"[res_attn exp6] focus_dims={result['focus_dims']} best_layers={result['best_layers']} N={result['n']}")
            return

    if args.plot_activations:
        kind, Lp = _parse_plot_activations_spec(args.plot_activations)
        if kind is None:
            raise ValueError
        if not (0 <= Lp < model.config.num_hidden_layers):
            raise ValueError
        
        if kind == "attn":
            mean_act = _collect_component_mean_activations(model, tokenized, Lp, kind)
            if mean_act is None:
                raise RuntimeError
            
            out_path = os.path.join(args.outdir, f"activations_{kind}.L{Lp}.png")
            _plot_activations_3d(mean_act, out_path, f"Mean {kind} activations at layer {Lp}")
            print(f"[plot_activations] Saved to {out_path}")
            return

        if kind == "mlp":
            pack = _collect_mlp_grid_mean_tensors(model, tokenized, Lp, max_tok=9)
            if pack is None:
                raise RuntimeError

            acts = pack["acts"]
            projs = pack["projs"]
            out_path = os.path.join(args.outdir, f"activations_mlp_grid_L{Lp}.png")
            _plot_mlp_grid_3d(
                acts=acts,
                projs=projs,
                out_path=out_path,
                title=f"MLP grid means @ L={Lp} (N={pack['n']})",
                max_keep=args.max_keep,
            )
            print(f"[plot_activation] Saved grid to {out_path}")

            # rms_out outlier dims (tok0 special) — trace back to rms_in
            rms_out_arr = np.asarray(acts["rms_out"], dtype=np.float32)
            rms_out_outliers = _filter_ranked_act_outliers_by_top1(
                rms_out_arr,
                _rank_act_outlier_dims(rms_out_arr, mult_global=50.0, mult_dim=5.0),
                0.10,
            )
            rms_out_outliers = [int(d) for d in rms_out_outliers[:4]]
            if rms_out_outliers:
                out_path_rms_tok0 = os.path.join(
                    args.outdir,
                    f"activations_mlp_rms_tok0_outlier_dims_L{Lp}.png"
                )
                saved_rms_tok0 = _plot_mlp_rms_dim_across_tokens(
                    acts=acts,
                    dims=rms_out_outliers,
                    out_path=out_path_rms_tok0,
                    title=f"rms_in vs rms_out at tok0 outlier dims @ L={Lp} (N={pack['n']})",
                )
                if saved_rms_tok0:
                    print(f"[plot_activation] rms_out tok0 outlier dims: {rms_out_outliers}")
                    print(f"[plot_activation] Saved rms tok0 outlier dims to {out_path_rms_tok0}")

            out_path_bar_plot_outlier = os.path.join(
                args.outdir,
                f"activations_mlp_downproj_outlier_contrib_stacked_L{Lp}.png"
            )
            saved_outlier = _print_mlp_downproj_outlier_contrib_stacked(
                acts=acts,
                projs=projs,
                out_path=out_path_bar_plot_outlier,
                title=f"MLP downproj outlier contrib stacked @ L={Lp} (N={pack['n']})",
            )
            if saved_outlier:
                print(f"[plot_activation] Saved bar plot outlier contrib stacked to {out_path_bar_plot_outlier}")

            out_path_down_in_decomp = os.path.join(
                args.outdir,
                f"activations_mlp_down_in_decomp_L{Lp}.png"
            )
            saved_decomp = _plot_mlp_down_in_decomposition(
                acts=acts,
                out_path=out_path_down_in_decomp,
                title=f"MLP down_in outlier decomposition @ L={Lp} (N={pack['n']})",
            )
            if saved_decomp:
                print(f"[plot_activation] Saved down_in decomposition to {out_path_down_in_decomp}")

            out_path_l2 = os.path.join(
                args.outdir,
                f"activations_mlp_rms_in_l2_norm_L{Lp}.png"
            )
            saved_l2 = _plot_mlp_rms_in_l2_norm(
                acts=acts,
                out_path=out_path_l2,
                title=f"rms_in L2 norm per token @ L={Lp} (N={pack['n']})",
            )
            if saved_l2:
                print(f"[plot_activation] Saved rms_in L2 norm to {out_path_l2}")

            return

    if args.plot_dim_after_attn:
        # First arg is target like "mlp.1" or "attn.2", rest are dim indices
        target = args.plot_dim_after_attn[0]
        if "." not in target:
            raise ValueError("First arg to --plot-dim-after-attn must be target like 'mlp.1' or 'attn.2'")
        dims = [int(d) for d in args.plot_dim_after_attn[1:]]
        if not dims:
            print("[plot_dim_after_attn] No dims specified, skipped")
            return

        pack = _collect_residual_stream_components(model, tokenized, target, max_tok=9)
        if pack is None:
            raise RuntimeError("Failed to collect residual stream components")

        dim_str = "_".join(str(d) for d in dims)
        out_path = os.path.join(
            args.outdir,
            f"residual_decomp_{target}_{dim_str}.png"
        )
        saved = _plot_dim_after_attn(
            pack=pack,
            dims=dims,
            out_path=out_path,
            title=f"residual stream decomposition up to {target} (N={pack['n']})",
        )
        if saved:
            print(f"[plot_dim_after_attn] Saved to {out_path}")
        return

    if args.plot_attn_cos:
        Lp = args.layer
        if Lp is None:
            raise ValueError("--plot-attn-cos requires --layer L")
        target = f"mlp.{Lp}"
        pack = _collect_residual_stream_components(model, tokenized, target, max_tok=9)
        if pack is None:
            raise RuntimeError("Failed to collect residual stream components")

        out_path = os.path.join(
            args.outdir,
            f"attn_cos_L{Lp}.png"
        )
        saved = _plot_attn_cos(
            pack=pack,
            out_path=out_path,
            title=f"cosine similarity vs tok0 @ components up to mlp.{Lp} (N={pack['n']})",
        )
        if saved:
            print(f"[plot_attn_cos] Saved to {out_path}")
        return

    if args.plot_down_out_contrib:
        Lp = args.layer
        if Lp is None:
            raise ValueError("--plot-down-out-contrib requires --layer L")
        out_dims = [int(d) for d in args.plot_down_out_contrib]

        pack = _collect_mlp_grid_mean_tensors(model, tokenized, Lp, max_tok=9)
        if pack is None:
            raise RuntimeError("Failed to collect MLP data")

        dim_str = "_".join(str(d) for d in out_dims)

        out_path_ma = os.path.join(
            args.outdir,
            f"down_out_mag_align_L{Lp}_{dim_str}.png"
        )
        saved_ma = _plot_down_out_magnitude_alignment(
            acts=pack["acts"],
            projs=pack["projs"],
            out_dims=out_dims,
            out_path=out_path_ma,
            title=f"down_out magnitude vs alignment @ mlp.{Lp} (N={pack['n']})",
        )
        if saved_ma:
            print(f"[plot_down_out_contrib] Saved mag/align to {out_path_ma}")

        # Collect ablated MLP grid tensors if recalculate-attn is set
        ablated_pack = None
        if args.recalculate_attn:
            print(f"[plot_down_out_contrib] Collecting ablated MLP grid tensors (self-attend attn {args.recalculate_attn})...")
            abl_handles = _install_self_attend_only_hooks(model, args.recalculate_attn)
            try:
                ablated_pack = _collect_mlp_grid_mean_tensors(model, tokenized, Lp, max_tok=9)
            finally:
                for hh in abl_handles:
                    hh.remove()

        out_path_gate = os.path.join(
            args.outdir,
            f"down_out_gate_analysis_L{Lp}_{dim_str}.png"
        )
        saved_gate = _plot_down_out_gate_analysis(
            acts=pack["acts"],
            projs=pack["projs"],
            out_dims=out_dims,
            out_path=out_path_gate,
            title=f"gate analysis for down_out dims {out_dims} @ mlp.{Lp} (N={pack['n']})",
            ablated_acts=ablated_pack["acts"] if ablated_pack else None,
        )
        if saved_gate:
            print(f"[plot_down_out_contrib] Saved gate analysis to {out_path_gate}")


        out_path_wd = os.path.join(
            args.outdir,
            f"weight_distribution_L{Lp}_{dim_str}.png",
        )
        _plot_weight_distribution(
            projs=pack["projs"],
            out_dims=out_dims,
            out_path=out_path_wd,
            title=f"Weight distributions @ mlp.{Lp}, dims {out_dims}",
        )
        print(f"[plot_down_out_contrib] Saved weight distribution to {out_path_wd}")

        if args.recalculate_attn:
            print(f"[plot_down_out_contrib] Collecting original gate/up energy fractions...")
            orig_contrib = _collect_gate_with_ablation(
                model, tokenized, Lp,
                attn_ablate_idxs=None,
                projs=pack["projs"], out_dims=out_dims,
            )
            print(f"[plot_down_out_contrib] Running self-attend-only ablation on attn layers {args.recalculate_attn}...")
            ablated = _collect_gate_with_ablation(
                model, tokenized, Lp, args.recalculate_attn,
                projs=pack["projs"], out_dims=out_dims,
            )
            if orig_contrib and ablated:
                out_path_contrib = os.path.join(
                    args.outdir,
                    f"gate_up_contribution_L{Lp}_{dim_str}.png",
                )
                _plot_contribution_analysis(
                    orig_data=orig_contrib,
                    ablated_data=ablated,
                    projs=pack["projs"],
                    out_dims=out_dims,
                    attn_ablate_idxs=args.recalculate_attn,
                    out_path=out_path_contrib,
                    title=f"Contribution analysis for dims {out_dims} @ mlp.{Lp}",
                )
                print(f"[plot_down_out_contrib] Saved contribution analysis to {out_path_contrib}")
            else:
                print("[plot_down_out_contrib] Collection returned no data.")

        return

    min_len = min(ids.shape[1] for (ids, _bp) in tokenized)
    last_q = min_len - 1
    target_q = last_q if args.target_idx is None else max(0, min(last_q, args.target_idx))
    sink_idxs = [max(0, min(last_q, int(i))) for i in (args.sink_idx or [0])]

    rope_str = args.rope
    rope_overrides = parse_overrides(rope_str) if rope_str else None

    num_layers = model.config.num_hidden_layers
    num_heads = model.config.num_attention_heads

    def _run_scan_pass(scan_layers, rope_overrides_local, sink_idxs_local):
        per_layer_acc = {
            L: {
                "k_norm_h": {int(s): [] for s in sink_idxs_local}, # list of [H]
                "v_norm_h": {int(s): [] for s in sink_idxs_local},
                "cos_h": {int(s): [] for s in sink_idxs_local},
                "sink_attn_h": {int(s): [] for s in sink_idxs_local},
                "out_norm": {int(s): [] for s in sink_idxs_local}, 
                "attn_out_norm": {int(s): [] for s in sink_idxs_local},
                "hid_out_norm": {int(s): [] for s in sink_idxs_local},  # block output hidden-state norm
                "k_vecs_h": {int(s): [] for s in sink_idxs_local}, # list of [H, D]
                "v_vecs_h": {int(s): [] for s in sink_idxs_local},
                "out_vecs": {int(s): [] for s in sink_idxs_local}, # list of [D]
            }
            for L in scan_layers
        }
  
        per_layer_maps = {L: [] for L in scan_layers}

        scan_maps, scan_titles = [], []
        min_len = min(ids.shape[1] for (ids, _bp) in tokenized)
        last_q = min_len - 1
        target_q = last_q if args.target_idx is None else max(0, min(last_q, args.target_idx))

        store = {}
        handles = _capture_qkv_multi(
            model, 
            scan_layers, 
            store,
            capture_mlp_out=True,
            capture_attn_out=True,
        )
        try:
            for input_ids, base_pos in tqdm(tokenized, desc="Scanning prompts", position=0, leave=False):
                for L in list(store.keys()):
                    store[L].clear()
                pos_ids_perturbed, _ = apply_perturbations(base_pos, rope_overrides=rope_overrides_local)
                if args.print_mode == "qkv":
                    attns, hidden_states = prefill(model, input_ids, pos_ids_perturbed, return_hidden_states=True)
                else:
                    attns = prefill(model, input_ids, pos_ids_perturbed)
                    hidden_states = None

                for L in scan_layers:
                    if args.print_mode == "qkv":
                        qkv = store[L]
                        q, k, v = qkv["q"], qkv["k"], qkv["v"]
                        H = qkv["residual"]
                        attn_out = qkv["attn_out"]
                        mlp_out = qkv["mlp_out"]

                        hm_all = _pick_all_heads_with_caches(model, attns, L)
                        q_all = q[0, :, 4:, :].to(dtype=torch.float32) # [H, Q', D]
                        qn = F.normalize(q_all, dim=2)

                        for sink_idx in sink_idxs_local:
                            sink_idx = int(sink_idx)
                            
                            k_sink, v_sink = k[0, :, sink_idx, :], v[0, :, sink_idx, :]  # [H, D]
                            k_norm_h, v_norm_h = k_sink.norm(dim=1), v_sink.norm(dim=1)
                        
                            kn = F.normalize(k_sink.to(dtype=torch.float32), dim=1) # [H, D]
                            cos_hq = (qn * kn[:, None, :]).sum(dim=2) # [H, Q']
                            cos_h = cos_hq.mean(dim=1) # [H]

                            sink_qmean_per_head = hm_all[:, 4:, sink_idx].mean(dim=1) # [H]

                            out_sink = mlp_out[0, sink_idx] 
                            aout_sink = attn_out[0, sink_idx]
                        
                            out_norm = float(torch.log(out_sink.norm().clamp_min(EPS)).item())
                            attn_out_norm = float(torch.log(aout_sink.norm().clamp_min(EPS)).item())
                            # Block-output hidden-state norm (cumulative residual stream)
                            # hidden_states[L+1] = output of layer L (before final RMSNorm)
                            hid_out_norm = float("nan")
                            if hidden_states is not None:
                                try:
                                    hs_vec = hidden_states[int(L) + 1][0, sink_idx, :].to(dtype=torch.float32)
                                    hid_out_norm = float(torch.log(hs_vec.norm().clamp_min(EPS)).item())
                                except Exception:
                                    pass

                            per_layer_acc[L]["k_norm_h"][sink_idx].append(k_norm_h.detach().cpu())
                            per_layer_acc[L]["v_norm_h"][sink_idx].append(v_norm_h.detach().cpu())
                            per_layer_acc[L]["cos_h"][sink_idx].append(cos_h.detach().cpu())
                            per_layer_acc[L]["sink_attn_h"][sink_idx].append(sink_qmean_per_head.detach().cpu())
                            per_layer_acc[L]["out_norm"][sink_idx].append(out_norm)
                            per_layer_acc[L]["attn_out_norm"][sink_idx].append(attn_out_norm)
                            per_layer_acc[L]["hid_out_norm"][sink_idx].append(hid_out_norm)
                            per_layer_acc[L]["k_vecs_h"][sink_idx].append(k_sink.detach().float().cpu())
                            per_layer_acc[L]["v_vecs_h"][sink_idx].append(v_sink.detach().float().cpu())
                            per_layer_acc[L]["out_vecs"][sink_idx].append(out_sink.detach().float().cpu())

                    else:
                        hm = _pick_head_with_caches(model, attns, L, args.head)
                        per_layer_maps[L].append(hm[:min_len, :min_len])

        finally:
            for h in handles:
                try:
                    h.remove()
                except Exception:
                    pass
        
        if args.print_mode == "qkv":
            stats_by_idx = {int(s): [] for s in sink_idxs_local}
            for L in sorted(per_layer_acc.keys()):
                acc = per_layer_acc[L]

                for sink_idx in sink_idxs_local:
                    sink_idx = int(sink_idx)
                    k_mu, k_var = _reduce_headwise(acc["k_norm_h"][sink_idx])
                    v_mu, v_var = _reduce_headwise(acc["v_norm_h"][sink_idx])
                    cos_mu, cos_var = _reduce_headwise(acc["cos_h"][sink_idx])
                    sink_mu, sink_var = _reduce_headwise(acc["sink_attn_h"][sink_idx])

                    out_list = acc["out_norm"][sink_idx]
                    out_mu = float(np.mean(out_list))
                    out_var = float(np.var(out_list))

                    aout_list = acc["attn_out_norm"][sink_idx]
                    aout_mu = float(np.mean(aout_list))
                    aout_var = float(np.var(aout_list))

                    hid_list = acc["hid_out_norm"][sink_idx]
                    hid_list_clean = [x for x in hid_list if not math.isnan(x)]
                    hid_mu = float(np.mean(hid_list_clean)) if hid_list_clean else float("nan")
                    hid_var = float(np.var(hid_list_clean)) if hid_list_clean else 0.0

                    k_spread_mu, k_spread_var = _headwise_cloud_radius_mu_var(acc["k_vecs_h"][sink_idx])
                    v_spread_mu, v_spread_var = _headwise_cloud_radius_mu_var(acc["v_vecs_h"][sink_idx])
                    o_spread = _cloud_radius(torch.stack(acc["out_vecs"][sink_idx], dim=0))

                    stats_by_idx[sink_idx].append({
                        "k_norm": k_mu,
                        "k_norm_var": k_var,
                        "v_norm": v_mu,
                        "v_norm_var": v_var,
                        "cos": cos_mu,
                        "cos_var": cos_var,
                        "sink_attn": sink_mu,
                        "sink_attn_var": sink_var,
                        "out_norm": out_mu,
                        "out_norm_var": out_var,
                        "attn_out_norm": aout_mu,
                        "attn_out_norm_var": aout_var,
                        "hid_out_norm": hid_mu,
                        "hid_out_norm_var": hid_var,
                        "layer": L, 
                        "head": args.head,
                        "target_q": target_q,
                        "k_spread": k_spread_mu,
                        "k_spread_var": k_spread_var,
                        "v_spread": v_spread_mu,
                        "v_spread_var": v_spread_var,
                        "out_spread": o_spread,
                    })
            return stats_by_idx, scan_maps, scan_titles

        else:
            for L in sorted(per_layer_maps.keys()):
                if per_layer_maps[L]:
                    head_attn = np.mean(np.stack(per_layer_maps[L], axis=0), axis=0)
                    scan_maps.append(head_attn)
                    # DEBUG
                    src = "CACHE" if (hasattr(model, "_lower_attn_cache") and L in model._lower_attn_cache) else "ATTNS"
                    scan_titles.append(f"Layer {L} Head {args.head} [{src}]")
            return [], scan_maps, scan_titles

    lower_attn_handles = []
    if args.lower_attn:
        if args.only_stop_layer is not None:
            target_layers = [int(args.only_stop_layer)]
        else:
            target_layers = list(range(num_layers))
        if target_layers:
            print(f"[lower_attn] target_layers: {target_layers}")
            lower_attn_handles = _install_lower_attn_hooks(
                model, layers=target_layers, factor=args.lower_factor, sink_k_idx=int(args.sink_idx[0]),
                only_return_sink_value=args.only_return_sink_value
            )

    scan_maps, scan_titles = [], []

    if args.decompose_mlp_in:
        L = int(args.layer)
        tok_ablate = 0
        tok_ref = 8
        scan_layers = list(range(L + 1, model.config.num_hidden_layers))

        def _orth_unit(u):
            u = u.to(dtype=torch.float32)
            return F.normalize(u, dim=0)

        def _orth_basis(Q):
            Q = Q.to(dtype=torch.float32)
            Qb, _R = torch.linalg.qr(Q, mode="reduced")
            col_norm = Qb.norm(dim=0)
            keep = (col_norm > 1e-6).nonzero(as_tuple=False).view(-1)
            if int(keep.numel()) == 0:
                return None
            return Qb[:, keep].contiguous()

        def _make_tok0_subspace_ablation_mlp_prehook(Q_basis, tok_ablate=0):
            assert Q_basis is not None
            Qb = Q_basis.to(dtype=torch.float32).contiguous()

            def _prehook(_module, args):
                x = args[0]
                x2 = x.clone()
                v = x2[:, tok_ablate, :].to(dtype=torch.float32) # [B, D]
                Qd = Qb.to(device=v.device, dtype=torch.float32) # [D, r]
                coeff = v @ Qd # [B, r]
                proj = coeff @ Qd.T # [B, D]
                v_new = v - proj
                x2[:, tok_ablate, :] = v_new.to(dtype=x2.dtype)
                return (x2,)

            return _prehook

        def _make_tok0_ablation_preln_prehook(
            Ue_basis,
            tok_ablate=0,
        ):
            assert Ue_basis is not None and Ue_basis.ndim == 2
            Ue = Ue_basis.to(dtype=torch.float32).contiguous()

            def _prehook(_module, args):
                s = args[0]
                s2 = s.clone()
                v = s2[:, tok_ablate, :].to(dtype=torch.float32)

                U = Ue.to(device=v.device, dtype=torch.float32)

                coeff = v @ U
                proj = coeff @ U.T

                v_new = v - proj
                s2[:, tok_ablate, :] = v_new.to(dtype=s2.dtype)
                return (s2,)

            return _prehook

        def _sample_random_subspace_orth_to(Q_ref, D, r):
            assert Q_ref is not None and Q_ref.ndim == 2
            Q_ref = Q_ref.to(dtype=torch.float32).cpu()
            for t in range(10):
                g = torch.Generator(device="cpu")
                g.manual_seed(19 + 997 * t)
                A = torch.randn((D, r), generator=g, dtype=torch.float32, device="cpu")
                A = A - Q_ref @ (Q_ref.T @ A)
                Qr = _orth_basis(A)
                if Qr is not None and int(Qr.size(1)) == int(r):
                    return Qr
            return None

        def _run_tok0_subspace_ablation(Q_basis=None):
            h = None
            mlp = model.model.layers[L].mlp
            try:
                if Q_basis is not None:
                    h = mlp.register_forward_pre_hook(
                        _make_tok0_subspace_ablation_mlp_prehook(
                            Q_basis,
                            tok_ablate=0
                        )
                    )
                data = _collect_mlp_internals_for_layer(model, L, [tok_ablate, tok_ref], tokenized)
                Z0 = data["Z"][tok_ablate]
                Z8 = data["Z"][tok_ref]

                attn_stats = _scan_sink_attention_only(model, tokenized, scan_layers)

                return {
                    "Z0": Z0,
                    "Z8": Z8,
                    "attn_stats": attn_stats,
                }
            
            finally:
                if h is not None:
                    h.remove()

        mlp_data = _collect_mlp_internals_for_layer(model, L, [tok_ablate, tok_ref], tokenized)
        Z0 = mlp_data["Z"][tok_ablate]

        z_idx, z_stats = _topk_energy_dims(Z0, k=3, min_median_mass=0.55)
        if not z_idx:
            raise ValueError(f"No consistent top-k energy dimensions found.")

        X0 = mlp_data["X"][tok_ablate]
        Xb = mlp_data["X"][tok_ref]
        mu_b = Xb.mean(dim=0)

        lambdas_list = []
        proj_p0_list = []
        proj_pb_list = []
        labels = []
        v1_list = []
        v1_dim_list = []

        def _eff_rank_from_eigs(eigs):
            x = torch.as_tensor(eigs, dtype=torch.float32)
            x = torch.clamp(x, min=0.0)
            s = torch.sum(x).clamp_min(EPS)
            p = x / s
            H = -(p * torch.log(p.clamp_min(EPS))).sum()
            return float(torch.exp(H).item())

        def _gram_diagnostics(vs, names):
            V = torch.stack([v.detach().to(dtype=torch.float32) for v in vs], dim=1)
            V = F.normalize(V, dim=0)
            Gm = (V.T @ V).cpu()

            C = Gm.numpy()
            print(f"[Gram] pairwise cosine matrix (k={C.shape[0]})")
            hdr = " " * 14 + " ".join([f"{n:>10s}" for n in names])
            print(hdr)
            for i, n in enumerate(names):
                row = " ".join([f"{C[i, j]:>10.3f}" for j in range(C.shape[1])])
                print(f"[Gram] {n:>10s} {row}")

            eigs = torch.linalg.eigvalsh(Gm).flip(0)
            s = eigs.sum().clamp_min(EPS)
            frac = (eigs / s)
            cum = torch.cumsum(frac, dim=0)

            eff_rank = _eff_rank_from_eigs(eigs)
            pr = float((s * s / torch.sum(eigs * eigs).clamp_min(EPS)).item())

            eigs_list = [float(x) for x in eigs.tolist()]
            frac_list = [float(x) for x in frac.tolist()]
            cum_list = [float(x) for x in cum.tolist()]
            print(f"[Gram] eigvals: {eigs_list}")
            print(f"[Gram] energy frac: {[round(x, 4) for x in frac_list]}")
            print(f"[Gram] cum frac: {[round(x, 4) for x in cum_list]}")
            print(f"[Gram] eff_rank(entropy): {eff_rank:.3f} | eff_rank(participation): {pr:.3f}")

        for j in z_idx:
            G = _collect_mlp_in_gradients_for_single_zdim(
                model,
                L,
                tok_ablate,
                tokenized,
                j,
            )

            Gm = G.to(dtype=torch.float32)
            _, S, Vh = torch.linalg.svd(Gm, full_matrices=False)
            lam = (S.pow(2) / float(Gm.size(0))).detach().cpu().numpy()
            lam = np.sort(lam)[::-1]

            v1 = Vh[0].detach().cpu()
            v1_list.append(v1)
            v1_dim_list.append(int(j))

            p0 = ((X0 - mu_b) @ v1).numpy()
            pb = ((Xb - mu_b) @ v1).numpy()


            lambdas_list.append(lam)
            proj_p0_list.append(p0)
            proj_pb_list.append(pb)
            labels.append(f"zdim={int(j)} | f=z[{int(j)}]^2")

        out_path = os.path.join(args.outdir, f"mlp_in_eig_L{L}_tok{tok_ablate}.png")
        title = f"Active subspace spectrum | L={L} tok={tok_ablate} | f=z[idx]^2 | z_idx={z_idx}"
        _plot_grad_second_moment_spectrum_stacked(lambdas_list, labels, out_path, title)

        out_path_proj = os.path.join(args.outdir, f"mlp_in_eig_proj_L{L}_tok{tok_ablate}.png")
        title_proj = (
            f"Projection onto top v | L={L} tok={tok_ablate} \n"
            f"p = v^T (x - mu_b)"
        )
        _plot_projection_histogram_stacked(proj_p0_list, proj_pb_list, labels, out_path_proj, title_proj, bins=60)

        v_names = [f"z{int(j)}" for j in z_idx]
        print()
        print(f"[decompose_mlp_in] L={L} tok={tok_ablate} z_idx={z_idx}")
        _gram_diagnostics(v1_list, v_names)
        print()

        torch.manual_seed(19)
        np.random.seed(19)
        random.seed(19)

        Dm = int(X0.size(1))
        Vmat = torch.stack([_orth_unit(v) for v in v1_list], dim=1)
        Q_joint = _orth_basis(Vmat.cpu())
        r = int(Q_joint.size(1))
        Q_rand_orth = _sample_random_subspace_orth_to(Q_joint, Dm, r)

        ln = model.model.layers[L].post_attention_layernorm
        gamma = ln.weight.detach().float().cpu()
        gamma_safe = gamma.sign() * gamma.abs().clamp_min(1e-6)
        
        GammaQ = (Q_joint * gamma_safe[:, None]).contiguous()
        Ue_S = _orth_basis(GammaQ)
        
        run_base = _run_tok0_subspace_ablation(Q_basis=None)
        run_joint = _run_tok0_subspace_ablation(Q_basis=Q_joint)
        run_rand_orth = _run_tok0_subspace_ablation(Q_basis=Q_rand_orth)

        def _run_tok0_preln_ablation(do_ablate):
            h = None
            ln2 = model.model.layers[L].post_attention_layernorm
            try:
                if do_ablate:
                    prehook = _make_tok0_ablation_preln_prehook(
                        Ue_S,
                        tok_ablate,
                    )
                    h = ln2.register_forward_pre_hook(prehook)

                data = _collect_mlp_internals_for_layer(model, L, [tok_ablate, tok_ref], tokenized)
                X0 = data["X"][tok_ablate]
                X8 = data["X"][tok_ref]
                S0 = data["LN_in"][tok_ablate]
                S8 = data["LN_in"][tok_ref]
                attn_stats = _scan_sink_attention_only(model, tokenized, scan_layers)
                return {
                    "X0": X0,
                    "X8": X8,
                    "S0": S0,
                    "S8": S8,
                    "attn_stats": attn_stats,
                }
            finally:
                if h is not None:
                    h.remove()

        run_pre_base = _run_tok0_preln_ablation(do_ablate=False)
        run_pre_joint = _run_tok0_preln_ablation(do_ablate=True)
        S0_base = run_pre_base["S0"].to(dtype=torch.float32)
        S8_base = run_pre_base["S8"].to(dtype=torch.float32)
        Ue = Ue_S.to(dtype=torch.float32, device=S0_base.device)

        C0 = (S0_base @ Ue).detach().cpu().numpy()
        C8 = (S8_base @ Ue).detach().cpu().numpy()

        r_eff = int(C0.shape[1])
        p0_list = [C0[:, i] for i in range(r_eff)]
        p8_list = [C8[:, i] for i in range(r_eff)]
        labels = [f"coord_{i}" for i in range(r_eff)]

        out_path_proj_pre = os.path.join(args.outdir, f"preln_GammaQ_coords_L{L}.png")
        title = f"Coordinates onto gamma-scaled pullback subspace in S-space | L={L}\n"
        _plot_projection_histogram_stacked(
            p0_list=p0_list,
            pb_list=p8_list,
            labels=labels,
            out_path=out_path_proj_pre,
            title=title,
            bins=60,
        )

        Z0_base, Z8_base = run_base["Z0"], run_base["Z8"]
        Z0_joint = run_joint["Z0"]
        Z0_rand_orth = run_rand_orth["Z0"]

        out_path_zstack = os.path.join(args.outdir, f"mlp_in_ablate_Qproj_zstack_L{L}_tok{tok_ablate}.png")
        _plot_z_topk_energy_stacks(
            Z_list=[Z0_base, Z0_joint, Z0_rand_orth, Z8_base],
            tok_labels=[
                "tok0 (base)", "tok0 (-span(Q))", "tok0 (-span(rand⊥))", "tok8 (base)",
            ],
            topk=24,
            out_path=out_path_zstack,
            title=(
                f"Z: norm + top-k energy segments | L={L} z_idx={z_idx}"
            ),
        )

        X0_pre_base = run_pre_base["X0"]
        X0_pre_joint = run_pre_joint["X0"]

        def _coords_uncentered(X):
            Xf = X.to(dtype=torch.float32)
            Qd = Q_joint.to(dtype=torch.float32, device=X.device)
            C = Xf @ Qd # [N, r]
            return C.detach().cpu().numpy()

        C_before = _coords_uncentered(X0_pre_base)
        C_after_joint = _coords_uncentered(X0_pre_joint)

        r_eff = int(C_before.shape[1])
        proj_before_list = [C_before[:, i] for i in range(r_eff)]
        proj_after_joint_list = [C_after_joint[:, i] for i in range(r_eff)]
        proj_labels = [f"coord_{i} = X0·Q[:,{i}]" for i in range(r_eff)]

        out_path_proj_pre = os.path.join(args.outdir, f"preln_ablate_S0_target_projQ_L{L}.png")
        _plot_projection_histogram_before_after_stacked(
            p_before_list=proj_before_list,
            p_after_list=proj_after_joint_list,
            labels=proj_labels,
            out_path=out_path_proj_pre,
            title=f"Projection onto sink subspace in MLP space | S0 ablation @ L={L} tok={tok_ablate}",
            bins=60,
        )

        stats_base = run_base["attn_stats"]
        stats_joint = run_joint["attn_stats"]
        stats_rand_orth = run_rand_orth["attn_stats"]

        stats_pre_joint = run_pre_joint["attn_stats"]

        series = [
            ("baseline", sorted(stats_base, key=lambda x: x["layer"])),
            ("X0 (-span(X subspace))", sorted(stats_joint, key=lambda x: x["layer"])),
            ("X0 (-span(X rand⊥))", sorted(stats_rand_orth, key=lambda x: x["layer"])),
            ("S0 (-span(S subspace))", sorted(stats_pre_joint, key=lambda x: x["layer"])),
        ]
        
        out_path_sink = f"mlp_in_ablate_Qproj_attnL{L}_tok{tok_ablate}.png"
        _plot_progression_multi(
            series,
            args.outdir,
            key="sink_attn",
            ylabel=f"Attn(Q -> K[0]) (var across heads)",
            title=f"Sink attention after ablating direction @ L={L}",
            fname=out_path_sink,
            mode="prob",
        )

        decomp = _collect_residual_decomp_to_layer(
            model,
            L,
            tok_idxs=[tok_ablate, tok_ref],
            tokenized=tokenized,
        )
        labels_map = decomp["labels"]
        data_map = decomp["data"]

        comp_keys = []
        comp_names = []
        comp_keys.append("embed")
        comp_names.append(labels_map["embed"])
        for i in range(0, L):
            comp_keys.append(f"attn_{i}")
            comp_names.append(labels_map[f"attn_{i}"])
            comp_keys.append(f"mlp_{i}")
            comp_names.append(labels_map[f"mlp_{i}"])
        comp_keys.append(f"attn_{L}")
        comp_names.append(labels_map[f"attn_{L}"])

        Ue_cpu = Ue_S.detach().to(dtype=torch.float32, device="cpu").contiguous()

        def _shares_for_token(t):
            coords = []
            for k in comp_keys:
                X = data_map[k].get(int(t), None)
                assert X is not None
                X = X.to(dtype=torch.float32, device="cpu")
                coords.append(X @ Ue_cpu)
            Ctot = torch.zeros_like(coords[0])
            for Cc in coords:
                Ctot += Cc
            denom = (Ctot.pow(2).sum(dim=1)).clamp_min(EPS)

            shares = []
            for Cc in coords:
                num = (Cc * Ctot).sum(dim=1)
                shares.append(num / denom)

            S = torch.stack(shares, dim=1)
            mu = S.mean(dim=0)
            sd = S.std(dim=0, unbiased=False)
            return mu, sd, S

        share0_mu, share0_sd, S0 = _shares_for_token(tok_ablate)
        share8_mu, share8_sd, S8 = _shares_for_token(tok_ref)
        delta_mu = share0_mu - share8_mu
        delta_sd = (S0 - S8).std(dim=0, unbiased=False)

        out_path_shares = os.path.join(args.outdir, f"preln_GammaQ_shares_L{L}.png")
        _plot_pullback_contrib_two_panel(
            comp_names,
            share0_mu.numpy(),
            share0_sd.numpy(),
            delta_mu.numpy(),
            delta_sd.numpy(),
            out_path_shares,
            title=f"Attribution of S0 special projection back in residual stream"
        )

        return

    if args.ablate_mlp_out:
        L = int(args.layer)
        scan_layers = list(range(L + 1, num_layers))
        
        vec_idx = None
        if args.ablate_mlp_out == "direction":
            mlp_data = _collect_mlp_internals_for_layer(model, L, [0], tokenized)
            Z0 = mlp_data["Z"][0]
            vec_idx, _zst = _topk_energy_dims(
                Z0, k=3, min_median_mass=0.55
            )

        Q = None
        if args.ablate_mlp_out == "direction":
            Q = _compute_Wd_subspace(model, L, vec_idx)
        
        stats_before = _scan_sink_attention_only(model, tokenized, scan_layers)
        ablate_handles = _install_mlp_out_ablation_hook(
            model, 
            L, 
            args.ablate_mlp_out, 
            vec_idx, 
            tok_ablate=0, 
            tok_ref=8
        )
        try:
            stats_after = _scan_sink_attention_only(model, tokenized, scan_layers)
        finally:
            for h in ablate_handles:
                h.remove()

        stats_local = []
        
        if Q is not None:
            for L2 in scan_layers:
                local_handles = _install_local_input_subspace_ablation_hook(
                    model,
                    layer_idx=L2,
                    Q=Q,
                    tok_ablate=0,
                )
                try:
                    stats = _scan_sink_attention_only(model, tokenized, [L2])
                    stats_local.extend(stats)
                finally:
                    for h in local_handles:
                        h.remove()

        before = sorted(stats_before, key=lambda x: x["layer"])
        after = sorted(stats_after, key=lambda x: x["layer"])
        local = sorted(stats_local, key=lambda x: x["layer"])
        series = [("baseline", before), ("mlp_out_ablated", after), ("layer_input_ablated", local)]

        tag = f"ablate_{args.ablate_mlp_out}_L{L}_token_0"
        if args.ablate_mlp_out == "direction" and args.vec_idx:
            tag += "_vec" + "_".join(map(str, args.vec_idx))

        _plot_progression_multi(
            series, args.outdir, key="sink_attn", ylabel=f"Attn(Q[q>=4] -> K[0]) (var across heads)",
            title=f"Attention score before/after ablation={args.ablate_mlp_out} | L={L} | token=0",
            fname=f"ablate_mlp_out_{tag}_L{L}.png", 
            mode="prob",
        )
        return

    if args.scan:
        # perturbed pass
        scan_layers = list(range(0, num_layers, args.scan_interval))
        scan_stats_by_sink, scan_maps, scan_titles = _run_scan_pass(scan_layers, rope_overrides, sink_idxs)

        if args.print_mode == "qkv":
            for s in scan_stats_by_sink:
                scan_stats_by_sink[s] = sorted(scan_stats_by_sink[s], key=lambda x: x["layer"])
            q_label = f"Q[{args.target_idx}]" if args.target_idx is not None else "Q[last]"

            series = [(f"sink={int(s)}", scan_stats_by_sink[int(s)]) for s in sorted(scan_stats_by_sink.keys())]

            _plot_progression_multi(
                series, args.outdir, key="k_norm", ylabel=f"||K|| (var across heads)",
                title=f"K-norm progression", fname="scan_knorm.png",
            )
            _plot_progression_multi(
                series, args.outdir, key="v_norm", ylabel=f"||V|| (var across heads)",
                title=f"V-norm progression", fname="scan_vnorm.png",
            )
            _plot_progression_multi(
                series, args.outdir, key="cos", ylabel=f"cos(Q[q>=4], K) (var across heads)",
                title=f"Cosine to K across layers", fname="scan_cosine.png",
                mode="cos"
            )
            _plot_progression_multi(
                series, args.outdir, key="sink_attn", ylabel=f"Attn(Q[q>=4] -> K) (var across heads)",
                title=f"Mean attention score across layers", fname="scan_sink_attn_mean.png",
                mode="prob",
            )
            _plot_progression_multi(
                series, args.outdir, key="out_norm", ylabel=f"log ||MLP_out|| (var across samples)",
                title=f"MLP output activation norm progression", fname="scan_mlp_out_norm.png",
                mode="res",
            )
            _plot_progression_multi_interleaved_block_norms(
                series,
                args.outdir,
                title=f"Attn_out + MLP_out Norm",
                fname="scan_block_norms_attn_mlp.png",
            )
            _plot_progression_multi(
                series, args.outdir, key="k_spread", ylabel=f"spread(K) (var across heads)",
                title=f"K spread progression", fname="scan_k_spread.png",
                mode="spread",
            )
            _plot_progression_multi(
                series, args.outdir, key="v_spread", ylabel=f"spread(V) (var across heads)",
                title=f"V spread progression", fname="scan_v_spread.png",
                mode="spread",
            )
            _plot_progression_multi(
                series, args.outdir, key="out_spread", ylabel=f"spread(MLP_out) (var across heads)",
                title=f"MLP_out spread progression", fname="scan_mlp_out_spread.png",
                mode="spread",
            )
        
        elif args.print_mode == "heatmap" and len(scan_maps) > 0:
            grid_title = "Attention heatmaps"
            if rope_overrides:
                spec = ",".join(f"{ti}->{rp}" for ti, rp in rope_overrides)
                grid_title += f" - rope({spec})"
            if args.mask:
                grid_title += f" - mask({args.mask})"
            if args.random_init:
                grid_title += " - [random init]"
            if args.lower_attn:
                segment = "lower_attn"
                if args.only_stop_layer is not None:
                    segment += f" only_stop[{args.only_stop_layer}]"
                grid_title += f" - {segment} (x{args.lower_factor})"

            _plot_heatmap_grid(
                scan_maps, scan_titles, os.path.join(args.outdir, "scan_heatmaps.png"), rows=4,
                suffix="", suptitle=grid_title,
            )
            
    else:
        if args.find_key_subspace:
            target_layer = int(args.layer)
            store = {}
            handles = _capture_qkv_multi(
                model, [target_layer], store,
                # capture_attn_out=args.find_key_subspace,
                # capture_mlp_out=args.find_key_subspace
            )
            raw_cache = {}
            handles += _register_block_raw_captures(model, target_layer, raw_cache)
            VAR = "K"
            try:
                x_tok0, x_tok1, x_tok8, x_tokq = [], [], [], []
                cos0, cos1, cos8 = [], [], []
                r_tok0, r_tok1, r_tok8 = [], [], []
                for input_ids, base_pos in tqdm(tokenized, desc=f"Collecting k for PCA", position=0, leave=False):
                    _ = prefill(model, input_ids, base_pos)
                    qkv = store.get(target_layer, None)
                    if not qkv:
                        continue
                    Q = qkv["q"]
                    X = qkv["k"]
                    H = qkv["residual"]
                    assert X.shape[2] >= 9, "There must be at least 8 tokens in each sequence"
                    x0 = X[0, args.head, 0]
                    x1 = X[0, args.head, 1]
                    x8 = X[0, args.head, 8]
                    xq = Q[0, args.head, target_q]
                    x_tok0.append(x0.clone())
                    x_tok1.append(x1.clone())
                    x_tok8.append(x8.clone())
                    x_tokq.append(xq.clone())

                    # Gather residuals
                    assert H.shape[1] >= 9, "There must be at least 8 tokens in each sequence for residuals"
                    r_tok0.append(H[0, 0].clone()); r_tok1.append(H[0, 1].clone()); r_tok8.append(H[0, 8].clone())
                    # Gather cosines
                    for ks, bucket in [(0, cos0), (1, cos1), (8, cos8)]:
                        series, _ = compute_cosine_series(
                            Q, X, args.head, k_sink_idx=ks, q_positions=[target_q]
                        )
                        bucket.append(series[0][1])
            finally:
                for h in handles:
                    try: h.remove()
                    except Exception: pass
            
            assert len(x_tok0) == len(x_tok1) == len(x_tok8) > 0, f"No {VAR} vectors found"
            X0 = torch.stack(x_tok0, dim=0); X1 = torch.stack(x_tok1, dim=0); X8 = torch.stack(x_tok8, dim=0)
            XQ = torch.stack(x_tokq, dim=0)

            min_len = min(t.shape[1] for t in raw_cache["raw_L"])
            X_raw = torch.stack([t[:, :min_len] for t in raw_cache["raw_L"]], dim=0)[:, 0]
            assert X_raw.shape[1] >= 9, "There must be at least 8 tokens in each sequence"
            
            R0 = torch.stack(r_tok0, dim=0); R1 = torch.stack(r_tok1, dim=0); R8 = torch.stack(r_tok8, dim=0)

            k = int(args.pca_topk)

            UQ, SQ, VhQ, varQ, Q_total_var = _pca_from_rows(XQ, k)

            # centered cosine scores
            XQ_c = XQ - XQ.mean(dim=0, keepdim=True)
            X0_c = X0 - X0.mean(dim=0, keepdim=True)
            X1_c = X1 - X1.mean(dim=0, keepdim=True)
            X8_c = X8 - X8.mean(dim=0, keepdim=True)
            cos_c0 = F.cosine_similarity(XQ_c, X0_c, dim=1).detach().cpu().numpy()
            cos_c1 = F.cosine_similarity(XQ_c, X1_c, dim=1).detach().cpu().numpy()
            cos_c8 = F.cosine_similarity(XQ_c, X8_c, dim=1).detach().cpu().numpy()

            # frac of energy along dim
            frac_q_mu0 = _mean_dir_decomposition(XQ, X0, VhQ, "k0", k)
            frac_q_mu1 = _mean_dir_decomposition(XQ, X1, VhQ, "k1", k)
            frac_q_mu8 = _mean_dir_decomposition(XQ, X8, VhQ, "k8", k)

            metrics = [
                ("spread_radius", [_cloud_radius(X0), _cloud_radius(X1), _cloud_radius(X8)], "sci"),
                ("mean_norm", [_mean_vec_norm(X0), _mean_vec_norm(X1), _mean_vec_norm(X8)], "sci"),
                ("cos(Q, K)", [_mean_or_zero(cos0), _mean_or_zero(cos1), _mean_or_zero(cos8)], "float"),
                ("cos_centered(Q, K)", [float(np.mean(cos_c0)), float(np.mean(cos_c1)), float(np.mean(cos_c8))], "float"),
                (f"frac_Q_along_mean_K", [frac_q_mu0, frac_q_mu1, frac_q_mu8], "float"),
            ]
            col_names = ["tok0", "tok1", "tok8"]
            title = f"[K metrics] layer={target_layer} head={args.head} target_q={target_q}"
            _print_metrics_table(metrics, col_names, title=title)

            # visualize Q in bias direction
            bias_sets = [
                (_bias_3d_projection(XQ, X0.mean(dim=0), topk=2), "Q energy along dimensions of K0"),
                (_bias_3d_projection(XQ, X1.mean(dim=0), topk=2), "Q energy along dimensions of K1"),
                (_bias_3d_projection(XQ, X8.mean(dim=0), topk=2), "Q energy along dimensions of K8"),
            ]
            _plot_bias_energy_3d(
                bias_sets,
                os.path.join(args.outdir, f"pca_q_bias_energy_L{target_layer}_H{args.head}.png"),
                x_label="K bias",
            )

        L = int(args.layer)
        Lm1 = max(0, L - 1)
        tok_idxs = [0, 1, 8]

        if args.find_mlp_subspace:
            mlp_sections = set(args.mlp) if args.mlp is not None else {"z", "g", "g-row", "g-sign", "u", "residual"}

            mlp_data = _collect_mlp_internals_for_layer(model, L, tok_idxs, tokenized)
            assert 0 in mlp_data["Y"]

            # fetch down projection column vectors
            mlp = model.model.layers[L].mlp
            Wd = mlp.down_proj.weight.detach().to(dtype=torch.float32).cpu()
            Wg = mlp.gate_proj.weight.detach().to(dtype=torch.float32).cpu()
            Wu = mlp.up_proj.weight.detach().to(dtype=torch.float32).cpu()

            gamma = model.model.layers[L].post_attention_layernorm.weight.detach().to(dtype=torch.float32).cpu()
            gamma_neg_count = int((gamma < 0).sum().item())
            gamma_neg_top_idx, gamma_neg_top_vals = _vec_neg_topk(gamma, k=gamma_neg_count)
            
            _g_abs = gamma.abs()
            gamma_topk_idx = torch.topk(_g_abs, k=2).indices.detach().cpu().tolist()
            gamma_top_idx = gamma_topk_idx[0]
            gamma_top_idx_2 = gamma_topk_idx[1]

            k = 3
            k_fracs = (0.25, 0.75, 0.99)

            col_names = ["tok0", "tok1", "tok8"]

            Z0 = mlp_data["Z"][0]; Z1 = mlp_data["Z"][1]; Z8 = mlp_data["Z"][8] 
            G0 = mlp_data["G"][0]; G1 = mlp_data["G"][1]; G8 = mlp_data["G"][8]
            U0 = mlp_data["U"][0]; U1 = mlp_data["U"][1]; U8 = mlp_data["U"][8]
            A0 = mlp_data["A"][0]; A1 = mlp_data["A"][1]; A8 = mlp_data["A"][8]
            X0 = mlp_data["X"][0]; X1 = mlp_data["X"][1]; X8 = mlp_data["X"][8]

            S0 = mlp_data["LN_in"][0].float()
            S1 = mlp_data["LN_in"][1].float()
            S8 = mlp_data["LN_in"][8].float()

            S0_rms = S0 / _rms(S0, dim=1, keepdim=True)
            S1_rms = S1 / _rms(S1, dim=1, keepdim=True)
            S8_rms = S8 / _rms(S8, dim=1, keepdim=True)

            # sanity checks
            diff0 = Z0 - A0 * U0
            z0_rel_l2 = float((
                diff0.norm(dim=1) / Z0.norm(dim=1).clamp_min(EPS)
            ).mean().item())
            print(f"[Sanity check] reconstruction mean_rel_l2={z0_rel_l2:.4e}")

            def _print_mlp_z_section():
                S_act0 = _topk_activated_set(Z0, k) # should be the same as S_proj
                S_act1 = _topk_activated_set(Z1, k)
                S_act8 = _topk_activated_set(Z8, k)

                z_norm_vals = [
                    _vec_norm_mu_sd_str(Z0),
                    _vec_norm_mu_sd_str(Z1),
                    _vec_norm_mu_sd_str(Z8),
                ]
                z_kfrac_vals = [
                    _k_for_energy_frac_str(Z0, k_fracs),
                    _k_for_energy_frac_str(Z1, k_fracs),
                    _k_for_energy_frac_str(Z8, k_fracs),
                ]
                z_topk_idx_vals = [
                    _print_list(map(str, _topk_energy_dims(Z0, k=k)[0])),
                    _print_list(map(str, _topk_energy_dims(Z1, k=k)[0])),
                    _print_list(map(str, _topk_energy_dims(Z8, k=k)[0])),
                ]

                z0_topk_act_idx = _topk_energy_dims(Z0, k=k)[0]

                w_ref = F.normalize(Wd[:, z0_topk_act_idx[0]], dim=0)
                wdown_cos_to_top1 = []
                for i in z0_topk_act_idx:
                    wi = F.normalize(Wd[:, i], dim=0)
                    wdown_cos_to_top1.append(float(torch.dot(wi, w_ref).item()))
                wdown_cos_to_top1_vals = [
                    _print_list(f"{v:.2f}" for v in wdown_cos_to_top1),
                    None,
                    None,
                ]

                colnorm_vals = [
                    _mean_topk_column_norm(Wd, S_act0),
                    _mean_topk_column_norm(Wd, S_act1),
                    _mean_topk_column_norm(Wd, S_act8),
                ]

                metrics_z = [
                    ("z_norm", z_norm_vals, "sci"),
                    ("z_frac_energy [.25/.75/.99]", z_kfrac_vals, ""),
                    (f"z_topk_act_idx k={k}", z_topk_idx_vals, ""),
                    (f"W_down_cos_to_top1_aligned_vec k={k}", wdown_cos_to_top1_vals, ""),
                    (f"W_down_topk_act_norm k={k}", colnorm_vals, "float"),
                ]
                print()
                _print_metrics_table(metrics_z, col_names, title=f"[MLP subspace: Z/W_d] layer={L}")

                out_path = os.path.join(args.outdir, f"MLP_Z_topk_energy_stacks_L{L}.png")
                _plot_z_topk_energy_stacks(
                    Z_list=[Z0, Z1, Z8],
                    tok_labels=["tok0", "tok1", "tok8"],
                    topk=24,
                    out_path=out_path,
                    title=f"Z: norm + top-k energy segments per token | L={L}"
                )
            
            def _print_mlp_g_section():
                g_entropy_vals = [
                    _mean_activation_entropy(G0),
                    _mean_activation_entropy(G1),
                    _mean_activation_entropy(G8),
                ]
                a_entropy_vals = [
                    _mean_activation_entropy(A0),
                    _mean_activation_entropy(A1),
                    _mean_activation_entropy(A8),
                ]
                g_pos_ratio_vals = [
                    _pos_mu_sd_str(G0),
                    _pos_mu_sd_str(G1),
                    _pos_mu_sd_str(G8),
                ]
                a_norm_vals = [
                    _vec_norm_mu_sd_str(A0),
                    _vec_norm_mu_sd_str(A1),
                    _vec_norm_mu_sd_str(A8)
                ]
                a_kfrac_vals = [
                    _k_for_energy_frac_str(A0, (0.25, 0.50, 0.7)),
                    _k_for_energy_frac_str(A1, (0.25, 0.50, 0.7)),
                    _k_for_energy_frac_str(A8, (0.25, 0.50, 0.7)),
                ]
                g_top_abs_vals = [
                    _topk_vals_mu_sd_str(G0, k=3, mode="abs"),
                    _topk_vals_mu_sd_str(G1, k=3, mode="abs"),
                    _topk_vals_mu_sd_str(G8, k=3, mode="abs"),
                ]
                k_a = 5
                a_topk_idx0 = _topk_energy_dims(A0, k=k_a)[0]
                a_topk_idx1 = _topk_energy_dims(A1, k=k_a)[0]
                a_topk_idx8 = _topk_energy_dims(A8, k=k_a)[0]

                g_top_pos_vals = [
                    _topk_vals_mu_sd_str(G0, k=3, mode="pos"),
                    _topk_vals_mu_sd_str(G1, k=3, mode="pos"),
                    _topk_vals_mu_sd_str(G8, k=3, mode="pos"),
                ]
                a_top_pos_vals = [
                    _topk_vals_mu_sd_str(A0, k=3, mode="pos"),
                    _topk_vals_mu_sd_str(A1, k=3, mode="pos"),
                    _topk_vals_mu_sd_str(A8, k=3, mode="pos"),
                ]

                metrics_ga = [
                    ("g_entropy", g_entropy_vals, "float"),
                    ("g_pos/all", g_pos_ratio_vals, ""),
                    ("g_max_vals (abs)", g_top_abs_vals, ""),
                    ("g_max_vals (pos)", g_top_pos_vals, ""),
                    ("a_max_vals (pos)", a_top_pos_vals, ""),
                    ("a_entropy", a_entropy_vals, "float"),
                    ("a_norm", a_norm_vals, "sci"),
                    (f"a_topk_act_idx k={k_a}", [
                        _print_list(map(str, a_topk_idx0)),
                        _print_list(map(str, a_topk_idx1)),
                        _print_list(map(str, a_topk_idx8)),
                    ], ""),
                    # (f"a_frac_energy [.25/.5/.99]", a_kfrac_vals, ""),
                    (f"a_explained_energy@top{k}_idx", [
                        _fracmass_on_set(A0, set(a_topk_idx0)),
                        _fracmass_on_set(A1, set(a_topk_idx1)),
                        _fracmass_on_set(A8, set(a_topk_idx8)),
                    ], "float")
                ]

                print()
                _print_metrics_table(metrics_ga, col_names, title=f"[MLP subspace: G/A] layer={L}")

            def _print_mlp_u_section():
                u_norm_vals = [
                    float(U0.norm(dim=1).mean().item()),
                    float(U1.norm(dim=1).mean().item()),
                    float(U8.norm(dim=1).mean().item()),
                ]
                u_topk_idx0 = _topk_energy_dims(U0, k=k)[0]
                u_topk_idx1 = _topk_energy_dims(U1, k=k)[0]
                u_topk_idx8 = _topk_energy_dims(U8, k=k)[0]

                u_topk_idx_vals = [
                    _print_list(map(str, u_topk_idx0)),
                    _print_list(map(str, u_topk_idx1)),
                    _print_list(map(str, u_topk_idx8)),
                ]

                u_topk_explained_energy_vals = [
                    _fracmass_on_set(U0, set(u_topk_idx0)),
                    _fracmass_on_set(U1, set(u_topk_idx1)),
                    _fracmass_on_set(U8, set(u_topk_idx8)),
                ]

                metrics_u = [
                    ("up_u_norm", u_norm_vals, "sci"),
                    (f"up_u_tok_act_idx k={k}", u_topk_idx_vals, ""),
                    (f"u_explained_energy@top{k}_idx", u_topk_explained_energy_vals, "float"),
                ]

                print()
                _print_metrics_table(metrics_u, col_names, title=f"[MLP subspace: U] layer={L}")  

                probe_idx = [8518, 422, 5723]
                _plot_wg_row_energy_stack(
                    S0_rms,
                    Wu,
                    row_idxs=probe_idx,
                    out_path=os.path.join(args.outdir, f"MLP_Wu_row_contrib_to_dot_tok0_L{L}.png"),
                    title=f"Per-dim contrib to dot product (Xpre_rms_tok0 @ Wu_row) | L={L}",
                    squash_boundary=24,
                    topk=3,
                )

            def _print_mlp_residual_section():
                probe_idx = [8518, 422, 5723]

                top2_dim, _cnts, _esum = _select_topk_dims_from_rows(
                    S0_rms,
                    [Wg, Wu],
                    probe_idx=probe_idx,
                    topk=2,
                    topk_per_row=3,
                )

                decomp = _collect_residual_decomp_to_layer(model, L, tok_idxs=[0, 8], tokenized=tokenized)
                labels = decomp["labels"]
                data = decomp["data"]

                comp_keys = []
                comp_names = []
                comp_keys.append("embed"); comp_names.append(labels["embed"])
                for i in range(0, L):
                    comp_keys.append(f"attn_{i}"); comp_names.append(labels[f"attn_{i}"])
                    comp_keys.append(f"mlp_{i}"); comp_names.append(labels[f"mlp_{i}"])
                comp_keys.append(f"attn_{L}"); comp_names.append(labels[f"attn_{L}"])

                dims = [int(d) for d in top2_dim]
                C = int(len(comp_keys))
                tok0_mat = np.zeros((len(dims), C), dtype=np.float32)
                diff_mat = np.zeros((len(dims), C), dtype=np.float32)

                for ci, key in enumerate(comp_keys):
                    X0 = data[key].get(0, None)
                    X8 = data[key].get(8, None)
                    assert X0 is not None and X8 is not None

                    for di, d in enumerate(dims):
                        v0 = X0[:, d].to(dtype=torch.float32).mean().item()
                        vd = (X0[:, d].to(dtype=torch.float32) - X8[:, d].to(dtype=torch.float32)).mean().item()
                        tok0_mat[di, ci] = float(v0)
                        diff_mat[di, ci] = float(vd)

                out_path = os.path.join(args.outdir, f"MLP_residual_decomp_dims_tok0_vs_tok8_L{L}.png")
                title = f"[Residual decomposition to MLP input] layer={L} | dims={dims} | row_vecs={probe_idx}"
                _plot_residual_dim_heatmaps(
                    dim_list=dims,
                    comp_names=comp_names,
                    tok0_mat=tok0_mat,
                    diff_mat=diff_mat,
                    out_path=out_path,
                    title=title,
                )
                print()
                print(f"[MLP residual decomp] auto-picked top dims: {dims} | saved: {out_path}")

            if "z" in mlp_sections:
                _print_mlp_z_section()
            if "g" in mlp_sections:
                _print_mlp_g_section()
            if "u" in mlp_sections:
                _print_mlp_u_section()
            if "residual" in mlp_sections:
                _print_mlp_residual_section()

        if args.decompose_output:
            raw_components = _collect_raw_components_for_layer(
                model, L, tok_idxs, tokenized,
            )

            col_names = ["tok0", "tok1", "tok8"]
            Ys, Rs, As, Ms = [], [], [], []
            for t in tok_idxs:
                Y = raw_components["Y"][t]
                R_raw = raw_components["R"][t]
                A_raw = raw_components["A"][t]
                M_raw = raw_components["M"][t]
                Ys.append(Y); Rs.append(R_raw); As.append(A_raw); Ms.append(M_raw)
                assert Y is not None and Y.ndim == 2 and Y.shape[0] >= 2

            Y_norm = []; Y_spread = []
            for Y in Ys:
                Y_norm.append(_mean_vec_norm(Y))
                Y_spread.append(_cloud_radius(Y))

            comp = [] # component breakdown R/A/M
            for i in range(len(tok_idxs)):
                comp_stats = _component_direction_stats(Rs[i], As[i], Ms[i])
                comp_stats.update({
                    "norm_residual": _mean_vec_norm(Rs[i]),
                    "norm_attn": _mean_vec_norm(As[i]),
                    "norm_mlp": _mean_vec_norm(Ms[i]),
                })
                comp.append(comp_stats)

            metrics = [
                ("norm_Y", Y_norm, "sci"),
                ("spread_Y", Y_spread, "sci"),
                ("norm_residual", _get("norm_residual", comp), "sci"),
                ("norm_attn", _get("norm_attn", comp), "sci"),
                ("norm_mlp", _get("norm_mlp", comp), "sci"),
                ("spread_residual", _get("spread_residual", comp), "sci"),
                ("spread_attn", _get("spread_attn", comp), "sci"),
                ("spread_mlp", _get("spread_mlp", comp), "sci"),
                # TODO: plot cos and covariance
            ]
            _print_metrics_table(metrics, col_names, title=f"[Block Output L={L}]")
            
    for pair in lower_attn_handles:
        for h in pair:
            try:
                h.remove()
            except Exception:
                pass

if __name__ == "__main__":
    main()
