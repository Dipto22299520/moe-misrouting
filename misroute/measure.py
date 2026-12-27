"""Counterfactual routing measurement at every MoE layer.

For each response token t and MoE layer l, this compares the model's own route
with G sampled alternatives that activate the same number of experts, and
records the probability each gives to the token that actually came next.

Usage:
    python -m misroute.measure --trajectories runs/traj.jsonl --out runs/measure \
        --model allenai/OLMoE-1B-7B-0125-Instruct

How the intervention is evaluated
---------------------------------
Changing the route at (t, l) changes only token t's own residual stream when we
read the prediction at t, because earlier positions cannot see t. So each
intervention is run as one extra "virtual" token appended after the real
sequence: it has token t's embedding and position, attends to the real tokens
before t and to itself, and has its route forced at layer l. One forward pass
evaluates thousands of (t, l, route) triples, and needs no KV-cache handling.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .routing import RouteController, sample_alternatives


@torch.no_grad()
def clean_pass(model, ctl: RouteController, ids: torch.Tensor):
    """Ordinary forward pass. Returns next-token log-probs [T, V] (float32, on
    the model device), router logits [L, T, E] and chosen routes [L, T, k]."""
    ctl.reset()
    ctl.capture = True
    logits = model(input_ids=ids[None]).logits[0]
    router_logits = torch.stack([ctl.captured[i] for i in range(ctl.num_layers)]).numpy()
    routes = torch.stack([ctl.captured_routes[i] for i in range(ctl.num_layers)]).numpy()
    ctl.reset()
    return torch.log_softmax(logits.float(), dim=-1), router_logits, routes


@torch.no_grad()
def virtual_pass(
    model,
    ctl: RouteController,
    ids: torch.Tensor,
    job_pos: torch.Tensor,
    job_layer: torch.Tensor,
    job_route: torch.Tensor,
    job_target: torch.Tensor,
) -> torch.Tensor:
    """Evaluate a batch of single-site route interventions in one forward pass.

    job_pos[b]    position t of the token whose route is changed
    job_layer[b]  MoE layer to intervene at, or -1 for no intervention
    job_route[b]  expert set [k] to force there (ignored when layer is -1)
    job_target[b] token id whose probability is read at position t

    Returns the probability of job_target under each intervention, shape [M].
    """
    device = ids.device
    num_jobs = job_pos.shape[0]
    prefix_len = int(job_pos.max())  # real tokens strictly before the latest site
    total = prefix_len + num_jobs

    input_ids = torch.cat([ids[:prefix_len], ids[job_pos]])
    position_ids = torch.cat([torch.arange(prefix_len, device=device), job_pos])

    dtype = next(model.parameters()).dtype
    neg = torch.finfo(dtype).min
    mask = torch.full((total, total), neg, dtype=dtype, device=device)
    real = torch.arange(prefix_len, device=device)
    mask[:prefix_len, :prefix_len] = torch.where(real[None, :] <= real[:, None], 0.0, neg)
    mask[prefix_len:, :prefix_len] = torch.where(real[None, :] < job_pos[:, None], 0.0, neg)
    virt = torch.arange(prefix_len, total, device=device)
    mask[virt, virt] = 0.0

    ctl.reset()
    for layer in torch.unique(job_layer).tolist():
        if layer < 0:
            continue
        sel = torch.nonzero(job_layer == layer, as_tuple=True)[0]
        ctl.forced[layer] = (prefix_len + sel, job_route[sel])

    hidden = model.model(
        input_ids=input_ids[None],
        attention_mask=mask[None, None],
        position_ids=position_ids[None],
        use_cache=False,
    ).last_hidden_state[0, prefix_len:]
    ctl.reset()
    logp = torch.log_softmax(model.lm_head(hidden).float(), dim=-1)
    return logp.gather(1, job_target[:, None])[:, 0].exp()


def measure_trajectory(
    model,
    ctl: RouteController,
    prompt_ids: list[int],
    response_ids: list[int],
    layers: list[int],
    num_alt: int,
    pool_size: int,
    noise_scale: float,
    rng: np.random.Generator,
    max_sites: int | None,
    virtual_batch: int,
    dedup: bool,
) -> dict[str, np.ndarray]:
    device = next(model.parameters()).device
    ids = torch.tensor(prompt_ids + response_ids, dtype=torch.long, device=device)
    n_prompt, n_total = len(prompt_ids), len(prompt_ids) + len(response_ids)

    # A site is a position t whose next token ids[t+1] is part of the response.
    sites = np.arange(n_prompt - 1, n_total - 1)
    if max_sites is not None and len(sites) > max_sites:
        sites = np.sort(rng.choice(sites, size=max_sites, replace=False))
    targets = ids[torch.as_tensor(sites + 1, device=device)]

    logp, router_logits, std_routes = clean_pass(model, ctl, ids)
    sites_t = torch.as_tensor(sites, device=device)
    p_clean = logp[sites_t, targets].exp().cpu().numpy()
    del logp

    n_sites, n_layers, k = len(sites), len(layers), ctl.top_k
    std = np.zeros((n_sites, n_layers, k), dtype=np.int64)
    alt = np.zeros((n_sites, n_layers, num_alt, k), dtype=np.int64)
    alt_dup = np.zeros((n_sites, n_layers, num_alt), dtype=bool)
    margin = np.zeros((n_sites, n_layers), dtype=np.float32)
    for si, t in enumerate(sites):
        for li, layer in enumerate(layers):
            row = router_logits[layer, t]
            std[si, li] = np.sort(std_routes[layer, t])
            alt[si, li], alt_dup[si, li] = sample_alternatives(
                row, std[si, li], num_alt, pool_size, noise_scale, rng, dedup
            )
            top = np.sort(row)[::-1]
            margin[si, li] = top[k - 1] - top[k]  # gap between last chosen and first rejected expert

    # Jobs: slot 0 is the standard route forced through the same code path,
    # slots 1..G are the alternatives.
    s_idx, l_idx, g_idx = np.meshgrid(
        np.arange(n_sites), np.arange(n_layers), np.arange(num_alt + 1), indexing="ij"
    )
    s_idx, l_idx, g_idx = s_idx.ravel(), l_idx.ravel(), g_idx.ravel()
    all_routes = np.concatenate([std[:, :, None, :], alt], axis=2)  # [S, L, G+1, k]
    job_pos = sites[s_idx]
    job_layer = np.asarray(layers)[l_idx]
    job_route = all_routes[s_idx, l_idx, g_idx]
    job_target = targets.cpu().numpy()[s_idx]

    # Self-check jobs: no intervention at all, should reproduce the clean pass.
    check_sites = np.arange(n_sites)[:: max(1, n_sites // 32)]
    n_check = len(check_sites)
    job_pos = np.concatenate([job_pos, sites[check_sites]])
    job_layer = np.concatenate([job_layer, -np.ones(n_check, dtype=np.int64)])
    job_route = np.concatenate([job_route, np.zeros((n_check, k), dtype=np.int64)])
    job_target = np.concatenate([job_target, targets.cpu().numpy()[check_sites]])

    order = np.argsort(job_pos, kind="stable")  # short prefixes first
    probs = np.zeros(len(order), dtype=np.float32)
    for start in range(0, len(order), virtual_batch):
        chunk = order[start : start + virtual_batch]
        out = virtual_pass(
            model,
            ctl,
            ids,
            torch.as_tensor(job_pos[chunk], device=device),
            torch.as_tensor(job_layer[chunk], device=device),
            torch.as_tensor(job_route[chunk], device=device),
            torch.as_tensor(job_target[chunk], device=device),
        )
        probs[chunk] = out.cpu().numpy()

    n_main = n_sites * n_layers * (num_alt + 1)
    grid = probs[:n_main].reshape(n_sites, n_layers, num_alt + 1)
    selfcheck = np.abs(probs[n_main:] - p_clean[check_sites])
    return {
        "sites": sites,
        "targets": targets.cpu().numpy(),
        "layers": np.asarray(layers),
        "p_clean": p_clean,  # [S] from the ordinary forward pass
        "p_std": grid[:, :, 0],  # [S, L] standard route, forced through the virtual path
        "p_alt": grid[:, :, 1:],  # [S, L, G]
        "alt_dup": alt_dup,  # [S, L, G] True where a distinct alternative could not be sampled
        "std_route": std,
        "alt_route": alt,
        "margin": margin,
        "selfcheck_max_abs_diff": np.float32(selfcheck.max() if n_check else 0.0),
        "std_path_max_abs_diff": np.float32(np.abs(grid[:, :, 0] - p_clean[:, None]).max()),
    }


def parse_layers(spec: str, num_layers: int) -> list[int]:
    if spec == "all":
        return list(range(num_layers))
    if spec == "last":
        return [num_layers - 1]
    layers = sorted({int(x) % num_layers for x in spec.split(",")})
    return layers


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trajectories", required=True, help="jsonl from misroute.trajectories")
    ap.add_argument("--out", required=True, help="output directory, one .npz per trajectory")
    ap.add_argument("--model", default="allenai/OLMoE-1B-7B-0125-Instruct")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--layers", default="all", help='"all", "last", or comma-separated indices')
    ap.add_argument("--num-alt", type=int, default=32, help="alternative routes per (token, layer)")
    ap.add_argument("--pool", type=int, default=32, help="alternatives are drawn from the top-POOL experts")
    ap.add_argument("--noise", type=float, default=1.0, help="Gumbel noise scale")
    ap.add_argument("--allow-duplicates", action="store_true", help="do not force alternatives to be distinct")
    ap.add_argument("--max-sites", type=int, default=None, help="randomly subsample this many tokens per trajectory")
    ap.add_argument("--max-trajectories", type=int, default=None)
    ap.add_argument("--virtual-batch", type=int, default=2048, help="interventions per forward pass; lower if out of memory")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype))
    model.to(args.device).eval()
    ctl = RouteController(model)
    layers = parse_layers(args.layers, ctl.num_layers)
    (out_dir / "config.json").write_text(
        json.dumps({**vars(args), "top_k": ctl.top_k, "num_experts": ctl.num_experts, "resolved_layers": layers}, indent=2)
    )

    with open(args.trajectories) as f:
        trajs = [json.loads(line) for line in f if line.strip()]
    if args.max_trajectories:
        trajs = trajs[: args.max_trajectories]

    for n, traj in enumerate(trajs):
        path = out_dir / f"{traj['id']}.npz"
        if path.exists():
            continue
        # Seed per trajectory so a resumed run samples the same routes.
        rng = np.random.default_rng([args.seed, n])
        t0 = time.time()
        result = measure_trajectory(
            model,
            ctl,
            traj["prompt_ids"],
            traj["response_ids"],
            layers,
            args.num_alt,
            args.pool,
            args.noise,
            rng,
            args.max_sites,
            args.virtual_batch,
            dedup=not args.allow_duplicates,
        )
        np.savez_compressed(path, **result)
        print(
            f"[{n + 1}/{len(trajs)}] {traj['id']}: {len(result['sites'])} tokens x {len(layers)} layers "
            f"in {time.time() - t0:.0f}s | no-intervention check {result['selfcheck_max_abs_diff']:.4f} "
            f"| forced-standard check {result['std_path_max_abs_diff']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
