"""Route capture, route forcing and alternative-route sampling for top-k MoE LLMs.

Written against the Hugging Face OLMoE and Mixtral implementations
(transformers 5.x), where each decoder layer has ``layer.mlp.gate`` (a top-k router returning
``(router_logits, router_scores, router_indices)`` over flattened tokens) and
``layer.mlp.experts``. Any model with that layout works.
"""

from __future__ import annotations

import numpy as np
import torch


def find_gates(model) -> list[torch.nn.Module]:
    """Return the router module of every MoE layer, in depth order."""
    base = getattr(model, "model", model)
    gates = []
    for i, layer in enumerate(base.layers):
        gate = getattr(getattr(layer, "mlp", None), "gate", None)
        if gate is None or not hasattr(gate, "top_k"):
            raise TypeError(
                f"layer {i} has no top-k router at .mlp.gate; this code expects an OLMoE-style MoE block"
            )
        gates.append(gate)
    return gates


class RouteController:
    """Captures router logits and forces chosen expert sets at chosen token rows.

    ``forced[layer] = (rows, experts)`` replaces the router's decision at the
    flattened token indices ``rows`` (LongTensor [n]) with ``experts``
    (LongTensor [n, k]). Gate weights for a forced set are computed exactly as
    the model computes them for its own choice: softmax over all experts, read
    off at the chosen experts, renormalised only if the model itself does so.
    """

    def __init__(self, model):
        self.gates = find_gates(model)
        self.num_layers = len(self.gates)
        self.top_k = int(self.gates[0].top_k)
        self.num_experts = int(self.gates[0].num_experts)
        self.renormalise: bool | None = None  # detected on first use
        self.capture = False
        self.captured: dict[int, torch.Tensor] = {}
        self.captured_routes: dict[int, torch.Tensor] = {}
        self.forced: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._handles = [g.register_forward_hook(self._make_hook(i)) for i, g in enumerate(self.gates)]

    def _make_hook(self, layer_idx: int):
        def hook(module, args, output):
            logits, scores, indices = output
            if self.capture:
                self.captured[layer_idx] = logits.detach().float().cpu()
                self.captured_routes[layer_idx] = indices.detach().cpu()
            forced = self.forced.get(layer_idx)
            if forced is None:
                return None
            rows, experts = forced
            rows = rows.to(logits.device)
            experts = experts.to(logits.device)
            renormalise = self.renormalise
            if renormalise is None:
                renormalise = self.renormalise = self._detect_renormalisation(logits, scores, indices)
            if renormalise is None:
                # Indistinguishable on this batch, i.e. the chosen experts hold
                # almost all the probability mass, so either rule gives the same
                # weights for the model's own route. Fall back to the config.
                renormalise = bool(getattr(module, "norm_topk_prob", True))
            probs = torch.softmax(logits[rows].float(), dim=-1)
            weights = probs.gather(1, experts)
            if renormalise:
                weights = weights / weights.sum(dim=-1, keepdim=True)
            scores = scores.clone()
            indices = indices.clone()
            scores[rows] = weights.to(scores.dtype)
            indices[rows] = experts
            return logits, scores, indices

        return hook

    @staticmethod
    def _detect_renormalisation(logits, scores, indices) -> bool | None:
        """Work out from the router's own output whether it renormalises the
        selected experts' weights to sum to one (Mixtral, some OLMoE configs) or
        uses the raw softmax probabilities (OLMoE default). Read from behaviour
        because model classes expose this differently. Returns None when this
        batch cannot tell the two apart, so the decision is retried later."""
        raw = torch.softmax(logits.float(), dim=-1).gather(1, indices)
        renorm = raw / raw.sum(dim=-1, keepdim=True)
        native = scores.float()
        err_raw = (native - raw).abs().max().item()
        err_renorm = (native - renorm).abs().max().item()
        if min(err_raw, err_renorm) > 2e-2:
            raise RuntimeError("router gate weights are neither raw nor renormalised softmax; add support for this router")
        if (raw - renorm).abs().max().item() < 5e-2:
            return None
        return err_renorm < err_raw

    def reset(self):
        self.capture = False
        self.captured = {}
        self.captured_routes = {}
        self.forced = {}

    def close(self):
        for h in self._handles:
            h.remove()
        self._handles = []


def sample_alternatives(
    logits: np.ndarray,
    std_route: np.ndarray,
    num_alt: int,
    pool_size: int,
    noise_scale: float,
    rng: np.random.Generator,
    dedup: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample equal-compute alternative routes by Gumbel-top-k within a candidate pool.

    ``std_route`` is the expert set the model itself chose for this token. The
    pool is the ``pool_size`` highest-scoring experts. Each alternative is
    the top-k of (logit + noise_scale * Gumbel(0,1)) restricted to the pool, so
    every alternative activates exactly k experts, like the standard route.

    With ``dedup`` the alternatives are distinct from the standard route and
    from each other where the pool allows it. Returns ``(routes [num_alt, k],
    is_duplicate [num_alt])``; duplicates only remain when the sampler could not
    find enough distinct routes, and are flagged so analysis can drop them.
    """
    num_experts = logits.shape[0]
    k = len(std_route)
    pool_size = min(pool_size, num_experts)
    if pool_size <= k and dedup:
        raise ValueError("pool must be larger than k to form an alternative route")
    order = np.argsort(-logits, kind="stable")
    pool = order[:pool_size]
    pool_logits = logits[pool].astype(np.float64)
    std = tuple(np.sort(np.asarray(std_route)).tolist())

    routes: list[tuple[int, ...]] = []
    seen = {std} if dedup else set()
    fallback: list[tuple[int, ...]] = []
    for _ in range(8):
        draws = max(4 * num_alt, 64)
        noisy = pool_logits[None, :] + noise_scale * rng.gumbel(size=(draws, pool_size))
        top = np.argpartition(-noisy, k - 1, axis=1)[:, :k]
        cand = np.sort(pool[top], axis=1)
        for row in cand:
            key = tuple(row.tolist())
            if dedup:
                if key in seen:
                    if key != std:
                        fallback.append(key)
                    continue
                seen.add(key)
            routes.append(key)
            if len(routes) == num_alt:
                break
        if len(routes) == num_alt:
            break

    is_dup = np.zeros(num_alt, dtype=bool)
    n_distinct = len(routes)
    if n_distinct < num_alt:
        # Not enough distinct routes exist or were found: pad and flag.
        filler = fallback or routes or [std]
        i = 0
        while len(routes) < num_alt:
            routes.append(filler[i % len(filler)])
            i += 1
        is_dup[n_distinct:] = True
    return np.asarray(routes, dtype=np.int64), is_dup
