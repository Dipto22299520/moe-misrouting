"""Correctness checks on a tiny random OLMoE, runnable on CPU in seconds.

The virtual-token evaluation in measure.virtual_pass must agree with the slow,
obviously-correct way of doing the same intervention: rerun the model on the
sequence up to t with the route at (t, layer) forced, and read position t.
"""

import numpy as np
import pytest
import torch
from transformers import MixtralConfig, MixtralForCausalLM, OlmoeConfig, OlmoeForCausalLM

from misroute.measure import clean_pass, measure_trajectory, virtual_pass
from misroute.routing import RouteController, sample_alternatives

NUM_EXPERTS, TOP_K, NUM_LAYERS, VOCAB = 12, 3, 4, 97


def make_model(norm_topk_prob: bool, arch: str = "olmoe"):
    torch.manual_seed(0)
    if arch == "mixtral":
        cfg = MixtralConfig(
            vocab_size=VOCAB, hidden_size=32, intermediate_size=48, num_hidden_layers=NUM_LAYERS,
            num_attention_heads=4, num_key_value_heads=4, num_local_experts=NUM_EXPERTS,
            num_experts_per_tok=TOP_K, max_position_embeddings=128, bos_token_id=1, eos_token_id=2,
        )
        model = MixtralForCausalLM(cfg).eval()
        with torch.no_grad():
            for p in model.parameters():
                p.copy_(torch.randn_like(p) * 0.3)
        return model
    cfg = OlmoeConfig(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=NUM_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=NUM_EXPERTS,
        num_experts_per_tok=TOP_K,
        norm_topk_prob=norm_topk_prob,
        max_position_embeddings=128,
    )
    model = OlmoeForCausalLM(cfg).eval()
    with torch.no_grad():
        for p in model.parameters():  # larger weights so routes and logits are far from degenerate
            p.copy_(torch.randn_like(p) * 0.3)
    return model


@torch.no_grad()
def brute_force(model, ctl, ids, t, layer, route, target):
    ctl.reset()
    if layer >= 0:
        ctl.forced[layer] = (torch.tensor([t]), torch.as_tensor(route)[None])
    logits = model(input_ids=ids[None, : t + 1]).logits[0, t]
    ctl.reset()
    return torch.softmax(logits.float(), -1)[target].item()


@pytest.fixture(params=[("olmoe", False), ("olmoe", True), ("mixtral", True)], ids=["olmoe_raw_gates", "olmoe_renormalised", "mixtral"])
def setup(request):
    arch, renorm = request.param
    model = make_model(renorm, arch)
    ctl = RouteController(model)
    ids = torch.randint(0, VOCAB, (24,), generator=torch.Generator().manual_seed(1))
    yield model, ctl, ids
    ctl.close()


@pytest.fixture
def setup_renorm(request):
    return request.node.callspec.params["setup"][1]


def test_capture_matches_model_choice(setup):
    model, ctl, ids = setup
    logp, router_logits, routes = clean_pass(model, ctl, ids)
    assert router_logits.shape == (NUM_LAYERS, len(ids), NUM_EXPERTS)
    assert routes.shape == (NUM_LAYERS, len(ids), TOP_K)
    top = np.argsort(-router_logits, axis=-1)[..., :TOP_K]
    assert (np.sort(top, -1) == np.sort(routes, -1)).all()


def test_forcing_the_standard_route_changes_nothing(setup, request):
    model, ctl, ids = setup
    logp, _, routes = clean_pass(model, ctl, ids)
    rows = torch.arange(len(ids))
    for layer in range(NUM_LAYERS):
        ctl.forced[layer] = (rows, torch.as_tensor(np.sort(routes[layer], -1)))
    forced = torch.log_softmax(model(input_ids=ids[None]).logits[0].float(), -1)
    ctl.reset()
    assert torch.allclose(forced, logp, atol=1e-5)
    assert ctl.renormalise == request.getfixturevalue("setup_renorm")


def test_virtual_pass_matches_brute_force(setup):
    model, ctl, ids = setup
    _, router_logits, routes = clean_pass(model, ctl, ids)
    rng = np.random.default_rng(0)
    pos, layer, route, target = [], [], [], []
    for t in [3, 7, 7, 12, 20, 22]:
        for l in [-1, 0, 1, NUM_LAYERS - 1]:
            std = np.sort(routes[max(l, 0), t])
            alts, dup = sample_alternatives(router_logits[max(l, 0), t], std, 2, 8, 1.0, rng)
            assert not dup.any()
            for r in alts:
                pos.append(t), layer.append(l), route.append(r), target.append(int(ids[t + 1]))
    got = virtual_pass(
        model, ctl, ids, torch.tensor(pos), torch.tensor(layer), torch.tensor(np.array(route)), torch.tensor(target)
    )
    want = [brute_force(model, ctl, ids, *job) for job in zip(pos, layer, route, target)]
    assert torch.allclose(got, torch.tensor(want), atol=1e-5)
    # The interventions must actually do something, or the test proves nothing.
    clean = [brute_force(model, ctl, ids, t, -1, None, y) for t, y in zip(pos, target)]
    changed = [abs(a - b) > 1e-4 for a, b, l in zip(want, clean, layer) if l >= 0]
    assert sum(changed) > len(changed) // 2


def test_sampled_alternatives_are_valid():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=64).astype(np.float32)
    std = np.sort(np.argsort(-logits)[:8])
    alts, dup = sample_alternatives(logits, std, 32, 32, 1.0, rng)
    pool = set(np.argsort(-logits)[:32].tolist())
    assert alts.shape == (32, 8) and not dup.any()
    keys = {tuple(a) for a in alts}
    assert len(keys) == 32 and tuple(std) not in keys
    for a in alts:
        assert len(set(a.tolist())) == 8 and set(a.tolist()) <= pool


def test_sampler_flags_duplicates_when_pool_is_exhausted():
    rng = np.random.default_rng(0)
    logits = np.array([5.0, 4.0, 3.0, 2.0], dtype=np.float32)
    std = np.array([0, 1, 2])
    alts, dup = sample_alternatives(logits, std, 8, 4, 1.0, rng)  # only 3 other routes exist
    assert dup.sum() == 5 and len({tuple(a) for a in alts[~dup]}) == 3


def test_measure_trajectory_end_to_end(setup):
    model, ctl, ids = setup
    out = measure_trajectory(
        model, ctl, ids[:10].tolist(), ids[10:].tolist(), layers=[0, NUM_LAYERS - 1], num_alt=4,
        pool_size=8, noise_scale=1.0, rng=np.random.default_rng(0), max_sites=None, virtual_batch=50, dedup=True,
    )
    n_sites = len(ids) - 10
    assert out["p_alt"].shape == (n_sites, 2, 4) and out["p_std"].shape == (n_sites, 2)
    assert out["selfcheck_max_abs_diff"] < 1e-5 and out["std_path_max_abs_diff"] < 1e-5
    # Spot-check one alternative against brute force.
    si, li, g = 5, 1, 2
    want = brute_force(model, ctl, ids, int(out["sites"][si]), NUM_LAYERS - 1, out["alt_route"][si, li, g], int(out["targets"][si]))
    assert abs(out["p_alt"][si, li, g] - want) < 1e-5
