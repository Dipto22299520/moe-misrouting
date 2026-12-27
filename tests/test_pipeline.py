import numpy as np
import torch

from misroute.analyze import load_runs, summarise
from misroute.io import open_for_append, read_jsonl, save_npz_atomic
from misroute.measure import measure_trajectory
from misroute.routing import RouteController
from misroute.trajectories import is_correct, last_boxed, normalize_answer
from tests.test_routing import NUM_LAYERS, VOCAB, make_model


def test_last_boxed_handles_nesting_and_picks_the_last():
    assert last_boxed(r"first \boxed{1} then \boxed{\frac{3}{4}}.") == r"\frac{3}{4}"
    assert last_boxed("no answer here") is None
    assert last_boxed(r"\boxed{unclosed") is None


def test_answer_matching():
    assert normalize_answer(r"\dfrac{1}{2}") == normalize_answer(r"\frac12")
    assert normalize_answer(r"x = 1,000") == "1000"
    assert normalize_answer(r"45^\circ") == "45"
    assert normalize_answer(r"(1,2)") == "(1,2)"  # tuples must not lose their comma
    assert is_correct(r"so the answer is $\boxed{\left(3, 4\right)}$", r"thus $\boxed{(3,4)}$")
    assert not is_correct(r"\boxed{12}", r"\boxed{21}")
    assert not is_correct("the answer is 21", r"\boxed{21}")


def test_measure_then_analyze(tmp_path):
    model = make_model(False)
    ctl = RouteController(model)
    gen = torch.Generator().manual_seed(3)
    for n in range(3):
        ids = torch.randint(0, VOCAB, (30,), generator=gen).tolist()
        out = measure_trajectory(
            model, ctl, ids[:8], ids[8:], layers=list(range(NUM_LAYERS)), num_alt=8, pool_size=10,
            noise_scale=1.0, rng=np.random.default_rng(n), max_sites=12, virtual_batch=64, dedup=True,
        )
        assert len(out["sites"]) == 12
        np.savez_compressed(tmp_path / f"t{n}.npz", **out)
    n_traj, layers, p_std, p_alt, dup, margin, worst = load_runs(tmp_path)
    assert n_traj == 3 and p_std.shape == (36, NUM_LAYERS) and p_alt.shape == (36, NUM_LAYERS, 8)
    assert worst < 1e-5 and (margin >= 0).all()
    rows = summarise(p_std[:, 0], p_alt[:, 0], dup[:, 0])
    assert sum(r["tokens"] for r in rows) == 36
    for r in rows:
        if r["tokens"]:
            assert r["gap"] >= 0 and 0 <= r["top1"] <= r["top5"] <= r["top10"] <= 1


def test_rank_statistics_on_a_known_case():
    # Standard route best on token 0, worst on token 1, tied-best on token 2.
    p_std = np.array([0.9, 0.1, 0.5])
    p_alt = np.array([[0.1, 0.2, 0.3, 0.4], [0.2, 0.3, 0.4, 0.45], [0.5, 0.2, 0.3, 0.1]])
    rows = {r["bin"]: r for r in summarise(p_std, p_alt, np.zeros_like(p_alt, dtype=bool))}
    fragile = rows["Fragile"]
    assert fragile["tokens"] == 3
    assert abs(fragile["top1"] - 2 / 3) < 1e-9 and abs(fragile["bottom1"] - 1 / 3) < 1e-9
    assert abs(fragile["chance_top1"] - 0.2) < 1e-9
    assert abs(fragile["gap"] - (0 + 0.35 + 0) / 3) < 1e-9


def test_interrupted_files_are_safe_to_resume(tmp_path):
    log = tmp_path / "traj.jsonl"
    log.write_text('{"id": "a"}\n{"id": "b", "resp')  # second record cut off mid-write
    assert [r["id"] for r in read_jsonl(log)] == ["a"]
    with open_for_append(log) as f:
        f.write('{"id": "c"}\n')
    assert [r["id"] for r in read_jsonl(log)] == ["a", "c"]
    assert read_jsonl(tmp_path / "missing.jsonl") == []

    save_npz_atomic(tmp_path / "x.npz", v=np.arange(3))
    (tmp_path / "y.npz.part").write_bytes(b"half a file")  # what a stopped run leaves behind
    assert sorted(p.name for p in tmp_path.glob("*.npz")) == ["x.npz"]
    assert np.load(tmp_path / "x.npz")["v"].tolist() == [0, 1, 2]


def test_close_sequence():
    from misroute.trajectories import close_sequence

    assert close_sequence([5, 6, 2, 2, 2], eos_id=2) == ([5, 6, 2], True)  # padding after EOS dropped
    assert close_sequence([5, 6, 7], eos_id=2) == ([5, 6, 7], False)  # ran out of tokens
    assert close_sequence([5, 6, 7], eos_id=2, finished=True) == ([5, 6, 7, 2], True)  # backend stripped EOS
    assert close_sequence([5, 2], eos_id=2, finished=True) == ([5, 2], True)
