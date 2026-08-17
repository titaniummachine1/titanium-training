"""The engine must actually SPEND the node budget it was given, and report it.

This project has already lost months to a budget that was silently not honoured:
fixed movetime was capped at depth 1 before v19.7.1, so every "10 ms" gate in the
history of the repo measured depth 1, and fixing it was worth ~+187 Elo. Node
budgets are about to be used for gating (two budgets, to separate an
evaluation gain from a search gain), so the same class of bug would silently
invalidate every number.

What could go wrong, and what each test catches:

* the budget is ignored and the engine searches some fixed amount anyway
  -> `test_node_counts_track_the_budget` (a 16x request must not return the
     same node count as the smallest)
* the budget is honoured but MIS-REPORTED (asked 1000, reports 8000)
  -> `test_reported_nodes_are_near_the_request`
* the budget silently caps the search at depth 1, the historical failure
  -> `test_budget_reaches_real_depth`
* the two budgets we intend to gate at are not actually distinguishable
  -> `test_gate_budgets_differ`

Node budgets are deterministic in a way movetime is not, so unlike a timed gate
these assertions are safe to run on a loaded box.

    py -3.12 -m pytest training/tests/test_node_budget_honored.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TRAINING = Path(__file__).resolve().parents[1]
if str(_TRAINING) not in sys.path:
    sys.path.insert(0, str(_TRAINING))

ENGINE_BIN = _TRAINING / "runs" / "flywheel" / "engine_netbranch.exe"
WEIGHTS = _TRAINING / "runs" / "flywheel" / "champion.bin"

# The two budgets the gate will use. Named here so the test and the gate cannot
# drift apart.
GATE_BUDGETS = (1000, 4096)

# A midgame position: the opening is book-ish and the endgame is forced, so
# neither exercises the search hard enough for a budget to mean anything.
MOVES = ["e2", "e8", "e3", "e7", "e4", "e6", "d4h", "f6h"]


def _session():
    from engine_session import EngineSession

    if not ENGINE_BIN.is_file():
        pytest.skip(f"engine missing: {ENGINE_BIN}")
    if not WEIGHTS.is_file():
        pytest.skip(f"weights missing: {WEIGHTS}")
    return EngineSession("titanium-v19", WEIGHTS, engine_bin=ENGINE_BIN,
                         pondering=False)


def _search(sess, nodes: int) -> dict:
    assert sess.sync(MOVES), "engine would not accept the position"
    r = sess.go_nodes_detailed(nodes)
    info = r.get("info") or {}
    assert r.get("bestmove"), f"no bestmove returned for {nodes} nodes"
    assert info, f"no info json returned for {nodes} nodes"
    return info


def _node_count(info: dict) -> int:
    # totalNodes includes helper threads; nodes is the main thread. Either is
    # acceptable as "what it searched", but one of them must be present --
    # a missing counter is itself a reporting failure.
    for key in ("totalNodes", "nodes", "mainThreadNodes"):
        if isinstance(info.get(key), (int, float)):
            return int(info[key])
    raise AssertionError(f"no node counter in info: {sorted(info)}")


@pytest.fixture(scope="module")
def results():
    sess = _session()
    try:
        return {n: _search(sess, n) for n in (1000, 4096, 16384)}
    finally:
        try:
            sess.close()
        except Exception:
            pass


def test_reported_nodes_are_near_the_request(results):
    """Asked for N, reported roughly N -- not 8x N, not a constant.

    Search stops on the first check AFTER the budget is hit, and checks happen
    at intervals, so an overshoot is expected. A 3x overshoot is not, and a
    report far BELOW the request means the budget was cut short.
    """
    for want, info in results.items():
        got = _node_count(info)
        assert got >= want * 0.5, (
            f"asked {want} nodes, engine reports only {got} -- budget cut short")
        assert got <= want * 3, (
            f"asked {want} nodes, engine reports {got} ({got/want:.1f}x) -- "
            f"the budget is not being honoured or the count is wrong")


def test_node_counts_track_the_budget(results):
    """A bigger budget must actually buy a bigger search."""
    counts = {n: _node_count(i) for n, i in results.items()}
    assert counts[1000] < counts[4096] < counts[16384], (
        f"node counts do not increase with the budget: {counts} -- "
        f"the budget is being ignored")
    # 16x the request must not come back the same size, which is what a
    # silently-clamped budget looks like.
    assert counts[16384] > counts[1000] * 4, (
        f"16x budget bought only {counts[16384]/counts[1000]:.1f}x the nodes: "
        f"{counts} -- suspect a cap")


def test_budget_reaches_real_depth(results):
    """Not the depth-1 cap that made every pre-v19.7.1 gate meaningless."""
    for want, info in results.items():
        depth = info.get("mainCompletedDepth") or info.get("searchDepth") or 0
        assert int(depth) >= 2, (
            f"{want} nodes completed depth {depth} -- this is the fixed-movetime "
            f"depth-1 cap repeating, and every gate run at this budget would be "
            f"measuring nothing")


def test_deeper_budget_searches_deeper(results):
    """Depth must not go BACKWARDS as the budget grows."""
    d = {n: int(i.get("mainCompletedDepth") or i.get("searchDepth") or 0)
         for n, i in results.items()}
    assert d[1000] <= d[4096] <= d[16384], f"depth decreased with budget: {d}"


def test_gate_budgets_differ(results):
    """The two budgets we gate at must be distinguishable.

    Gating at two budgets to separate an eval gain from a search gain only works
    if the two actually search different amounts. If they collapse to the same
    number the comparison is meaningless and would be reported as a real result.
    """
    lo, hi = GATE_BUDGETS
    n_lo, n_hi = _node_count(results[lo]), _node_count(results[hi])
    assert n_hi > n_lo * 2, (
        f"gate budgets {lo} and {hi} searched {n_lo} and {n_hi} nodes -- "
        f"too close to tell an eval gain from a search gain")
