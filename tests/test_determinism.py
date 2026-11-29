"""Determinism of the tournament across worker counts and reruns."""
from __future__ import annotations

import hashlib
import json

import numpy as np

from cheat.experiment import _run_cells
from cheat.rules import FULL
from cheat.tournament import CellSpec, make_deals


def _digest(results):
    payload = []
    for r in results:
        payload.append({
            "cell": r["cell"].cell_id,
            "block_ids": list(r["block_ids"]),
            "ev": [round(float(x), 12) for x in r["block_ev"]],
        })
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _cells():
    return [
        CellSpec(1, "O1", 0.2, 0.5),
        CellSpec(2, "O4", 0.4, 0.5),
        CellSpec(3, "O6", 0.6, 0.5),
    ]


def test_worker_count_invariance():
    deals = make_deals(FULL, 20261129, 2, 3)
    a = _run_cells(_cells(), FULL, deals, 20261129, workers=1)
    b = _run_cells(_cells(), FULL, deals, 20261129, workers=4)
    assert _digest(a) == _digest(b)


def test_same_seed_twice():
    deals = make_deals(FULL, 20261129, 2, 3)
    a = _run_cells(_cells(), FULL, deals, 20261129, workers=1)
    b = _run_cells(_cells(), FULL, deals, 20261129, workers=1)
    assert _digest(a) == _digest(b)


def test_response_surface_reproducibility():
    deals = make_deals(FULL, 20261129, 2, 4)
    cells = [CellSpec(11, "O3", 0.3, 0.5), CellSpec(12, "O1", 0.3, 0.5)]
    a = _run_cells(cells, FULL, deals, 20261129, workers=1)
    b = _run_cells(cells, FULL, deals, 20261129, workers=1)
    assert np.allclose(a[0]["block_ev"], b[0]["block_ev"])
    assert np.allclose(a[1]["block_ev"], b[1]["block_ev"])
