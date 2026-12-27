"""
Damped dusty wave (Laibe & Price 2011) with point particles, implicit (imex) and explicit (pc2)
drag: second-order convergence against the eigenmode.
"""

import pytest
from test_suite.dust.dust_utils import athena


@pytest.mark.parametrize("coupling, integrator", [("imex", "imex2+"), ("pc2", "rk2")])
def test_wave(tmp_path, coupling, integrator):
    for nx1 in (64, 128):
        athena(tmp_path, "dusty_wave.athinput",
               [f"mesh/nx1={nx1}", f"dust/coupling={coupling}", f"time/integrator={integrator}"])
    with open(tmp_path/"dusty_wave-errs.dat") as stream:
        rows = [line.split() for line in stream if not line.startswith("#")]
    assert [int(row[0]) for row in rows] == [64, 128]
    errors = [float(row[8]) for row in rows]   # all fields; the amplitude is 1e-6
    assert errors[1] < 6e-9, errors
    assert errors[0]/errors[1] > 3.4, errors
