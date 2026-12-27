"""
Checks of the drag between gas and dust, used on one and on several ranks: 3-D refinable clouds
with implicit drag against the damping ODE and the damped dusty wave, the total momentum, and the
order in time of the implicit drag of point particles on a refined mesh.
"""

import math
import re
import pytest
from test_suite.dust.dust_utils import athena, column, history


def sweeps(output):
    """Defect-correction sweeps per implicit stage, from the summary at the end of the output."""
    found = re.search(r"# DUST_SOLVER_SUMMARY mode=\S+ stages=(\d+) applya=(\d+)", output)
    assert found, "no summary of the drag solver"
    stages, applied = int(found.group(1)), int(found.group(2))
    assert stages > 0 and applied % stages == 0, (stages, applied)
    return applied//stages


def same_histories(one, other, keys, number):
    """The columns of history table number of two runs agree at the same output times."""
    one, other = one[number], other[number]
    times = column(one, "time")
    assert len(times) > 1 and times == pytest.approx(column(other, "time"), rel=1e-12)
    for key in keys:
        a, b = column(one, key), column(other, key)
        assert b == pytest.approx(a, rel=1e-9, abs=1e-20), key


def damping(folder, stiff, ranks):
    """Errors against the ODE: they decrease with the time step, momentum is conserved."""
    errors = []
    for cfl in (0.2, 0.1):
        athena(folder, "dust_damping3d.athinput",
               [f"time/cfl_number={cfl}", "dust/tau_s_1=" + ("0.0001" if stiff else "0.1")],
               ranks)
        with open(folder/"dust_damping3d-errs.dat") as stream:
            # Nx1 Nx2 Nx3 Ncycle, errors of the gas and the 3 species, momentum error
            row = [float(v) for v in stream.read().splitlines()[-1].split()[:9]]
        assert all(math.isfinite(v) for v in row), row
        assert row[8] < 1e-12, ("total momentum", row[8])
        errors.append(max(row[4:8]))
    assert errors[0] < 5e-5, errors
    assert errors[0]/errors[1] > 2.5, errors


def wave(folder, refinement, ranks):
    """L1 errors of the dusty wave relative to its amplitude, and the dust mass."""
    athena(folder, "dust_wave3d.athinput", [f"mesh_refinement/refinement={refinement}"], ranks)
    table = history(folder/"dust_wave3d.user.hst")
    assert column(table, "time")[-1] == pytest.approx(0.1)
    assert max(abs(v) for v in column(table, "dmass")) < 1e-11
    last = {key: column(table, key)[-1] for key in ("e_rhog", "e_ux", "e_rhod")}
    limit = 0.02 if refinement == "none" else 0.06
    assert all(0 <= v < limit for v in last.values()), last


def momentum(folder, particles, refinement, coupling, ranks, drag_solver="local"):
    """Randomly placed dust in a sound wave: gas and dust exchange momentum exactly."""
    integrator = "imex2+" if coupling == "imex" else "rk2"
    output = athena(folder, "dust_wave3d.athinput",
                    [f"dust/amr_pic={particles}", f"mesh_refinement/refinement={refinement}",
                     f"dust/coupling={coupling}", f"time/integrator={integrator}",
                     f"dust/drag_solver={drag_solver}",
                     "problem/root_placement=random", "problem/amp=0.01",
                     "output1/dt=0.02", "output2/dt=0.02"], ranks)
    if drag_solver != "local":
        assert sweeps(output) == {"dc1": 1, "dc2": 2}[drag_solver]
    gas, dust = history(folder/"dust_wave3d.hydro.hst"), history(folder/"dust_wave3d.phst")
    times = column(gas, "time")
    assert times == column(dust, "time") and len(times) == 6, times
    assert times[-1] == pytest.approx(0.1)
    gas, dust = column(gas, "1-mom"), column(dust, "mom1")
    assert abs(gas[-1] - gas[0]) > 1e-6, "no exchange"
    drift = [abs(g + d - gas[0] - dust[0]) for g, d in zip(gas, dust)]
    assert max(drift) < 1e-16, drift


def points_order(folder, drag_solver, ranks):
    """Point particles across a level boundary (instant_switch): the ratio of the changes of the
    solution when the time step is halved twice, 2 at first and 4 at second order.  dc1 comes
    near second order with small steps only; the changes with local are irregular there."""
    values = []
    for cfl in (0.3, 0.15, 0.075) if drag_solver == "local" else (0.15, 0.075, 0.0375):
        athena(folder, "dust_wave3d.athinput",
               ["dust/amr_pic=instant_switch", "mesh_refinement/refinement=static",
                "problem/root_placement=random", "problem/amp=0.001",
                f"dust/drag_solver={drag_solver}", f"time/cfl_number={cfl}"], ranks)
        gas = history(folder/"dust_wave3d.hydro.hst")
        wave = history(folder/"dust_wave3d.user.hst")
        assert column(gas, "time")[-1] == pytest.approx(0.1)
        # the momentum taken from the dust, and the gas velocity across the wave
        values.append((column(gas, "1-mom")[-1], column(wave, "e_uperp")[-1]))
    ratios = [abs(a - b)/abs(b - c) for a, b, c in zip(*values)]
    if drag_solver == "local":
        assert all(1.0 < r < 2.4 for r in ratios), ratios
    else:
        assert all(r > 2.8 for r in ratios), ratios
