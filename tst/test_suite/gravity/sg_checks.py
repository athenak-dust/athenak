"""
Checks of the self-gravity multigrid (<gravity>), used on one and on several ranks: static
fields with known solutions, and the self-gravitating shearing wave with adaptive refinement.
"""

import json
import math
import pytest
from test_suite.dust.dust_utils import athena, bin_data, column, history


def diagnostics(folder, inputfile, arguments, ranks):
    """Run a self_gravity_wave problem and return its line of diagnostics."""
    output = athena(folder, inputfile, arguments, ranks)
    tag = "# SELF_GRAVITY_WAVE "
    rows = [json.loads(line[len(tag):]) for line in output.splitlines() if line.startswith(tag)]
    assert len(rows) == 1
    assert rows[0]["residual"] < 2e-9, rows[0]
    return rows[0]


def convergence(folder, inputfile, dims, sizes, order, ranks):
    """Errors of potential and acceleration against the solution at two resolutions."""
    results = []
    for n in sizes:
        own = folder/str(n)
        own.mkdir()
        results.append(diagnostics(own, inputfile,
                                   [f"mesh/nx{d}={n}" for d in range(1, dims + 1)], ranks))
        frames = sorted((own/"bin").iterdir())
        assert frames and any(bin_data(frames[-1])), "no gravity output"
    coarse, fine = results
    for key in ("phi_l2", "acceleration_l2"):
        measured = math.log(coarse[key]/fine[key])/math.log(sizes[1]/sizes[0])
        assert measured > order, (key, coarse[key], fine[key], measured)
    return fine


def periodic(folder, ranks):
    """2-D periodic box with a refined center."""
    fine = convergence(folder, "sg_poisson.athinput", 2, (16, 32), 1.7, ranks)
    assert fine["phi_l2"] < 2e-6, fine


def slab(folder, sizes, ranks):
    """3-D slab, isolated in x3, with a refined corner; the mean gravity must be right."""
    fine = convergence(folder, "sg_slab.athinput", 3, sizes, 1.5, ranks)
    assert fine["acceleration_relative_l2"] < 3e-4, fine


def shearing_wave_reference(time):
    """RK4 integration of the linear shearing-wave equations: density and velocities."""
    def derivative(t, y):
        kx, ky = 2*math.pi*(1 + 1.5*t), 2*math.pi
        c = 1 - 50/(kx*kx + ky*ky)
        d, u, v, w = y
        return (-1j*(kx*u + ky*v), 2*v - 1j*kx*c*d, -.5*u - 1j*ky*c*d, 0j)

    y = [1e-5 + 0j, 0j, 0j, 0j]
    steps = max(1, math.ceil(time/1e-5))
    dt = time/steps
    for n in range(steps):
        t = n*dt
        k1 = derivative(t, y)
        k2 = derivative(t + dt/2, [v + dt*k/2 for v, k in zip(y, k1)])
        k3 = derivative(t + dt/2, [v + dt*k/2 for v, k in zip(y, k2)])
        k4 = derivative(t + dt, [v + dt*k for v, k in zip(y, k3)])
        y = [v + dt*(a + 2*b + 2*c + d)/6 for v, a, b, c, d in zip(y, k1, k2, k3, k4)]
    return y


def shearing_wave_amr(folder, ranks):
    """Gas in a shearing box; the mesh refines and coarsens while the wave shears."""
    name = "gravity_shear_amr"
    last = diagnostics(folder, "sg_shear_amr.athinput", [], ranks)
    assert last["time"] == pytest.approx(0.064)
    measured = [complex(last["density_mode_cos"], -last["density_mode_sin"])]
    for d in (1, 2, 3):
        mode = f"momentum{d}_over_rho0_mode_"
        measured.append(complex(last[mode + "cos"], -last[mode + "sin"]))
    reference = shearing_wave_reference(last["time"])
    error = math.sqrt(sum(abs(x - y)**2 for x, y in zip(measured, reference)))/1e-5
    assert error < 2e-3, error
    table = history(folder/f"{name}.user.hst")
    mass, count = column(table, "mass"), column(table, "blocks")
    # native history labels are cut to ten characters
    mixed = column(table, next(label for label in table[0] if label.startswith("oa_mixed")))
    assert max(abs(m/mass[0] - 1) for m in mass) < 1e-12
    assert max(count) > count[0] and count[-1] == count[0], count
    assert max(mixed) > 0, "no orbital advection across a level boundary"
    # restarted while the mesh is refined, the run repeats itself up to the solver tolerance
    # (the first guess of the potential differs); the amplitude is 1e-5
    again = folder/"again"
    again.mkdir()
    athena(again, f"../rst/{name}.00002.rst", ranks=ranks, restart=True)
    labels, rows = history(again/f"{name}.user.hst")
    times = column((labels, rows), "time")
    assert labels == table[0] and len(times) == 16, (labels, times)
    assert times == pytest.approx(column(table, "time")[-16:], abs=1e-12)
    for row, same in zip(rows, table[1][-16:]):
        assert len(row) == len(same) == len(labels)
        assert all(abs(x - y) < 1e-14 for x, y in zip(row, same)), (row, same)
