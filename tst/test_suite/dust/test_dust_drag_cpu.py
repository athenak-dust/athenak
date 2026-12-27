"""
Drag between gas and dust, one rank (see dust_checks.py).
"""

import os
import re
import struct
import pytest
from test_suite.dust import dust_checks
from test_suite.dust.dust_utils import INPUTS, athena, column, history


@pytest.mark.parametrize("stiff", [False, True])
def test_clouds_damping(tmp_path, stiff):
    dust_checks.damping(tmp_path, stiff, ranks=1)


@pytest.mark.parametrize("refinement", ["none", "static"])
def test_clouds_wave(tmp_path, refinement):
    dust_checks.wave(tmp_path, refinement, ranks=1)


# instant_switch on a uniform mesh: point particles
@pytest.mark.parametrize("particles, refinement", [("instant_switch", "none"),
                                                   ("refinable_cloud", "none"),
                                                   ("refinable_cloud", "static")])
@pytest.mark.parametrize("coupling", ["imex", "pc2"])
def test_momentum(tmp_path, particles, refinement, coupling):
    dust_checks.momentum(tmp_path, particles, refinement, coupling, ranks=1)


# point particles on a refined mesh
@pytest.mark.parametrize("drag_solver", ["local", "dc1"])
def test_points_refined_momentum(tmp_path, drag_solver):
    dust_checks.momentum(tmp_path, "instant_switch", "static", "imex", ranks=1,
                         drag_solver=drag_solver)


@pytest.mark.parametrize("drag_solver", ["local", "dc1", "dc2"])
def test_points_refined_order(tmp_path, drag_solver):
    dust_checks.points_order(tmp_path, drag_solver, ranks=1)


def shwave(folder, arguments):
    """The shearing wave with point particles; its output and the histories of the run."""
    folder.mkdir()
    output = athena(folder, "dust_points_shwave.athinput", arguments)
    return output, [history(folder/f"dust_points_shwave.{kind}") for kind in ("hydro.hst", "phst")]


# half of the wave box: the shear moves the particles beyond the inner (x1 < 0) or outer x2 ends
HALVES = pytest.mark.parametrize("half", [["mesh/x1max=0"], ["mesh/x1min=0"]])


@HALVES
def test_points_first_step(tmp_path, half):
    """The first time step obeys the particle limit including the background shear."""
    output, _ = shwave(tmp_path/"run", half + ["time/nlim=2"])
    steps = [float(dt) for dt in re.findall(r"cycle=\d+ time=\S+ dt=(\S+)", output)]
    # cells per step at x1 = 3, half a cell (dt_cfl) allowed
    cells = [1.5*3.0*dt/(1.5/32) for dt in steps]
    assert len(cells) == 3 and all(0.45 < c < 0.55 for c in cells), cells
    output, _ = shwave(tmp_path/"small", half + ["time/nlim=2", "problem/ysw_dt0=1e-4"])
    assert float(re.search(r"cycle=0 time=\S+ dt=(\S+)", output).group(1)) == 1e-4


@pytest.mark.parametrize("coupling", ["imex", "pc2"])
def test_clouds_first_step(tmp_path, coupling):
    """The same limit for refinable clouds and for PC2 (gas alone: one cell at x1 = 3)."""
    arguments = [f"mesh/x{n}{end}={sign}3" for n in (1, 2, 3)
                 for end, sign in (("min", "-"), ("max", ""))] + ["problem/H_p_1=0.5"]
    if coupling == "pc2":
        arguments += ["dust/coupling=pc2", "time/integrator=rk2"]
    output = athena(tmp_path, "dust_shear_amr.athinput",
                    arguments + ["gravity/enabled=false", "time/nlim=1", "time/tlim=1"])
    step = float(re.search(r"cycle=0 time=\S+ dt=(\S+)", output).group(1))
    cells = 1.5*3.0*step/(6.0/32)
    assert 0.45 < cells < 0.55, cells


@HALVES
def test_points_shear_range(tmp_path, half):
    """Steps in which the shear moves the particles by up to 1.6 cells: too far for ghost
    deposits, but a gather alone may use all ghost layers, with the same result for any blocks."""
    far = half + ["dust/dt_cfl=4", "time/nlim=8", "time/tlim=1"]
    alone = far + ["dust/back_reaction=false"]
    violation = pytest.raises(AssertionError, match="DustGasDrag halo violation")
    with violation:
        shwave(tmp_path/"feedback", far)
    with violation:
        shwave(tmp_path/"two_layers", alone + ["mesh/nghost=2", "hydro/reconstruct=plm"])
    _, one = shwave(tmp_path/"one", alone)
    _, four = shwave(tmp_path/"four", alone + ["meshblock/nx2=8"])
    dust_checks.same_histories(one, four, ("ekin",), 1)


@pytest.mark.parametrize("sign", ["", "-"])
def test_points_pc2_range(tmp_path, sign):
    """Fast dust, PC2: the predicted midpoint lies up to 2.8 cells beyond a block.  Stopped with
    feedback or with two ghost layers; a gather alone finishes, the same for any blocks."""
    fast = ["dust/coupling=pc2", "time/integrator=rk2", "dust/amr_pic=instant_switch",
            f"problem/v0={sign}28", "dust/dt_cfl=8", "time/nlim=8", "time/tlim=1"]
    fast += [f"dust/epsilon_{n}=1e-4" for n in (1, 2, 3)]   # (the gas stays slow)
    alone = fast + ["dust/back_reaction=false"]

    def run(name, arguments):
        folder = tmp_path/name
        folder.mkdir()
        athena(folder, "dust_damping3d.athinput", arguments)
        with open(folder/"dust_damping3d-errs.dat") as stream:
            return [float(v) for v in stream.read().splitlines()[-1].split()[3:8]]

    violation = pytest.raises(AssertionError, match="DustGasDrag halo violation")
    with violation:
        run("feedback", fast)
    with violation:
        run("two_layers", alone + ["mesh/nghost=2", "hydro/reconstruct=plm"])
    one, two = run("one", alone + ["meshblock/nx1=16"]), run("two", alone)
    assert one[0] == 8 and two == pytest.approx(one, rel=1e-9, abs=1e-12)


# three species with stopping times from 1e-4 to 1 on an adaptive 2-D mesh
@pytest.mark.parametrize("drag_solver", ["dc1", "dc2"])
def test_points_2d_amr(tmp_path, drag_solver):
    name = "dust_points2d_amr"
    output = athena(tmp_path, f"{name}.athinput", [f"dust/drag_solver={drag_solver}"])
    assert dust_checks.sweeps(output) == {"dc1": 1, "dc2": 2}[drag_solver]
    blocks = [int(n) for n in re.findall(r"^# dust regrid .* blocks=(\d+)", output, re.M)]
    assert blocks == [28, 40, 28, 16]
    gas, dust = history(tmp_path/f"{name}.hydro.hst"), history(tmp_path/f"{name}.phst")
    times = column(gas, "time")
    assert times == column(dust, "time") and times[-1] == pytest.approx(0.1)
    mass = column(dust, "mass")
    assert max(abs(m/mass[0] - 1) for m in mass) < 1e-12
    gas, dust = column(gas, "1-mom"), column(dust, "mom1")
    assert abs(gas[-1] - gas[0]) > 1e-6, "no exchange"
    assert max(abs(g + d - gas[0] - dust[0]) for g, d in zip(gas, dust)) < 1e-14


def test_points_refined_default(tmp_path):
    """instant_switch with coupling = imex takes dc1 when no drag solver is given."""
    with open(os.path.join(INPUTS, "dust_points2d_amr.athinput")) as stream:
        lines = [line for line in stream if not line.startswith("drag_solver")]
    (tmp_path/"default.athinput").write_text("".join(lines))
    output = athena(tmp_path, str(tmp_path/"default.athinput"), ["time/nlim=2"])
    assert "# DUST_SOLVER_SUMMARY mode=dc1" in output
    assert dust_checks.sweeps(output) == 1


def particle_rows(data):
    """The particles in a restart file of one rank: their number, and where the columns start."""
    at = data.index(b"AKPRST01")
    head = struct.unpack_from("=8s6iQq", data, at)   # version, sizes, ranks, columns; bytes, n
    assert head[2] == 8 and head[4] == 1
    n, start = head[8], at + struct.calcsize("=8s6iQq") + 8
    start += 4 + struct.unpack_from("=i", data, start)[0]
    names = {"x": 0, "vx": 1, "y": 2, "vy": 3, "z": 4, "vz": 5,
             "y1": 8, "z1": 10}   # y1, z1: at the start of the step
    rows = {name: start + 8*n*row for name, row in names.items()}
    ints = start + 8*n*head[5]
    rows.update({"tag": ints + 4*n, "tag_high": ints + 4*4*n})
    return n, rows


def edit_particles(path, change):
    """Change the particles of a restart file of one rank; the number of changed ones.

    change(x, y, z) returns the new (y, z) of a particle, or None to leave it."""
    data = bytearray(path.read_bytes())
    n, rows = particle_rows(data)
    x, y, z = [struct.unpack_from(f"={n}d", data, rows[name]) for name in "xyz"]
    changed = 0
    for i in range(n):
        new = change(x[i], y[i], z[i])
        if new is not None:
            changed += 1
            for name, value in zip(("y", "z", "y1", "z1"), new + new):
                struct.pack_into("=d", data, rows[name] + 8*i, value)
    path.write_bytes(data)
    return changed


def rounding_step(path, refined, nx3, below, outward=False):
    """One step with particles at x3 = -below, some of which cross an x2 face by the shear
    (outward: only those that move from x2 > 0 and are centered there): the
    output, and the velocity of every particle after it by its tag."""
    path.mkdir()
    with open(os.path.join(INPUTS, "dust_points_shwave.athinput")) as stream:
        text = stream.read()
    text = text.replace("drag_solver = dc1", "drag_solver = dc1\namr_pic = instant_switch\n"
                        "test_drag_diagnostic_interval = 1\ntest_imex_residual_gas_cap = 1")
    text += "\n<output3>\nfile_type = rst\ndt = 100\n"
    if refined:   # the half x2 > 0
        text += ("\n<mesh_refinement>\nrefinement = static\n\n<refined_region1>\nlevel = 1\n"
                 "x1min = -3\nx1max = 3\nx2min = 0\nx2max = 0.75\nx3min = -1\nx3max = 1\n")
    (path/"rounding.athinput").write_text(text)
    athena(path, str(path/"rounding.athinput"),
           [f"mesh/nx3={nx3}", "mesh/x3min=-1", "mesh/x3max=1", "meshblock/nx2=16", "time/nlim=0"])
    start, near = path/"rst"/"dust_points_shwave.00000.rst", 0.1*1.5/32
    count = {"x3": 0, "x2 and x3": 0}

    def change(x, y, z):
        if not -0.5 < z < 0 or abs(y) > 0.375:
            return None
        if not outward and abs(x) < 1:
            count["x3"] += 1
            return y, -below
        # moved across the x2 face at 0 by the shear, centered on the other side of it
        if abs(x) > 2 and x*y > 0 and (x > 0 or not outward):
            count["x2 and x3"] += 1
            return (near if x > 0 else -near), -below
        return None

    assert edit_particles(start, change) == sum(count.values())
    assert count["x2 and x3"] > 100 and (count["x3"] > 100 or outward), count
    output = athena(path, str(start), ["time/nlim=1"], restart=True)
    data = sorted((path/"rst").glob("*.rst"))[-1]
    assert data != start
    data = data.read_bytes()
    n, rows = particle_rows(data)
    tag, high = [struct.unpack_from(f"={n}i", data, rows[name]) for name in ("tag", "tag_high")]
    v = [struct.unpack_from(f"={n}d", data, rows[name]) for name in ("vx", "vy", "vz")]
    return output, dict(zip(zip(high, tag), zip(*v)))


@pytest.mark.parametrize("refined", [False, True])
def test_points_center_rounding(tmp_path, refined):
    """Particles 2^-54 below the x3 face at 0: x3 - x3min rounds to the size of the block, but they
    are centered in its last cell.  Some also cross an x2 face by the shear.  The cells must
    hold the coupled mass of all particles."""
    output, _ = rounding_step(tmp_path/"run", refined, 32, 2.0**-54)
    errors = [float(e) for e in re.findall(r"cycle=0 stage=\d centered mass error=(\S+)", output)]
    assert len(errors) == 2 and max(abs(e) for e in errors) < 1e-12, errors
    moved = [float(e) for e in re.findall(r"cycle=0 stage=\d split momentum=(\S+)", output)]
    assert len(moved) == 2 and max(moved) < 1e-12, moved


def test_points_center_rounding_finer(tmp_path):
    """The same for a coarse block that holds x3 = 0, a face of the finer blocks beyond its x2 face:
    its particles are centered in the same finer cells as particles 2^-30 below, which do not
    round."""
    edge, near = [rounding_step(tmp_path/name, True, 16, below, outward=True)[1]
                  for name, below in (("edge", 2.0**-54), ("near", 2.0**-30))]
    assert len(edge) == 32*32*16 and edge.keys() == near.keys()
    assert max(abs(p - q) for tag in edge for p, q in zip(edge[tag], near[tag])) < 1e-7
