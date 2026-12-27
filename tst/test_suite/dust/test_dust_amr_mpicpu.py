"""
Adaptive refinement with 3-D refinable clouds or point particles, self-gravity and shear-periodic
boundaries: the mesh refines and coarsens across the shearing faces, the dust mass is conserved,
and a restart in between repeats the run exactly.  And three species in a 2-D box with two refined levels.
"""

import re
import struct
import pytest
from test_suite.dust import dust_checks
from test_suite.dust.dust_utils import athena, bin_data, column, history


def blocks(output):
    """MeshBlocks after every regrid."""
    return [int(n) for n in re.findall(r"^# dust regrid .* blocks=(\d+)", output, re.M)]


def check_mass(table, tlim):
    assert column(table, "time")[-1] == pytest.approx(tlim)
    mass = column(table, "mass")
    assert max(abs(m/mass[0] - 1) for m in mass) < 1e-12


@pytest.mark.parametrize("particles", ["refinable_cloud", "instant_switch"])
def test_shear_amr_restart(tmp_path, particles):
    name = "dust_shear_amr"
    output = athena(tmp_path, f"{name}.athinput", [f"dust/amr_pic={particles}"], ranks=4)
    assert blocks(output) == [22, 36, 22, 8]
    check_mass(history(tmp_path/f"{name}.phst"), 0.009)
    # from t = 0.004, between the two coarsenings and before R
    again = tmp_path/"again"
    again.mkdir()
    output = athena(again, f"../rst/{name}.00001.rst", ranks=4, restart=True)
    assert blocks(output)[-1] == 8
    for kind in ("phst", "hydro.hst", "user.hst"):
        full, part = [history(folder/f"{name}.{kind}")[1] for folder in (tmp_path, again)]
        assert len(part) >= 9, (kind, len(part))
        assert part == full[-len(part):], kind
    frames = sorted(path.name for path in (again/"bin").iterdir())
    assert len(frames) == 2, frames   # t = 0.008 and the end
    for frame in frames:
        assert bin_data(again/"bin"/frame) == bin_data(tmp_path/"bin"/frame), frame


def test_nsh2d_amr(tmp_path):
    output = athena(tmp_path, "dust_nsh2d_amr.athinput", ranks=4)
    assert blocks(output) == [28, 112, 28, 16]
    check_mass(history(tmp_path/"dust_nsh2d_amr.phst"), 0.12)


def rank_particles(path):
    """Particles of every rank, from the headers of the particle sections of a restart file."""
    data, counts, ranks = path.read_bytes(), [], 1
    at = data.index(b"AKPRST01")
    while len(counts) < ranks:   # magic; version, sizes, ranks, columns; bytes, particles
        head = struct.unpack_from("=8s6iQq", data, at)
        assert head[0] == b"AKPRST01"
        ranks = head[4]
        counts.append(head[8])
        at += head[7]
    return counts


def test_points_rank_without_particles(tmp_path):
    """A thin dust layer just below a block boundary: after the regrid a rank has no particles,
    but deposits of its neighbors reach its cells.  The results are those of one rank."""
    name = "dust_shear_amr"
    results = {}
    for ranks in (1, 4):
        folder = tmp_path/str(ranks)
        folder.mkdir()
        output = athena(folder, f"{name}.athinput",
                        ["dust/amr_pic=instant_switch", "dust/drag_solver=dc2",
                         "gravity/enabled=false", "mesh/x3min=-0.0455", "mesh/x3max=0.0545",
                         "problem/H_p_1=0.001"], ranks=ranks)
        assert dust_checks.sweeps(output) == 2
        check_mass(history(folder/f"{name}.phst"), 0.009)
        results[ranks] = history(folder/f"{name}.hydro.hst")
        if ranks > 1:
            assert 0 in rank_particles(folder/"rst"/f"{name}.00001.rst")
    dust_checks.same_histories([results[1]], [results[4]], ("1-KE", "2-KE", "3-KE"), 0)
