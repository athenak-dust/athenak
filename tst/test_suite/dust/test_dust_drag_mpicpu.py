"""
Drag between gas and dust, two ranks (see dust_checks.py).
"""

import pytest
from test_suite.dust import dust_checks
from test_suite.dust.dust_utils import athena, column, history


@pytest.mark.parametrize("stiff", [False, True])
def test_clouds_damping(tmp_path, stiff):
    dust_checks.damping(tmp_path, stiff, ranks=2)


@pytest.mark.parametrize("refinement", ["none", "static"])
def test_clouds_wave(tmp_path, refinement):
    dust_checks.wave(tmp_path, refinement, ranks=2)


# instant_switch on a uniform mesh: point particles
@pytest.mark.parametrize("particles, refinement", [("instant_switch", "none"),
                                                   ("refinable_cloud", "none"),
                                                   ("refinable_cloud", "static")])
@pytest.mark.parametrize("coupling", ["imex", "pc2"])
def test_momentum(tmp_path, particles, refinement, coupling):
    dust_checks.momentum(tmp_path, particles, refinement, coupling, ranks=2)


# point particles on a refined mesh
@pytest.mark.parametrize("drag_solver", ["local", "dc1"])
def test_points_refined_momentum(tmp_path, drag_solver):
    dust_checks.momentum(tmp_path, "instant_switch", "static", "imex", ranks=2,
                         drag_solver=drag_solver)


@pytest.mark.parametrize("drag_solver", ["local", "dc1"])
def test_points_shear_blocks(tmp_path, drag_solver):
    """A box in which the shear moves the center cells of many particles beyond the x2 faces of
    their blocks: the results do not depend on the size of the blocks and the number of ranks."""
    tables = []
    for ranks, nx2 in ((1, 32), (4, 8)):
        folder = tmp_path/str(ranks)
        folder.mkdir()
        athena(folder, "dust_points_shwave.athinput",
               [f"dust/drag_solver={drag_solver}", f"meshblock/nx2={nx2}"], ranks)
        tables.append([history(folder/f"dust_points_shwave.{kind}")
                       for kind in ("hydro.hst", "phst")])
        assert column(tables[-1][0], "time")[-1] == pytest.approx(0.05)
    dust_checks.same_histories(*tables, ("1-KE", "2-KE"), 0)
    dust_checks.same_histories(*tables, ("ekin",), 1)
