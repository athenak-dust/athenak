"""
Operators and solver of the self-gravity multigrid called directly (src/pgen/unit_tests/).
"""

import pytest
from test_suite.dust.dust_utils import athena


@pytest.mark.parametrize("name", ["sg_geometry", "sg_coarse_grid", "sg_phase_update",
                                  "sg_solver_scaling", "sg_slab_window"])
def test_unit(tmp_path, name):
    out = athena(tmp_path, "ut_dust_sg.athinput", [f"problem/pgen_name={name}"])
    assert f"unit test {name}: PASS" in out
