"""
Operators and solver of the self-gravity multigrid called directly, three ranks
(src/pgen/unit_tests/; sg_geometry is serial).
"""

import re
import pytest
from test_suite.dust.dust_utils import athena


def unit(folder, name, *arguments):
    out = athena(folder, "ut_dust_sg.athinput", [f"problem/pgen_name={name}", *arguments], 3)
    assert f"unit test {name}: PASS" in out
    return out


@pytest.mark.parametrize("name", ["sg_coarse_grid", "sg_solver_scaling", "sg_slab_window"])
def test_unit(tmp_path, name):
    unit(tmp_path, name)


def test_projection_fusion(tmp_path):
    """The fused MPI reductions change no bit of the V-cycle; the test probe refuses them."""
    states = []
    for fuse, expected in (("0", 0), ("1", 1), ("probe_test", 0)):
        out = unit(tmp_path, "sg_phase_update", f"problem/project_fuse={fuse}",
                   f"problem/expect_fusion={expected}")
        found = re.findall(r"state hash (\w+)", out)
        assert len(found) == 1, found
        states += found
    assert len(set(states)) == 1, states
