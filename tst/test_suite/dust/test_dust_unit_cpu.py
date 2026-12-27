"""
Integer arithmetic of the particle tags and counts (src/pgen/unit_tests/).
"""

import pytest
from test_suite.dust.dust_utils import athena


@pytest.mark.parametrize("name", ["dust_refine_tags", "particle_counts"])
def test_unit(tmp_path, name):
    out = athena(tmp_path, "ut_dust_sg.athinput", [f"problem/pgen_name={name}"])
    assert f"unit test {name}: PASS" in out
