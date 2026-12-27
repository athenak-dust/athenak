"""
Static self-gravity fields with known solutions and the shearing wave with AMR, two and four
ranks (see sg_checks.py).
"""

import pytest
from test_suite.gravity import sg_checks


@pytest.mark.parametrize("ranks", [2, 4])
def test_periodic(tmp_path, ranks):
    sg_checks.periodic(tmp_path, ranks)


# 24 and 40 cells: 3 and 5 root patches per axis, not powers of two
@pytest.mark.parametrize("sizes", [(16, 32), (24, 40)])
@pytest.mark.parametrize("ranks", [2, 4])
def test_slab(tmp_path, sizes, ranks):
    sg_checks.slab(tmp_path, sizes, ranks)


@pytest.mark.parametrize("ranks", [2, 4])
def test_shearing_wave_amr(tmp_path, ranks):
    sg_checks.shearing_wave_amr(tmp_path, ranks)
