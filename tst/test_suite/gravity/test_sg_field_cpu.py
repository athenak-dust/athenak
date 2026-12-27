"""
Static self-gravity fields with known solutions and the shearing wave with AMR, one rank (see
sg_checks.py).
"""

import pytest
from test_suite.gravity import sg_checks


def test_periodic(tmp_path):
    sg_checks.periodic(tmp_path, ranks=1)


# 24 and 40 cells: 3 and 5 root patches per axis, not powers of two
@pytest.mark.parametrize("sizes", [(16, 32), (24, 40)])
def test_slab(tmp_path, sizes):
    sg_checks.slab(tmp_path, sizes, ranks=1)


def test_shearing_wave_amr(tmp_path):
    sg_checks.shearing_wave_amr(tmp_path, ranks=1)
