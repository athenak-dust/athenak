"""Restart of a dust run on another number of MPI ranks: per-rank restart records.

Every rank writes its own particle time step and its own split, coarsening and resampling
counters in its section of the restart file.  A restart on another number of ranks must
take the smallest time step of all sections and keep the sums of the counters.
"""

import re
import struct
import pytest
from test_suite.dust.dust_utils import athena

MAGIC = b"AKPRST01"
# magic; version, sizes of Real and int, ranks, columns (2); bytes of the section, particles
HEAD = "=8s6iQq"
RECORD = "=16si"  # name, bytes
COUNTERS = {"split": (1, 2, 3), "coarsen_n": (0, 1, 2, 3), "resample": (1,)}


def _sections(data):
    """The particle sections of a restart file: time step, its place, and the counters."""
    at, out, ranks = data.index(MAGIC), [], 1
    while len(out) < ranks:   # (the data of self-gravity may follow)
        head = struct.unpack_from(HEAD, data, at)
        assert head[0] == MAGIC
        ranks = head[4]
        real = {4: "=f", 8: "=d"}[head[2]]
        size, place = head[7], at + struct.calcsize(HEAD)
        assert size > struct.calcsize(HEAD) and at + size <= len(data)
        step = struct.unpack_from(real, data, place)[0]
        pos = place + struct.calcsize(real)
        end = pos + 4 + struct.unpack_from("=i", data, pos)[0]
        pos += 4
        records = {}
        while pos < end:
            name, length = struct.unpack_from(RECORD, data, pos)
            name = name.rstrip(b"\0").decode()
            pos += struct.calcsize(RECORD)
            if name in COUNTERS:
                records[name] = (pos, struct.unpack_from(f"={length//8}Q", data, pos))
            pos += length
        assert set(records) == set(COUNTERS)
        out.append({"step": step, "place": place, "real": real, "records": records})
        at += size
    return out


def _sums(sections):
    """The counters summed over the sections."""
    return {(name, c): sum(s["records"][name][1][c] for s in sections)
            for name, used in COUNTERS.items() for c in used}


def _last_rst(folder):
    """The restart file with the highest number."""
    files = (folder/"rst").glob("dust_shear_amr.*.rst")
    return max(files, key=lambda f: int(f.name.split(".")[1]))


def test_restart_other_ranks(tmp_path):
    """Four ranks write; two ranks restart from sections with planted values."""
    # a small particle CFL number: the particles set the time step of the mesh
    athena(tmp_path, "dust_shear_amr.athinput", ["time/nlim=5", "dust/dt_cfl=0.005"], 4)
    data = bytearray(_last_rst(tmp_path).read_bytes())
    sections = _sections(data)
    assert len(sections) == 4
    # section 0 must not hold the smallest time step; counters that differ by section
    smallest = min(s["step"] for s in sections[1:])
    struct.pack_into(sections[0]["real"], data, sections[0]["place"],
                     1.5*max(s["step"] for s in sections))
    for k, section in enumerate(sections):
        for name, used in COUNTERS.items():
            for c in used:
                struct.pack_into("=Q", data, section["records"][name][0] + 8*c,
                                 10**k*(c + 1))
    planted = _sums(_sections(data))
    (tmp_path/"changed.rst").write_bytes(data)

    # no cycle: the file written at the end holds the counters as they were read
    folder = tmp_path/"counters"
    folder.mkdir()
    output = athena(folder, "../changed.rst", ["time/nlim=5"], 2, restart=True)
    assert "(sorted by block)" in output
    after = _sections(_last_rst(folder).read_bytes())
    assert len(after) == 2
    assert _sums(after) == planted

    # one cycle: its time step
    folder = tmp_path/"step"
    folder.mkdir()
    output = athena(folder, "../changed.rst", ["time/nlim=6"], 2, restart=True)
    first = float(re.search(r"cycle=5 time=\S+ dt=(\S+)", output).group(1))
    assert first == pytest.approx(smallest, rel=1e-5)
