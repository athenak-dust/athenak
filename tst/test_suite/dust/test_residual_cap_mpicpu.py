"""
Default of the cap on the gas response to the IMEX residual: 5 with drag_solver = dc1 or
dc2, off with local.  It is stored in the restart file; a restart file of a dc1 / dc2 run
without it keeps 1.
"""

import re
import pytest
from test_suite.dust.dust_utils import athena, history

NAME = "dust_shear_amr"
KEY = "test_imex_residual_gas_cap"
SHORT = ["gravity/enabled=false", "time/nlim=3"]


def cap(output):
    """The value printed at start-up and where it comes from (None: off)."""
    note = rf"^# NOTE \(dust\): {KEY} = (\S+) \((.*?)\): the gas takes"
    found = re.findall(note, output, re.M)
    assert len(found) <= 1
    return (float(found[0][0]), found[0][1]) if found else None


def last_rst(folder):
    files = (folder/"rst").glob(f"{NAME}.*.rst")
    return max(files, key=lambda f: int(f.name.split(".")[1]))


def go_on(folder, name, rst, nlim, arguments=()):
    """Restart in a new folder: the cap, last row of the gas history, the folder."""
    new = folder/name
    new.mkdir()
    arguments = [f"time/nlim={nlim}"] + list(arguments)
    output = athena(new, str(rst), arguments, 4, restart=True)
    assert f"cycle={nlim} " in output
    return cap(output), history(new/f"{NAME}.hydro.hst")[1][-1], new


@pytest.mark.parametrize("particles", ["refinable_cloud", "instant_switch"])
def test_restart_keeps_the_rule(tmp_path, particles):
    start = tmp_path/"start"
    start.mkdir()
    output = athena(start, f"{NAME}.athinput", SHORT + [f"dust/amr_pic={particles}"], 4)
    assert cap(output) == (5.0, "the default with drag_solver = dc1 / dc2")
    first, _, folder = go_on(tmp_path, "first", last_rst(start), 6)
    second, _, _ = go_on(tmp_path, "second", last_rst(folder), 9)
    assert first[0] == second[0] == 5.0
    assert "restart file" in first[1] and "restart file" in second[1]
    # a file without the key, as older versions wrote it
    data = last_rst(start).read_bytes()
    assert data.count(KEY.encode()) == 1
    older = tmp_path/"older.rst"
    older.write_bytes(data.replace(KEY.encode(), b"x" + KEY.encode()[1:]))
    kept, end_kept, folder = go_on(tmp_path, "kept", older, 6)
    assert kept[0] == 1.0 and "stores no" in kept[1]
    again, _, _ = go_on(tmp_path, "again", last_rst(folder), 9)
    assert again[0] == 1.0
    ends = {}
    for value in (1, 5):
        given = tmp_path/f"cap{value}.athinput"
        given.write_text(f"<dust>\n{KEY} = {value}\n")
        add = ["-i", str(given)]
        found, ends[value], _ = go_on(tmp_path, f"given{value}", older, 6, add)
        assert found == (value, "given")
    assert end_kept == ends[1] != ends[5]


def test_given_on_the_command_line(tmp_path):
    """A given value stays given in the restart files, also if it equals the default."""
    start = tmp_path/"start"
    start.mkdir()
    athena(start, f"{NAME}.athinput", SHORT, 4)
    rst = last_rst(start)
    ends = {}
    for value in (1, 5):
        local = ["dust/drag_solver=local", f"dust/{KEY}={value}"]
        first, _, folder = go_on(tmp_path, f"local{value}", rst, 6, local)
        second, ends[value], _ = go_on(tmp_path, f"next{value}", last_rst(folder), 9)
        assert first == second == (value, "given")
    assert ends[1] != ends[5]
    # a stored default does not act with local; back with dc2 it does
    off, _, folder = go_on(tmp_path, "local", rst, 6, ["dust/drag_solver=local"])
    assert off is None
    back, _, _ = go_on(tmp_path, "back", last_rst(folder), 9, ["dust/drag_solver=dc2"])
    assert back[0] == 5.0


def test_where_it_applies(tmp_path):
    # local: the mass share, unless the cap is given
    local = athena(tmp_path, f"{NAME}.athinput", SHORT + ["dust/drag_solver=local"], 4)
    assert cap(local) is None
    # a PC2 run stores no cap; continued with the implicit coupling it takes the default
    start = tmp_path/"pc2"
    start.mkdir()
    pc2 = ["dust/coupling=pc2", "time/integrator=rk2"]
    assert cap(athena(start, f"{NAME}.athinput", SHORT + pc2, 4)) is None
    found, _, _ = go_on(tmp_path, "imex", last_rst(start), 6,
                        ["dust/coupling=imex", "time/integrator=imex2+"])
    assert found[0] == 5.0
    # the whole impulse to the gas: a given cap is not used
    given = tmp_path/"mirror.athinput"
    given.write_text(f"<dust>\n{KEY} = 5\ntest_imex_consistent_gas = false\n")
    imex = ["-i", str(given), "dust/coupling=imex", "time/integrator=imex2+"]
    found, _, _ = go_on(tmp_path, "mirror", last_rst(start), 6, imex)
    assert found is None
