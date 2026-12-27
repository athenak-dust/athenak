"""
Helpers of the dust and self-gravity tests: run AthenaK in a folder of its own (pytest's
tmp_path) with the output captured, and read the output files.  run_test_suite.py starts the
tests in tst/build/src, the folder of the executable.
"""

import math
import os
import re
from subprocess import run as run_process

HERE = os.path.dirname(os.path.abspath(__file__))
LOG_FILE_PATH = os.path.join(HERE, "..", "..", "test_log.txt")
INPUTS = os.path.normpath(os.path.join(HERE, "..", "..", "inputs"))


def athena(folder, inputfile, arguments=(), ranks=1, restart=False, timeout=900):
    """Run athena in the folder with a file of tst/inputs, or a restart file in the folder.

    Returns its output; fails with the end of the output if the run fails."""
    source = ["-r", inputfile] if restart else ["-i", os.path.join(INPUTS, inputfile)]
    command = [os.path.abspath("athena")] + source + list(arguments)
    if ranks > 1:
        command = ["mpirun", "-np", str(ranks)] + command
    result = run_process(command, cwd=folder, capture_output=True, text=True,
                         errors="replace", timeout=timeout)
    with open(LOG_FILE_PATH, "a") as log:
        log.write(" ".join(command) + "\n" + result.stdout + result.stderr)
    assert result.returncode == 0, (
        " ".join(command) + "\n" + result.stdout[-3000:] + result.stderr[-1000:]
    )
    return result.stdout


def history(path):
    """Column numbers by label, and the rows (all finite), of a history file."""
    labels, rows = {}, []
    with open(path) as stream:
        for line in stream:
            if line.startswith("#"):
                for number, label in re.findall(r"\[(\d+)\]=(\S+)", line):
                    labels[label] = int(number) - 1
            elif line.strip():
                rows.append([float(v) for v in line.split()])
    assert rows, f"{path}: no rows"
    return labels, rows


def column(table, label):
    """One column of history(), checked to be finite."""
    labels, rows = table
    values = [row[labels[label]] for row in rows]
    assert all(math.isfinite(v) for v in values), (label, values)
    return values


def bin_data(path):
    """The data of a binary output, without the header that carries the input parameters."""
    with open(path, "rb") as stream:
        raw = stream.read()
    size = re.search(rb"header offset=(\d+)\n", raw)
    return raw[size.end() + int(size.group(1)):]
