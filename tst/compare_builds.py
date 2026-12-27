#!/usr/bin/env python3
"""
Compare two AthenaK executables on the dust and self-gravity test problems, bit for bit.

Run it before merging a change that must not alter results:

  python compare_builds.py --base OLD/athena --new NEW/athena --scratch DIR [--cases sg ...]

Both executables (CPU, MPI, double precision) run the same input files (tst/inputs of this
checkout); the history files, the data of the binary outputs and the self-gravity diagnostics
must be identical.  --add dust/key=value sets a key in the input of the new executable only, to
check that a key at its neutral value changes nothing (cases without its block are left out).
DIR must be new or empty and outside the checkout.  About three minutes with four cores.
"""

import argparse
import pathlib
import re
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
PC2 = ["dust/coupling=pc2", "time/integrator=rk2"]
CASES = {   # name: (input file, ranks, command-line changes)
    "points_wave_imex": ("dusty_wave", 1, []),
    "points_wave_pc2": ("dusty_wave", 1, PC2),
    "points_shear": ("dust_points_shear", 4, []),
    "clouds_damping": ("dust_damping3d", 2, []),
    "clouds_wave_smr": ("dust_wave3d", 2, ["mesh_refinement/refinement=static"]),
    "clouds_2d_amr": ("dust_nsh2d_amr", 4, []),
    "clouds_shear_amr_sg_imex": ("dust_shear_amr", 4, []),
    "clouds_shear_amr_sg_pc2": ("dust_shear_amr", 4, PC2),
    "sg_periodic": ("sg_poisson", 4, []),
    "sg_slab": ("sg_slab", 4, []),
    "sg_shear_amr": ("sg_shear_amr", 4, []),
}


def data(path):
    """The results in an output file, without headers that carry the input parameters."""
    raw = path.read_bytes()
    if path.suffix == ".bin":
        size = re.search(rb"header offset=(\d+)\n", raw)
        return raw[size.end() + int(size.group(1)):]
    return b"\n".join(line for line in raw.split(b"\n") if not line.startswith(b"#"))


def with_key(text, item):
    """The input file with block/key=value set (replaced or added); None without the block."""
    target, value = item.split("=", 1)
    block, key = target.split("/", 1)
    lines, inside, done = [], False, False
    for line in text.splitlines():
        name = line.split("#")[0].strip()
        if name.startswith("<"):
            inside = name == f"<{block}>"
            lines.append(line)
            if inside and not done:
                lines.append(f"{key} = {value}")
                done = True
        elif not (inside and name.split("=")[0].strip() == key):
            lines.append(line)
    return "\n".join(lines) + "\n" if done else None


def run(binary, folder, text, ranks, changes, mpiexec):
    """Run one case; return the results by file name, None if the run failed."""
    folder.mkdir(parents=True)
    (folder/"input.athinput").write_text(text)
    command = mpiexec.split() + ["-np", str(ranks), str(binary), "-i", "input.athinput"]
    with (folder/"log.txt").open("w") as log:
        code = subprocess.run(command + changes, cwd=folder, stdout=log,
                              stderr=subprocess.STDOUT).returncode
    log = (folder/"log.txt").read_text(errors="replace")
    if code != 0:
        return None
    files = [p for p in folder.rglob("*") if p.suffix in (".hst", ".phst", ".bin", ".dat")]
    results = {str(p.relative_to(folder)): data(p) for p in files}
    lines = [x for x in log.splitlines() if x.startswith("# SELF_GRAVITY_WAVE")]
    if lines:
        results["diagnostics"] = "\n".join(lines).encode()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=pathlib.Path, required=True)
    parser.add_argument("--new", type=pathlib.Path, required=True)
    parser.add_argument("--scratch", type=pathlib.Path, required=True)
    parser.add_argument("--cases", nargs="*", default=[""],
                        help="run the cases whose names contain one of these strings")
    parser.add_argument("--add", action="append", default=[], metavar="block/key=value",
                        help="extra input key for the new executable")
    parser.add_argument("--mpiexec", default="mpirun")
    args = parser.parse_args()
    scratch = args.scratch.resolve()
    if scratch == ROOT or ROOT in scratch.parents:
        parser.error("--scratch must be outside the checkout")
    if scratch.exists() and any(scratch.iterdir()):
        parser.error("--scratch must be new or empty")
    names = [n for n in CASES if any(c in n for c in args.cases)]
    if not names:
        parser.error("no such case; the cases are " + ", ".join(CASES))
    failed = compared = 0
    for name in names:
        inputfile, ranks, changes = CASES[name]
        text = (ROOT/"tst"/"inputs"/f"{inputfile}.athinput").read_text()
        changed = text
        for item in args.add:
            changed = changed and with_key(changed, item)
        if changed is None:
            print(f"{name:26s} left out: its input has no block for the key of --add")
            continue
        added = [item.split("=", 1)[0] for item in args.add]
        kept = [c for c in changes if c.split("=", 1)[0] not in added]   # --add has priority
        start = time.monotonic()
        base = run(args.base.resolve(), scratch/name/"base", text, ranks, changes, args.mpiexec)
        new = run(args.new.resolve(), scratch/name/"new", changed, ranks, kept, args.mpiexec)
        log = (scratch/name/"new"/"log.txt").read_text(errors="replace")
        unused = [item for item in args.add if re.search(
            r"input parameter <{}>/{} = .* was not used".format(
                *map(re.escape, item.split("=", 1)[0].split("/", 1))), log)]
        if base is None or new is None:
            verdict = "FAILED TO RUN: " + ("base" if base is None else "new")
        elif unused:
            verdict = "KEY NOT READ BY THE NEW EXECUTABLE: " + ", ".join(unused)
        elif not base:
            verdict = "NO RESULTS TO COMPARE"
        else:
            differ = sorted(f for f in base.keys() | new.keys() if base.get(f) != new.get(f))
            verdict = "DIFFERENT: " + ", ".join(differ) if differ else "identical"
        compared += 1
        failed += verdict != "identical"
        print(f"{name:26s} {time.monotonic()-start:6.1f} s  {len(base or {}):2d} results  "
              f"{verdict}", flush=True)
    print(f"{compared - failed} of {compared} cases identical")
    failed += compared == 0
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
