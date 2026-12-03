"""Check that a built wheel holds the package modules and dist-info files and nothing else.

The wheel must hold only the package modules and its dist-info files (including
LICENSE), never tests, docs, benchmarks, or scripts.

usage:
    python scripts/check_wheel.py dist/goodfire_inference-<version>-py3-none-any.whl
"""

from __future__ import annotations

import sys
import zipfile

MODULES = (
    "__init__.py",
    "_common.py",
    "_hf.py",
    "api.py",
    "covariance.py",
    "manifest.py",
    "meanmax_window.py",
    "mmp.py",
    "pooled.py",
    "probe_file.py",
    "rolling_mean.py",
    "py.typed",
)
DIST_INFO = ("METADATA", "WHEEL", "RECORD", "licenses/LICENSE")


def check(wheel_path: str) -> list[str]:
    names = set(zipfile.ZipFile(wheel_path).namelist())
    dist_info = {n.split("/", 1)[0] for n in names if n.endswith(".dist-info/METADATA")}
    if len(dist_info) != 1:
        return [f"expected one dist-info directory, got {sorted(dist_info)}"]
    (info,) = dist_info
    expected = {f"goodfire_inference/{module}" for module in MODULES}
    expected |= {f"{info}/{name}" for name in DIST_INFO}
    if names != expected:
        return [f"unexpected wheel contents: {sorted(names ^ expected)}"]
    return []


def main() -> None:
    (wheel_path,) = sys.argv[1:]
    problems = check(wheel_path)
    if problems:
        sys.exit("wheel check failed:\n" + "\n".join(problems))
    print(f"{wheel_path}: contents ok")


if __name__ == "__main__":
    main()
