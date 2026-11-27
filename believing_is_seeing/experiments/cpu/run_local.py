"""Run a CPU analysis of this folder on the per-item tables in the repository.

The analyses were written for Colab, where a job runner set their parameters as
global variables and the result files sat on Drive. This script copies the tables
into a temporary folder laid out the same way and sets the parameters the same way.

    python run_local.py RQ_rule ONLY=
    python run_local.py util_rulecmp

Parameters are NAME=value pairs. Outputs are written to the temporary folder,
whose path is printed at the end.
"""

import os
import runpy
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PER_ITEM = HERE.parents[1] / "results" / "per_item"


def main():
    name, *settings = sys.argv[1:]
    drive = Path(tempfile.mkdtemp(prefix="arbitration_"))
    root = drive / "vlm-geometry-arbitration"
    shutil.copytree(PER_ITEM, root / "data" / "runs" / "X_arch")
    os.environ["FD_ROOT"] = str(root)
    parameters = dict(setting.split("=", 1) for setting in settings)
    runpy.run_path(str(HERE / f"{name}.py"), init_globals={"ROOT": str(drive), **parameters})
    print(f"\noutputs are under {root / 'data' / 'runs'}")


if __name__ == "__main__":
    main()
