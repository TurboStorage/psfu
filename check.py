"""Local check for PS-FU: runs an allowlist of the existing pytest files that use fixtures and temp folders only.

PS-FU already has a suite in psfu/tests. Most of it touches devices, fio, sysfs, procfs, subprocess or installers
(see the rules test-drives-free and safe-test-targets), so this check runs only the files listed in FIXTURE_ONLY.
Each one was read and confirmed to use no device, no subprocess and no download. Add a file here only after reading it.
Run from the repo root:
    python check.py
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

FIXTURE_ONLY = [
    "psfu/tests/test_confidence.py",
    "psfu/tests/test_batch.py",
    "psfu/tests/test_replay.py",
    "psfu/tests/test_kernel_classifier.py",
    "psfu/tests/test_reports_markdown.py",
    "psfu/tests/test_power_budget.py",
]


def main() -> int:
    cmd = [sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "-q", *FIXTURE_ONLY]
    rc = subprocess.call(cmd, cwd=ROOT)
    subprocess.call([sys.executable, "lint_log.py"], cwd=ROOT)
    return rc


if __name__ == "__main__":
    sys.exit(main())
