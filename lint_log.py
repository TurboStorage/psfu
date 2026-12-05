"""Log-only ruff lint (FBP1 step 3c). Prints findings and always exits 0, so it never fails a check."""
import subprocess
import sys

CMD = [sys.executable, "-m", "ruff", "check", "--exit-zero", "--no-cache", "--config", "ruff-lint.toml", "--statistics", "."]
result = subprocess.run(CMD, check=False)
print(f"lint_log: ruff exit {result.returncode} (log-only; this script always exits 0)")
sys.exit(0)
