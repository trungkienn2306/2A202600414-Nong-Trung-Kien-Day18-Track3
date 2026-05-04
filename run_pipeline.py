"""Runner script - runs main.py and captures output to file."""
import subprocess
import sys
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

env = os.environ.copy()
env["PYTHONUTF8"] = "1"

python = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".venv", "Scripts", "python.exe")

with open("run_output.txt", "w", encoding="utf-8") as f:
    result = subprocess.run(
        [python, "-u", "main.py"],
        stdout=f,
        stderr=f,
        env=env,
        text=True,
        encoding="utf-8",
    )

print(f"Exit code: {result.returncode}")
