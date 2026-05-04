"""Wrapper to run main.py with PYTHONUTF8 set."""
import os
os.environ["PYTHONUTF8"] = "1"
os.environ["PYTHONFAULTHANDLER"] = "1"

from main import main
main()
