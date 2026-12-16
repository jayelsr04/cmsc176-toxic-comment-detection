# Makes the repo root importable in tests (src.*, tests.stubs), however pytest is launched.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
