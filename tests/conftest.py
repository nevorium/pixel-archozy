import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Mode demo untuk test: tidak memuat model asli.
os.environ.setdefault("ARCHOZY_DEMO", "1")
os.environ.setdefault("ARCHOZY_DATA_DIR", tempfile.mkdtemp(prefix="archozy-test-"))
os.environ.setdefault("ARCHOZY_TRANSLATOR", "none")
os.environ.setdefault("ARCHOZY_LOG_LEVEL", "WARNING")
