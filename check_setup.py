import platform
from importlib import import_module

from src.config import RAW_DIR, RAW_FILES

print("Python", platform.python_version(), platform.machine())

for name in ["pandas", "numpy", "matplotlib", "seaborn",
             "sklearn", "xgboost", "streamlit", "h5py"]:
    module = import_module(name)
    print(f"OK  {name} {module.__version__}")

for filename in RAW_FILES:
    status = "FOUND  " if (RAW_DIR / filename).exists() else "MISSING"
    print(status, filename)