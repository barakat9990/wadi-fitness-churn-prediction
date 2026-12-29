"""Execute the capstone notebook sequentially without a Jupyter kernel."""
import json
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")

from IPython.core.interactiveshell import InteractiveShell

shell = InteractiveShell.instance()

with open(sys.argv[1], encoding="utf-8") as f:
    nb = json.load(f)

for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] == "code":
        print(f"Running cell {i + 1}", flush=True)
        execution = shell.run_cell("".join(cell["source"]))
        execution.raise_error()

print("All notebook cells executed successfully!")
