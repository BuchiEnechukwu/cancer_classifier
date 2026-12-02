"""Run the four numbered steps in order with the same Python interpreter."""
import subprocess
import sys
from pathlib import Path

folder = Path(__file__).resolve().parent
for script in ['01_audit_data.py', '02_train.py', '03_evaluate.py', '04_make_charts.py']:
    print(f'\nRunning {script}', flush=True)
    subprocess.run([sys.executable, str(folder / script)], check=True)
