"""Resident memory added by importing each runtime library, each in a fresh process."""
import subprocess, sys, json
from common import save_json
SNIPS = {'numpy+scipy+scikit-learn+joblib': 'import numpy, scipy, sklearn, joblib',
         'fasttext (incl. numpy)': 'import fasttext',
         'torch': 'import torch; torch.set_num_threads(1)'}
out = {}
for name, code in SNIPS.items():
    prog = f"import psutil; p=psutil.Process(); r0=p.memory_info().rss\n{code}\nprint((p.memory_info().rss-r0)/2**20)"
    vals = [float(subprocess.run([sys.executable, '-c', prog], capture_output=True, text=True).stdout.strip().splitlines()[-1]) for _ in range(3)]
    out[name] = {'mib_median_of_3': sorted(vals)[1]}
try:
    import torch; out['torch_version'] = torch.__version__
except Exception: pass
save_json(out, 'lib_memory.json'); print(json.dumps(out, indent=1))
