import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("script", ["memory_estimator_swa.py", "plot_memory_estimates_swa.py"])
@pytest.mark.parametrize("ratio", ["0:0", "2:-1"])
def test_invalid_swa_ratio_with_optimized_python(script, ratio, tmp_path):
    cmd = [
        sys.executable, "-O", str(Path(__file__).with_name(script)),
        "--emb_dim", "4096", "--n_heads", "32", "--n_layers", "32",
        "--sliding_window_size", "1024", "--swa_ratio", ratio,
    ]
    if script == "memory_estimator_swa.py":
        cmd.extend(["--n_kv_groups", "4"])

    result = subprocess.run(cmd, check=False, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0
    assert "--swa_ratio must be" in result.stderr
