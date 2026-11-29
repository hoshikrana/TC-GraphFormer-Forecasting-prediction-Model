import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.train_and_eval_ablations import run_missing_sensor_robustness

if __name__ == "__main__":
    run_missing_sensor_robustness()

