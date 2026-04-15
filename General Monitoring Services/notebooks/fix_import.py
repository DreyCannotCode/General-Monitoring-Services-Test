from pathlib import Path
import sys

ROOT = Path('..').resolve()
sys.path.insert(0, str(ROOT))

from src.train import train_xgb_will_fail_classification

DATA_PATH = ROOT / 'data' / 'logs_labeled.csv'
train_xgb_will_fail_classification(str(DATA_PATH))
print('Training complete and model saved.')

