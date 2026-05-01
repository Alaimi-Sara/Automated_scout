import sys
sys.path.insert(0, ".")

from pathlib import Path
import os
os.environ["MODELS_DIR"] = "./models"

from train_signals  import migrate_signal_models
from train_forecast import migrate_forecast_models

if __name__ == "__main__":
    migrate_signal_models()
    migrate_forecast_models()
    print("✅ Migration terminée")