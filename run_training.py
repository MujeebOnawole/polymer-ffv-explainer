"""Train the four representations, the fingerprint baselines and Chemprop, and compute the explanations.

    python run_training.py

Reads data/ and writes ffv_out/ (checkpoints, predictions, attributions). A stopped run resumes."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault('DATA', str(HERE / 'data'))
os.environ.setdefault('OUT', str(HERE / 'ffv_out'))

import pipeline

pipeline.main()
