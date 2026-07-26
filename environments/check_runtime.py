#!/usr/bin/env python3
"""检查当前 Python 环境能否执行论文的核心数值依赖。"""

from __future__ import annotations

import importlib.metadata
import os
import subprocess
import tempfile
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import scipy
import soundfile as sf
import torch
from omegaconf import OmegaConf
from sklearn.cluster import KMeans


EXPECTED = {
    "torch": "2.10.0",
    "numpy": "2.3.2",
    "pandas": "3.0.1",
    "scikit-learn": "1.8.0",
    "scipy": "1.17.0",
    "soundfile": "0.13.1",
    "librosa": "0.11.0",
    "omegaconf": "1.4.1",
}


def check_versions() -> None:
    mismatches = []
    for package, expected in EXPECTED.items():
        actual = importlib.metadata.version(package)
        print(f"{package}: {actual}")
        if actual != expected:
            mismatches.append(f"{package}: expected {expected}, got {actual}")
    if mismatches:
        raise RuntimeError("Version mismatch:\n" + "\n".join(mismatches))


def check_numeric_stack() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.randn(16, 25, device=device, requires_grad=True)
    loss = torch.nn.Linear(25, 2, device=device)(x).square().mean()
    loss.backward()

    points = np.asarray([[0.0], [0.1], [1.0], [1.1]], dtype=np.float32)
    labels = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(points)
    if len(np.unique(labels)) != 2:
        raise RuntimeError("scikit-learn KMeans smoke test failed")

    with tempfile.TemporaryDirectory() as tmp_dir:
        wav_path = Path(tmp_dir) / "smoke.wav"
        sf.write(wav_path, np.zeros(1600, dtype=np.float32), 16000)
        audio, sample_rate = sf.read(wav_path, dtype="float32")
        if sample_rate != 16000 or audio.shape != (1600,):
            raise RuntimeError("soundfile smoke test failed")

    _ = scipy.signal.resample_poly(np.zeros(1600), 1, 2)
    _ = librosa.get_duration(y=np.zeros(1600), sr=16000)
    _ = pd.DataFrame({"sid": ["smoke"], "label": [0]})
    _ = OmegaConf.create({"ok": True})

    print(f"torch device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")


def check_opensmile() -> None:
    binary = os.environ.get("OPENSMILE_BIN")
    if not binary:
        print("openSMILE: skipped (OPENSMILE_BIN is not set)")
        return
    result = subprocess.run(
        [binary, "-h"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"openSMILE smoke test failed: {binary}")
    print(f"openSMILE: OK ({binary})")


if __name__ == "__main__":
    check_versions()
    check_numeric_stack()
    check_opensmile()
    print("Runtime smoke test: PASS")
