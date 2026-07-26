# Environments

`environment.yml` contains the main training and eGeMAPS preprocessing
environment:

```bash
conda env create -f environments/environment.yml
conda activate tmsi-cspl
python environments/check_runtime.py
```

CMDC speaker diarization used a separate runtime:

```bash
conda env create -f environments/environment-cmdc-nemo.yml
conda activate tmsi-cspl-cmdc-nemo
```

The historical CMDC run used Python 3.12.3, NeMo Toolkit 2.7.2, PyTorch
2.10.0+cu128, torchaudio 2.10.0 and CUDA runtime 12.8. The pretrained models
were `diar_msdd_telephonic` (NGC 1.0.1) and
`vad_multilingual_marblenet` (NGC 1.10.0). Speaker embeddings were obtained
from the speaker model bundled with the MSDD checkpoint.

The core runtime and model versions were recovered from the original run logs.
The remaining audio utility pins follow the validated main environment. A
complete post-installation `pip freeze` was not retained.
