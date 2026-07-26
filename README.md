# TMSI-CSPL

This repository accompanies the manuscript:

**A Multi-Scale Cross-Subject Prototype Framework for Cross-Corpus Speech-Based
Depression Detection**

TMSI-CSPL combines temporal multi-scale acoustic modeling with cross-subject
prototype learning for cross-corpus speech-based depression detection. The
experiments cover 14 source-to-target directions across six English, Chinese,
and Italian datasets.

## Current contents

- Environment files for the main experiments and CMDC speaker diarization
- eGeMAPSv02 LLD extraction code and openSMILE configuration checksums
- Subject-level splits for all 14 source-to-target directions

The split files contain subject IDs only. See [`splits/`](splits/) for the
protocol and the script used to attach labels from local dataset metadata.

## Setup

```bash
conda env create -f environments/environment.yml
conda activate tmsi-cspl
python environments/check_runtime.py
```

See [`environments/`](environments/) for the separate CMDC diarization
environment and [`preprocessing/`](preprocessing/) for eGeMAPS extraction.

## Contact

For questions, please contact zhuqm2023@lzu.edu.cn.
