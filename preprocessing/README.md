# eGeMAPS extraction

The current preprocessing release extracts eGeMAPSv02 low-level descriptor
sequences with openSMILE 3.0.1 at revision
`055dda577c82383f8239663e5ac6c58d25b504db`.

Build openSMILE separately, then set:

```bash
export OPENSMILE_BIN=/path/to/opensmile/build/progsrc/smilextract/SMILExtract
export OPENSMILE_CONFIG=/path/to/opensmile/config/egemaps/v02/eGeMAPSv02.conf
```

The bundled checksums can be verified from the openSMILE repository root:

```bash
sha256sum -c /path/to/TMSI-CSPL/preprocessing/opensmile_checksums.sha256
```

Example:

```bash
python preprocessing/extract_egemaps_lld_seq.py \
  --dataset android \
  --in_root /path/to/Androids-Corpus/Interview-Task/audio_clip \
  --out_root /path/to/features/android_lld \
  --workers 8
```
