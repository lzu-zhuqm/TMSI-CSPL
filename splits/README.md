# Subject-level splits

This directory contains the subject IDs used in the 14 cross-corpus directions.

- `source.csv`: labeled source-domain subjects used for model training
- `target_val.csv`: target-domain subjects used for epoch selection
- `target_test.csv`: target-domain subjects used for final evaluation

Each released CSV contains a single `sid` column. Labels are not duplicated
here; they can be attached from a local copy of the dataset metadata:

```bash
python splits/materialize_split.py \
  --split splits/daic_to_cmdc/source.csv \
  --metadata /path/to/train_split_Depression_AVEC2017.csv \
             /path/to/dev_split_Depression_AVEC2017.csv \
  --metadata-id-col Participant_ID \
  --label-col PHQ8_Binary \
  --output local_splits/daic_to_cmdc/source.csv
```

The generated file has the `sid,label` format used by the training code.
For datasets whose labels are encoded in their subject IDs, metadata is not
required:

```bash
python splits/materialize_split.py \
  --split splits/daic_to_android/fold1/target_test.csv \
  --label-from-id android \
  --output local_splits/daic_to_android/fold1/target_test.csv
```

`--label-from-id` also supports `cmdc`. MODMA labels should be read from its
metadata because more than one ID prefix is used for healthy controls:

```bash
python splits/materialize_split.py \
  --split splits/daic_to_modma/target_test.csv \
  --metadata /path/to/modma_subject_metadata.csv \
  --metadata-id-col "subject id" \
  --label-col type \
  --id-width 8 \
  --output local_splits/daic_to_modma/target_test.csv
```

For E-DAIC, add `--id-map edaic`. This maps the official numeric participant
IDs to the `daic_<id>` and `edaic_<id>` names used by the extracted features.

## Protocol notes

- DAIC-WOZ subject 409 is assigned binary label 1, following the correction
  documented in
  [`adbailey1/daic_woz_process`](https://github.com/adbailey1/daic_woz_process/blob/master/README.md):
  its PHQ-8 score is 10, while the distributed binary label is 0.
- DAIC-WOZ uses the official training and development subjects as the source
  pool.
- The CMDC target split is shared across directions: 22 subjects for
  validation and 30 for testing.
- The MODMA target test set follows the TMM/GNN-SDA protocol where applicable.
  The remaining subjects form the validation set.
- Androids-Corpus target experiments use its official five folds. Four folds
  form `target_val` and the remaining fold forms `target_test`.
- EATD uses the original `t` and `v` partitions for target validation and
  testing.
- E-DAIC uses fixed, non-overlapping validation and test sets.

For `cmdc_to_daic`, [TFCTL](https://doi.org/10.1016/j.engappai.2025.112344),
the comparison method, does not state a separate subject-level split for its
cross-corpus experiment. We therefore follow the usual DAIC-WOZ setup and
report results on the official development set. The same 35 subjects are used
for epoch selection and reporting.
