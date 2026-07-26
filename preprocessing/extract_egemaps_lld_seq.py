#!/usr/bin/env python
# -*- coding: utf-8 -*-
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

SMILE_BIN = os.environ.get("OPENSMILE_BIN", "SMILExtract")
SMILE_CFG = os.environ.get("OPENSMILE_CONFIG", "")


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def qsort_key(p: Path):
    m = re.search(r"Q(\d+)", p.stem)
    return int(m.group(1)) if m else 9999


def run_smile_lld(wav_path: str, out_csv: str):
    if not SMILE_CFG:
        raise RuntimeError(
            "Set OPENSMILE_CONFIG to openSMILE's config/egemaps/v02/eGeMAPSv02.conf"
        )
    cmd = [SMILE_BIN, "-C", SMILE_CFG, "-I", wav_path, "-lldcsvoutput", out_csv]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def read_lld_csv(csv_path: str):
    df = pd.read_csv(csv_path, sep=';')
    cols = [c for c in df.columns if c not in ('name', 'frameTime')]
    arr = df[cols].to_numpy(dtype=np.float32)
    frame_times = df['frameTime'].to_numpy(dtype=np.float32)
    return cols, arr, frame_times


def extract_daic_subjects(in_root: str, out_root: str, workers: int, overwrite: bool, filter_csv: str = ""):
    allowed = None
    if filter_csv:
        df = pd.read_csv(filter_csv)
        allowed = set(str(int(x)) for x in df['Participant_ID'].tolist())
    wavs = []
    for p in sorted(Path(in_root).glob('*.wav')):
        sid = p.stem
        if allowed is not None and sid not in allowed:
            continue
        wavs.append((sid, [str(p)]))
    return extract_subjects(wavs, out_root, workers, overwrite)


def extract_cmdc_subjects(in_root: str, out_root: str, workers: int, overwrite: bool):
    items = []
    for sub in sorted(Path(in_root).iterdir()):
        if not sub.is_dir():
            continue
        wavs = sorted(sub.glob('*.wav'), key=qsort_key)
        if wavs:
            items.append((sub.name, [str(x) for x in wavs]))
    return extract_subjects(items, out_root, workers, overwrite)


def extract_eatd_subjects(in_root: str, out_root: str, workers: int, overwrite: bool):
    items = []
    for sub in sorted(Path(in_root).iterdir()):
        if not sub.is_dir():
            continue
        sid = sub.name
        if not (sid.startswith('t_') or sid.startswith('v_')):
            continue
        wavs = []
        for name in ('negative_out.wav', 'neutral_out.wav', 'positive_out.wav',
                     'negative_cutted.wav', 'neutral_cutted.wav', 'positive_cutted.wav',
                     'negative.wav', 'neutral.wav', 'positive.wav'):
            p = sub / name
            if p.is_file():
                wavs.append(str(p))
        if wavs:
            items.append((sid, wavs))
    return extract_subjects(items, out_root, workers, overwrite)


def extract_modma_subjects(in_root: str, out_root: str, workers: int, overwrite: bool):
    items = []
    for sub in sorted(Path(in_root).iterdir()):
        if not sub.is_dir():
            continue
        sid = sub.name
        wavs = sorted(sub.glob('*.wav'))
        if wavs:
            items.append((sid, [str(x) for x in wavs]))
    return extract_subjects(items, out_root, workers, overwrite)


def extract_android_subjects(in_root: str, out_root: str, workers: int, overwrite: bool):
    items = []
    for sub in sorted(Path(in_root).iterdir()):
        if not sub.is_dir():
            continue
        sid = sub.name
        wavs = sorted(sub.glob('*.wav'))
        if wavs:
            items.append((sid, [str(x) for x in wavs]))
    return extract_subjects(items, out_root, workers, overwrite)


def extract_edaic_subjects(in_root: str, out_root: str, workers: int, overwrite: bool):
    items = []
    for sub in sorted(Path(in_root).iterdir()):
        if not sub.is_dir():
            continue
        sid = sub.name
        wavs = sorted(sub.glob('*_participant_concat.wav'))
        if wavs:
            items.append((sid, [str(x) for x in wavs]))
    return extract_subjects(items, out_root, workers, overwrite)


def process_subject(args):
    sid, wavs, out_root, overwrite = args
    npy_path = os.path.join(out_root, f'{sid}.npy')
    meta_path = os.path.join(out_root, f'{sid}.json')
    tmp_dir = os.path.join(out_root, '_csv_cache')
    ensure_dir(tmp_dir)
    if os.path.isfile(npy_path) and os.path.isfile(meta_path) and not overwrite:
        with open(meta_path, 'r') as f:
            return json.load(f)

    parts = []
    cols_ref = None
    total_sec = 0.0
    for wav in wavs:
        key = f'{sid}__{Path(wav).stem}.csv'
        out_csv = os.path.join(tmp_dir, key)
        if not os.path.isfile(out_csv) or overwrite:
            run_smile_lld(wav, out_csv)
        cols, arr, frame_times = read_lld_csv(out_csv)
        if cols_ref is None:
            cols_ref = cols
        parts.append(arr)
        total_sec += float(frame_times[-1]) if len(frame_times) else 0.0
    seq = np.concatenate(parts, axis=0) if parts else np.zeros((0, 25), dtype=np.float32)
    np.save(npy_path, seq)
    meta = {
        'sid': sid,
        'n_wavs': len(wavs),
        'feature_names': cols_ref,
        'seq_len': int(seq.shape[0]),
        'feature_dim': int(seq.shape[1]) if seq.ndim == 2 else 0,
        'approx_sec': float(seq.shape[0]) * 0.01,
        'wav_paths': wavs,
    }
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)
    return meta


def extract_subjects(items, out_root: str, workers: int, overwrite: bool):
    ensure_dir(out_root)
    metas = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(process_subject, (sid, wavs, out_root, overwrite)) for sid, wavs in items]
        for fut in as_completed(futs):
            metas.append(fut.result())
    metas = sorted(metas, key=lambda x: x['sid'])
    index = {
        'n_subjects': len(metas),
        'feature_dim': metas[0]['feature_dim'] if metas else 0,
        'frame_hop_sec': 0.01,
        'subjects': metas,
    }
    with open(os.path.join(out_root, '_index.json'), 'w') as f:
        json.dump(index, f, indent=2)
    print(json.dumps(index, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['daic', 'cmdc', 'eatd', 'modma', 'android', 'edaic'], required=True)
    ap.add_argument('--in_root', required=True)
    ap.add_argument('--out_root', required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--filter_csv', default='')
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()

    if args.dataset == 'daic':
        extract_daic_subjects(args.in_root, args.out_root, args.workers, args.overwrite, args.filter_csv)
    elif args.dataset == 'cmdc':
        extract_cmdc_subjects(args.in_root, args.out_root, args.workers, args.overwrite)
    elif args.dataset == 'eatd':
        extract_eatd_subjects(args.in_root, args.out_root, args.workers, args.overwrite)
    elif args.dataset == 'modma':
        extract_modma_subjects(args.in_root, args.out_root, args.workers, args.overwrite)
    elif args.dataset == 'android':
        extract_android_subjects(args.in_root, args.out_root, args.workers, args.overwrite)
    elif args.dataset == 'edaic':
        extract_edaic_subjects(args.in_root, args.out_root, args.workers, args.overwrite)
    else:
        raise SystemExit(f'unknown dataset: {args.dataset}')


if __name__ == '__main__':
    main()
