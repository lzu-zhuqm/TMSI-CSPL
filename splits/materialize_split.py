#!/usr/bin/env python3
"""Attach local labels to a released subject-ID split."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path


ID_ALIASES = {"sid", "id", "participantid", "subjectid", "originalid"}
LABEL_ALIASES = {"label", "type", "category", "phq8binary", "phqbinary"}


def column_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower().lstrip("\ufeff"))


def find_column(fieldnames: list[str], requested: str | None, aliases: set[str]) -> str:
    if requested:
        if requested not in fieldnames:
            raise ValueError(f"Column {requested!r} not found in {fieldnames}")
        return requested

    for name in fieldnames:
        if column_key(name) in aliases:
            return name
    raise ValueError(f"Could not infer a column from {fieldnames}")


def canonical_sid(value: str, width: int, id_map: str) -> str:
    sid = value.strip().strip("'\"")
    if re.fullmatch(r"\d+\.0+", sid):
        sid = sid.split(".", maxsplit=1)[0]
    if width and sid.isdigit():
        sid = sid.zfill(width)
    if id_map == "edaic":
        lower = sid.lower()
        if lower.startswith(("daic_", "edaic_")):
            return lower
        if sid.isdigit():
            return f"{'edaic' if int(sid) >= 600 else 'daic'}_{sid}"
    return sid


def normalize_label(value: str) -> int:
    text = value.strip().lower()
    named = {
        "mdd": 1,
        "patient": 1,
        "depressed": 1,
        "pt": 1,
        "hc": 0,
        "control": 0,
        "healthy": 0,
        "non-depressed": 0,
    }
    if text in named:
        return named[text]

    number = float(text)
    if not number.is_integer() or int(number) not in (0, 1):
        raise ValueError(f"Expected a binary label, got {value!r}")
    return int(number)


def label_from_sid(sid: str, rule: str) -> int:
    upper = sid.upper()
    if rule == "android":
        parts = upper.split("_")
        if len(parts) > 1 and parts[1].startswith("P"):
            return 1
        if len(parts) > 1 and parts[1].startswith("C"):
            return 0
    elif rule == "cmdc":
        if upper.startswith("MDD"):
            return 1
        if upper.startswith("HC"):
            return 0
    raise ValueError(f"Could not derive a {rule} label from subject ID {sid!r}")


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        sample = handle.read(4096)
        handle.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        reader = csv.DictReader(handle, dialect=dialect)
        return list(reader.fieldnames or []), list(reader)


def read_split(path: Path, id_column: str, width: int, id_map: str) -> list[str]:
    fieldnames, rows = read_csv(path)
    sid_column = find_column(fieldnames, id_column, ID_ALIASES)
    ids = [canonical_sid(row[sid_column], width, id_map) for row in rows]

    ids = [sid for sid in ids if sid]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate subject IDs in {path}")
    return ids


def read_labels(
    paths: list[Path],
    id_column: str | None,
    label_column: str | None,
    width: int,
    id_map: str,
) -> dict[str, int]:
    labels: dict[str, int] = {}
    for path in paths:
        fieldnames, rows = read_csv(path)
        sid_column = find_column(fieldnames, id_column, ID_ALIASES)
        y_column = find_column(fieldnames, label_column, LABEL_ALIASES)
        for row in rows:
            sid = canonical_sid(row[sid_column], width, id_map)
            if not sid:
                continue
            label = normalize_label(row[y_column])
            if sid in labels and labels[sid] != label:
                raise ValueError(f"Conflicting labels for {sid!r}")
            labels[sid] = label
    return labels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert a released sid-only split to the sid,label format used by the code."
    )
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split-id-col", default="sid")
    parser.add_argument("--metadata-id-col")
    parser.add_argument("--label-col")
    parser.add_argument("--id-width", type=int, default=0)
    parser.add_argument(
        "--id-map",
        choices=("none", "edaic"),
        default="none",
        help="Map official numeric E-DAIC IDs to daic_<id> or edaic_<id>.",
    )
    parser.add_argument(
        "--label-from-id",
        choices=("android", "cmdc"),
        help="Derive labels from dataset-defined subject ID conventions.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.metadata and not args.label_from_id:
        raise SystemExit("Provide --metadata or --label-from-id.")

    split_ids = read_split(args.split, args.split_id_col, args.id_width, args.id_map)
    labels = read_labels(
        args.metadata,
        args.metadata_id_col,
        args.label_col,
        args.id_width,
        args.id_map,
    )

    rows: list[tuple[str, int]] = []
    missing: list[str] = []
    for sid in split_ids:
        if sid in labels:
            rows.append((sid, labels[sid]))
        elif args.label_from_id:
            rows.append((sid, label_from_sid(sid, args.label_from_id)))
        else:
            missing.append(sid)

    if missing:
        preview = ", ".join(missing[:10])
        raise ValueError(f"{len(missing)} split IDs were not found in metadata: {preview}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["sid", "label"])
        writer.writerows(rows)

    print(f"Wrote {len(rows)} subjects to {args.output}")


if __name__ == "__main__":
    main()
