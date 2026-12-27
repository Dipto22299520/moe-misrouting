"""Small file helpers that keep runs safe to interrupt and resume."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np


def read_jsonl(path) -> list[dict]:
    """Read a .jsonl file, ignoring a line cut short by an interrupted run."""
    rows = []
    path = Path(path)
    if not path.exists():
        return rows
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def open_for_append(path):
    """Open for appending, first ending any half-written last line so the next
    record starts on a line of its own."""
    path = Path(path)
    needs_newline = False
    if path.exists() and path.stat().st_size > 0:
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            needs_newline = f.read(1) != b"\n"
    f = open(path, "a")
    if needs_newline:
        f.write("\n")
    return f


def save_npz_atomic(path, **arrays):
    """Write to a temporary file and rename, so a stopped run never leaves a
    partial .npz that a resumed run would mistake for a finished one."""
    path = Path(path)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)
