"""Bounded telemetry only. Never prune journal, bills, orders or legacy evidence."""
from pathlib import Path
import re


def append_line(path, line, limit=16*1024**2, keep=4):
    if path.is_symlink():
        raise ValueError("refuse linked telemetry")
    if path.exists() and path.stat().st_size >= limit:
        for idx in range(keep, 0, -1):
            old = path if idx == 1 else Path(f"{path}.{idx-1}")
            new = Path(f"{path}.{idx}")
            if old.is_symlink() or new.is_symlink():
                raise ValueError("refuse linked rotation")
            if old.exists():
                old.replace(new)
    with path.open("a") as out:
        out.write(line + "\n")


def recent_lines(path):
    for current in [Path(f"{path}.{idx}") for idx in range(4,0,-1)] + [path]:
        if current.is_file():
            with current.open() as source:
                yield from source


def rotate_updates(folder, keep=2016):
    # Only our completed, explicitly marked public responses may expire.
    if folder.is_symlink():
        raise ValueError("linked public updates directory")
    names = {"confirmed_response.json", "publication.json", ".rotatable"}
    owned = sorted(d for d in folder.iterdir() if re.fullmatch(r"[0-9]{8}T[0-9]{12}Z", d.name)
                   and not d.is_symlink() and d.is_dir() and (d/".rotatable").is_file())
    for d in owned[:-keep]:
        files = list(d.iterdir())
        if {p.name for p in files} == names and all(p.is_file() and not p.is_symlink() for p in files):
            for p in files:
                p.unlink()
            d.rmdir()
