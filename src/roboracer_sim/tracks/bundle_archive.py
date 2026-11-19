"""Export a map bundle as one ``.zip`` file and load it back later.

A custom map is a folder (``manifest.toml``, heightfield, surfaces, reference
line, textures, and an optional Gaussian-splat view). Exporting zips that
folder as it is, including any edits; restoring unpacks it into the user track
folder under a chosen name and verifies every asset hash before keeping it.

Examples::

    uv run python -m roboracer_sim.tracks.bundle_archive export office_hall office_hall.zip
    uv run roboracer-add-map office_hall.zip --name office_hall_copy
"""

from __future__ import annotations

import argparse
import io
import re
import shutil
import tempfile
import zipfile
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

__all__ = ["export_map", "is_map_archive", "restore_map"]

MAX_ARCHIVE_BYTES = 2 << 30
MAX_FILES = 64


def export_map(bundle: str | Path) -> bytes:
    """The bundle folder as zip bytes (files at the archive root)."""

    bundle = Path(bundle).expanduser()
    if not (bundle / "manifest.toml").is_file():
        raise FileNotFoundError(f"{bundle} is not a track bundle")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(bundle.iterdir()):
            if path.is_file():
                archive.write(path, path.name)
    return buffer.getvalue()


def is_map_archive(path: str | Path) -> bool:
    path = Path(path).expanduser()
    if path.suffix.lower() != ".zip" or not zipfile.is_zipfile(path):
        return False
    with zipfile.ZipFile(path) as archive:
        return any(PurePosixPath(name).name == "manifest.toml" for name in archive.namelist())


def restore_map(
    archive: str | Path | bytes,
    *,
    name: str | None = None,
    output_root: str | Path | None = None,
    overwrite: bool = False,
    unique: bool = False,
) -> Path:
    """Unpack an exported map into ``output_root`` (the user track folder).

    The map takes ``name`` as its ID (default: the ID inside the archive).
    Only flat files are accepted, sizes are capped, and the result must load
    with valid hashes, or nothing is kept.
    """

    from .loader import _BUILTIN_ORDER, load_track, user_track_dir
    from .obj_import import track_id_from

    source = io.BytesIO(archive) if isinstance(archive, bytes) else Path(archive).expanduser()
    root = Path(output_root).expanduser() if output_root is not None else user_track_dir()
    with zipfile.ZipFile(source) as opened:
        members = [info for info in opened.infolist() if not info.is_dir()]
        if not members or len(members) > MAX_FILES:
            raise ValueError("the archive is empty or has too many files")
        if sum(info.file_size for info in members) > MAX_ARCHIVE_BYTES:
            raise ValueError("the map archive is too large")
        # Accept files at the root or inside one top-level folder.
        prefixes = {PurePosixPath(info.filename).parent for info in members}
        if len(prefixes) != 1 or len(next(iter(prefixes)).parts) > 1:
            raise ValueError("the archive must hold one map folder")
        files: dict[str, bytes] = {}
        for info in members:
            filename = PurePosixPath(info.filename).name
            if not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", filename) or filename.startswith("."):
                raise ValueError(f"unexpected file in the map archive: {info.filename!r}")
            files[filename] = opened.read(info)
    if "manifest.toml" not in files:
        raise ValueError("the archive has no manifest.toml; is it an exported map?")
    manifest = files["manifest.toml"].decode("utf-8")
    original = re.search(r'^id = "([^"]+)"', manifest, flags=re.M)
    track_id = track_id_from(name or (original.group(1) if original else "imported_map"))
    if track_id in _BUILTIN_ORDER:
        raise ValueError(f"{track_id!r} is a built-in map; choose another name")
    destination = root / track_id
    if unique and not overwrite:
        base, suffix = track_id, 2
        while destination.exists():
            track_id = f"{base}_{suffix}"[:64]
            destination, suffix = root / track_id, suffix + 1
    if destination.exists() and not overwrite:
        raise FileExistsError(f"a map named {track_id!r} already exists at {destination}")
    files["manifest.toml"] = re.sub(
        r'^id = "[^"]*"', f'id = "{track_id}"', manifest, count=1, flags=re.M
    ).encode("utf-8")

    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root, prefix=".restore-") as temporary:
        staged = Path(temporary) / track_id
        staged.mkdir()
        for filename, data in files.items():
            (staged / filename).write_bytes(data)
        load_track(staged)  # verifies the schema and every asset hash
        if destination.exists():
            if not (destination / "manifest.toml").is_file():
                raise FileExistsError(f"{destination} exists and is not a track bundle")
            shutil.rmtree(destination)
        staged.rename(destination)
    return destination


def main(argv: Sequence[str] | None = None) -> None:
    from .loader import user_track_dir

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="zip a map")
    export.add_argument("map", help="custom map ID or bundle folder")
    export.add_argument("output", type=Path, help="destination .zip")
    restore = commands.add_parser("restore", help="load an exported map")
    restore.add_argument("archive", type=Path)
    restore.add_argument("--name")
    restore.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "export":
        bundle = Path(args.map).expanduser()
        if not (bundle / "manifest.toml").is_file():
            bundle = user_track_dir() / args.map
        args.output.write_bytes(export_map(bundle))
        print(f"exported {bundle.name} to {args.output}")
    else:
        destination = restore_map(args.archive, name=args.name, overwrite=args.overwrite)
        print(f"restored map {destination.name!r} to {destination}")


if __name__ == "__main__":
    main()
