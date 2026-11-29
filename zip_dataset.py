"""Safely extract an uploaded image-dataset ZIP for the standalone Colab notebook."""

from pathlib import Path, PurePosixPath
import shutil
import stat
import zipfile


def extract_dataset_zip(archive_path, destination):
    """Reject traversal, links, duplicate paths, and oversized archives before writing."""
    destination = Path(destination).resolve()
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("Extraction folder is not empty. Use a new folder for this upload.")
    with zipfile.ZipFile(archive_path) as archive:
        members = archive.infolist()
        if len(members) > 20000 or sum(item.file_size for item in members) > 1024**3:
            raise ValueError("ZIP is too large for this starter notebook (20,000 files / 1 GiB).")
        validated, seen = [], set()
        for member in members:
            relative = PurePosixPath(member.filename.replace("\\", "/"))
            if (relative.is_absolute() or ".." in relative.parts
                    or any(":" in part for part in relative.parts)
                    or not relative.parts):
                raise ValueError(f"Unsafe path in ZIP: {member.filename}")
            mode = member.external_attr >> 16
            if stat.S_ISLNK(mode) or (stat.S_IFMT(mode) and not (
                    stat.S_ISREG(mode) or stat.S_ISDIR(mode))):
                raise ValueError(f"Links and special files are not allowed: {member.filename}")
            target = (destination / Path(*relative.parts)).resolve()
            if not target.is_relative_to(destination):
                raise ValueError(f"Path leaves the extraction folder: {member.filename}")
            key = relative.as_posix().rstrip("/")
            if key in seen:
                raise ValueError(f"Duplicate ZIP path: {member.filename}")
            seen.add(key)
            validated.append((member, target))
        destination.mkdir(parents=True, exist_ok=True)
        for member, target in validated:
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, target.open("wb") as sink:
                    shutil.copyfileobj(source, sink)
    root = destination
    for _ in range(5):
        children = [p for p in root.iterdir() if not p.name.startswith((".", "__"))]
        directories = [p for p in children if p.is_dir()]
        if len(directories) == 1 and not any(p.is_file() and p.suffix.lower() in {
                ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"
                } for p in children):
            root = directories[0]
        else:
            break
    return root
