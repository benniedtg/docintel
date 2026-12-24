import os
import shutil
from pathlib import Path

from lexer_studio.config import settings


class LocalStorage:
    """Files on a local volume, addressed by slash-separated keys."""

    def __init__(self, root: Path):
        self.root = root.resolve()

    def path(self, key: str) -> Path:
        """Absolute path for a key (nothing is created)."""
        path = (self.root / key).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"key escapes storage root: {key}")
        return path

    def _for_write(self, key: str) -> Path:
        # Creating parents fails under a fenced (deleted) document, whose folder is a tombstone file.
        path = self.path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def dir(self, key: str) -> Path:
        """Absolute directory for a key prefix, created if missing."""
        path = self._for_write(f"{key}/.")
        path.mkdir(parents=True, exist_ok=True)
        return path

    def new_dir(self, key: str) -> Path:
        """Create a directory that must not exist yet; raises FileExistsError instead of reusing it."""
        path = self._for_write(key)
        path.mkdir()
        return path

    def write_bytes(self, key: str, data: bytes) -> None:
        self._for_write(key).write_bytes(data)

    def write_new(self, key: str, data: bytes) -> None:
        """Write a key that must not exist yet; raises FileExistsError instead of overwriting."""
        with self._for_write(key).open("xb") as f:
            f.write(data)

    def copy(self, src: str, dst: str) -> None:
        """Copy one file to a key that must not exist yet; raises FileExistsError instead of overwriting."""
        with self.path(src).open("rb") as f, self._for_write(dst).open("xb") as out:
            shutil.copyfileobj(f, out)

    def read_bytes(self, key: str) -> bytes:
        return self.path(key).read_bytes()

    def exists(self, key: str) -> bool:
        return self.path(key).exists()

    def delete_prefix(self, prefix: str) -> None:
        shutil.rmtree(self.path(prefix), ignore_errors=True)

    # --- deletion -------------------------------------------------------------------------------------

    def is_fenced(self, prefix: str) -> bool:
        return self.path(prefix).is_file()

    def fence(self, prefix: str, trash: str) -> None:
        """Move everything under `prefix` into `trash`, then put a tombstone file at `prefix`.

        The rename is atomic, and once the tombstone exists no write can create anything under `prefix`
        again (making its parent directories fails). If a late writer recreates the folder between the two
        steps, its files are moved into `trash` too. Idempotent.
        """
        path = self.path(prefix)
        path.parent.mkdir(parents=True, exist_ok=True)
        n = 0
        while not path.is_file():
            if path.is_dir():
                target = self.path(f"{trash}/{n}")
                target.parent.mkdir(parents=True, exist_ok=True)
                os.rename(path, target)
                n += 1
            try:
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                os.close(fd)
            except FileExistsError:
                continue  # recreated by a late writer (or already a tombstone): check again

    def list_files(self, prefix: str) -> list[str]:
        """Every file under `prefix`, as keys, whatever layout wrote them."""
        root = self.path(prefix)
        if not root.is_dir():
            return []
        return sorted(str(p.relative_to(self.root)) for p in root.rglob("*") if p.is_file() or p.is_symlink())

    def delete_file(self, key: str) -> bool:
        """Delete one file; False if it was already gone."""
        try:
            self.path(key).unlink()
            return True
        except FileNotFoundError:
            return False

    def remove_dirs(self, prefix: str) -> None:
        """Remove the (now empty) folders under and at `prefix`. Fails if any file is left."""
        root = self.path(prefix)
        if root.is_dir():
            for d in sorted((p for p in root.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
                d.rmdir()
            root.rmdir()


def doc_key(org_id: str, doc_id: str, name: str = "") -> str:
    return f"orgs/{org_id}/documents/{doc_id}/{name}".rstrip("/")


def attempt_key(org_id: str, doc_id: str, job_id: str, attempt: int, name: str = "") -> str:
    """Everything one parse attempt writes (result.json, preliminary.json, normalized.pdf, pages/) lives under its own prefix."""
    return doc_key(org_id, doc_id, f"parses/{job_id}/attempt-{attempt}/{name}")


def trash_key(deletion_id: str) -> str:
    return f"trash/{deletion_id}"


storage = LocalStorage(settings.storage_dir)
