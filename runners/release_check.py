"""Final archive integrity gate. Not a permission or secret-scanning certificate."""
from __future__ import annotations

import argparse
import io
import os
from pathlib import Path, PurePosixPath
import subprocess
import tempfile
import zipfile


class ReleaseBlocked(RuntimeError):
    pass


def git(root, *args):
    return subprocess.run(["git", *args], cwd=root, check=True,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout


def read_patterns(root):
    path = root / ".egress-patterns"
    if path.is_symlink() or not path.is_file():
        raise ReleaseBlocked("local egress-pattern file missing or symlinked")
    if subprocess.run(["git", "ls-files", "--error-unmatch", "--", path.name],
                      cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
        raise ReleaseBlocked("egress-pattern file must not be tracked")
    patterns = [line.strip() for line in path.read_bytes().splitlines()
                if line.strip() and not line.lstrip().startswith(b"#")]
    if not patterns or any(p.startswith(b"<") and p.endswith(b">") for p in patterns):
        raise ReleaseBlocked("real non-placeholder egress patterns required")
    return patterns


def check_path(name):
    parts = PurePosixPath(name).parts
    if not parts or name.startswith("/") or ".." in parts or "\\" in name:
        raise ReleaseBlocked("unsafe archive path")
    if name in ("index/.gitkeep", "runs/.gitkeep"):
        return
    forbidden = {"corpus", "index", "runs", "source", "observed", "scratch", "dist",
                 ".egress-patterns", ".venv", ".git", "corpus.econ", "corpus.kari"}
    if any(p in forbidden or p == ".env" or p.startswith(".env.") for p in parts):
        raise ReleaseBlocked("tracked local/private working data")
    if PurePosixPath(name).suffix.lower() in {".pem", ".key", ".p12", ".pfx", ".npy",
            ".parquet", ".sqlite", ".db", ".zip", ".xlsx", ".xls"}:
        raise ReleaseBlocked("tracked credential/binary data candidate")


def check_release(root, expected_head, *, publish=False):
    patterns = read_patterns(root)
    if git(root, "rev-parse", "HEAD").decode().strip() != expected_head:
        raise ReleaseBlocked("HEAD changed after test selection")
    if git(root, "status", "--porcelain", "--untracked-files=all"):
        raise ReleaseBlocked("clean worktree required")
    entries = {}
    for record in git(root, "ls-tree", "-r", "-z", expected_head).split(b"\0"):
        if not record:
            continue
        header, raw_name = record.split(b"\t", 1)
        mode, typ, sha = header.decode("ascii").split()
        name = raw_name.decode("utf-8")
        check_path(name)
        if typ != "blob" or mode not in ("100644", "100755"):
            raise ReleaseBlocked("symlink, submodule or unsupported entry")
        data = git(root, "cat-file", "blob", sha)
        if any(p in raw_name or p in data for p in patterns):
            raise ReleaseBlocked("egress pattern matched tracked path or content")
        entries[name] = data
    # Check the actual archive, even for the default check-only mode.
    raw = git(root, "archive", "--format=zip", "--prefix=pan-rag/", expected_head)
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        found = {}
        for entry in archive.infolist():
            if not entry.filename.startswith("pan-rag/"):
                raise ReleaseBlocked("unexpected archive prefix")
            name = entry.filename[len("pan-rag/"):]
            if entry.is_dir():
                continue
            check_path(name)
            if name in found:
                raise ReleaseBlocked("duplicate archive member")
            data = archive.read(entry)
            if any(p in entry.filename.encode() or p in data for p in patterns):
                raise ReleaseBlocked("egress pattern matched archive")
            found[name] = data
        if found != entries:
            raise ReleaseBlocked("archive bytes/inventory differ from checked Git tree")
    if git(root, "rev-parse", "HEAD").decode().strip() != expected_head or git(
            root, "status", "--porcelain", "--untracked-files=all"):
        raise ReleaseBlocked("source changed during verification")
    if publish:
        target = root / "dist" / f"pan-rag-{expected_head[:12]}.zip"
        target.parent.mkdir(exist_ok=True)
        if target.parent.is_symlink():
            raise ReleaseBlocked("symlinked output directory")
        with tempfile.TemporaryDirectory(dir=target.parent) as stage:
            temp = Path(stage) / "verified.zip"
            temp.write_bytes(raw)
            os.link(temp, target)  # exclusive: never overwrite previous archive
        return target
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expected-head", required=True)
    ap.add_argument("--go", action="store_true")
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        out = check_release(root, a.expected_head, publish=a.go)
    except (ReleaseBlocked, OSError, ValueError, subprocess.SubprocessError, zipfile.BadZipFile) as exc:
        # Avoid emitting raw paths, source text, tokens or command stdout.
        print("Release blocked:", str(exc) if isinstance(exc, ReleaseBlocked) else type(exc).__name__)
        return 2
    print("Checked committed tree and actual archive; local pattern checks only, not publication approval.")
    if out:
        print("Created verified local archive:", out.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
