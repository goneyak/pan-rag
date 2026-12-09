"""Synthetic Git archives only; no real publication or private patterns."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
import zipfile

import pytest

from rag.paths import PROJECT_ROOT

sys.path.insert(0, str(PROJECT_ROOT / "runners"))
from release_check import check_release, ReleaseBlocked


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, stderr=subprocess.DEVNULL).decode().strip()


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q")
    git(root, "config", "user.name", "Synthetic")
    git(root, "config", "user.email", "synthetic@example.invalid")
    git(root, "config", "commit.gpgsign", "false")
    (root / ".gitignore").write_text(".egress-patterns\ndist/\n")
    (root / "README.md").write_text("A harmless example\n")
    (root / ".egress-patterns").write_text("private-fixture-sentinel\n")
    git(root, "add", ".")
    git(root, "commit", "-qm", "fixture")
    return root


def head(root):
    return git(root, "rev-parse", "HEAD")


def commit(root, path, body):
    f = root / path
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(body)
    git(root, "add", "-f", path)
    git(root, "commit", "-qm", "synthetic change")


def test_check_only_then_exclusive_local_archive(repo):
    sha = head(repo)
    assert check_release(repo, sha) is None
    assert not (repo/"dist").exists()
    archive = check_release(repo, sha, publish=True)
    with zipfile.ZipFile(archive) as z:
        assert z.read("pan-rag/README.md") == b"A harmless example\n"
    before = archive.read_bytes()
    with pytest.raises(FileExistsError):
        check_release(repo, sha, publish=True)
    assert archive.read_bytes() == before


@pytest.mark.parametrize("patterns", ["", "# comments only\n", "<document title>\n"])
def test_empty_or_placeholder_patterns_block(repo, patterns):
    (repo/".egress-patterns").write_text(patterns)
    with pytest.raises(ReleaseBlocked, match="non-placeholder"):
        check_release(repo, head(repo))


@pytest.mark.parametrize("path", ["data.html", "example.jsonl", "settings.toml", "notes.txt"])
def test_all_blob_types_checked(repo, path):
    commit(repo, path, b"private-fixture-sentinel")
    with pytest.raises(ReleaseBlocked, match="pattern matched"):
        check_release(repo, head(repo))


@pytest.mark.parametrize("path", ["corpus/input.txt", "runs/run.jsonl", "nested/source/raw.txt",
                                 ".env.production", "data/credentials.pem", "index/raw.npy"])
def test_private_paths_block(repo, path):
    commit(repo, path, b"synthetic")
    with pytest.raises(ReleaseBlocked):
        check_release(repo, head(repo))


def test_dirty_or_changed_head_blocks(repo):
    sha = head(repo)
    (repo/"README.md").write_text("dirty")
    with pytest.raises(ReleaseBlocked, match="clean"):
        check_release(repo, sha)
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "new")
    with pytest.raises(ReleaseBlocked, match="HEAD changed"):
        check_release(repo, sha)


def test_export_ignore_does_not_silently_change_archive(repo):
    commit(repo, ".gitattributes", b"README.md export-ignore\n")
    with pytest.raises(ReleaseBlocked, match="inventory"):
        check_release(repo, head(repo))


def test_tracked_pattern_file_blocks(repo):
    git(repo, "add", "-f", ".egress-patterns")
    git(repo, "commit", "-qm", "bad")
    with pytest.raises(ReleaseBlocked, match="must not be tracked"):
        check_release(repo, head(repo))
