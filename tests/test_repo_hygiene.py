"""Guards against leaking machine-specific or personal details into a public repo."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".py", ".md", ".toml", ".usda", ".json", ".txt", ".cfg", ".yaml", ".yml", ".sh"}
# The strings to block are personal, so they are NOT stored here: list them one per line in the untracked file
# tests/private_strings.txt (git-ignored). Without that file the check is skipped.
_DENY_FILE = Path(__file__).with_name("private_strings.txt")
PRIVATE = [s.strip() for s in _DENY_FILE.read_text().splitlines() if s.strip()] if _DENY_FILE.exists() else []
VIETNAMESE = re.compile(r"[ăâđêôơưạảấầẩẫậắằẳẵặẹẻẽếềểễệịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]", re.I)


def repo_text_files():
    for p in ROOT.rglob("*"):
        if ".git" in p.parts or ".superpowers" in p.parts or not p.is_file():
            continue
        if p.suffix in TEXT_SUFFIXES and p.name != "private_strings.txt":
            yield p


@pytest.mark.skipif(not PRIVATE, reason="no tests/private_strings.txt")
def test_no_private_strings():
    for p in repo_text_files():
        txt = p.read_text(errors="ignore")
        hits = [b for b in PRIVATE if b in txt]
        assert not hits, f"{p}: {hits}"


def test_no_vietnamese_in_code():
    for p in repo_text_files():
        if p.suffix == ".py" and p.name != "test_repo_hygiene.py":  # this file holds the pattern itself
            assert not VIETNAMESE.search(p.read_text(errors="ignore")), p


def test_isaaclab_path_missing(monkeypatch):
    from so101_redcube import paths

    monkeypatch.delenv("ISAACLAB_PATH", raising=False)
    with pytest.raises(SystemExit, match="ISAACLAB_PATH"):
        paths.isaaclab_path()


def test_isaaclab_path_wrong(monkeypatch, tmp_path):
    from so101_redcube import paths

    monkeypatch.setenv("ISAACLAB_PATH", str(tmp_path))
    with pytest.raises(SystemExit, match="isaaclab_mimic"):
        paths.isaaclab_path()
