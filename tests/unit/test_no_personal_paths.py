"""Tracked files must not contain a developer's home directory: this repository is public."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HOME_PATH = r"(/Users|/home)/[a-z][a-z0-9_.-]+/"
# Accounts that exist on shared images, not people.
SHARED_ACCOUNTS = ("/home/runner/", "/home/ubuntu/", "/home/ec2-user/", "/home/sagemaker-user/")

# Files that already contain one. Remove the entry when a file is cleaned; never add one.
KNOWN_GAPS = {
    "backups/first3_epochs/epoch_losses.txt",
    "environment.yml",
    "scripts/ops/patch_missing_images.py",
    "scripts/ops/run_image_patcher.sh",
    "scripts/ops/setup_rclone_upload.sh",
}


def _files_with_home_paths() -> set[str]:
    done = subprocess.run(
        ["git", "grep", "-I", "-o", "-E", HOME_PATH], cwd=REPO, capture_output=True, text=True
    )
    assert done.returncode in (0, 1), done.stderr  # 1 means no match
    hits = (line.partition(":") for line in done.stdout.splitlines())
    return {name for name, _, path in hits if path not in SHARED_ACCOUNTS}


def test_pattern_recognises_home_directories():
    assert re.search(HOME_PATH, "root = '/Users/" + "someone/project'")
    assert not re.search(HOME_PATH, "/opt/ml/input/data/")


def test_no_new_file_contains_a_home_directory():
    new = _files_with_home_paths() - KNOWN_GAPS
    assert not new, f"use a relative path or an environment variable: {sorted(new)}"


def test_known_gaps_are_still_gaps():
    fixed = KNOWN_GAPS - _files_with_home_paths()
    assert not fixed, f"cleaned; remove from KNOWN_GAPS: {sorted(fixed)}"
