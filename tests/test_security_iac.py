"""Repository security and IaC tests: no hardcoded secrets, secure injection, Terraform present."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {
    ".py",
    ".md",
    ".tf",
    ".yml",
    ".yaml",
    ".json",
    ".js",
    ".html",
    ".css",
    ".toml",
    ".txt",
}
SKIP_DIRS = {".venv", ".git", ".local", "__pycache__", ".pytest_cache", ".ruff_cache"}
KEY_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z_\-]{30,}"),
    re.compile(r"\bAQ\.[0-9A-Za-z_\-]{30,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"GEMINI_API_KEY\s*=\s*['\"]?(?!your-|\$|<|\"\"|'')[A-Za-z0-9_\-.]{20,}"),
]


def _files() -> list[Path]:
    out = []
    for path in ROOT.rglob("*"):
        if path.is_file() and path.suffix in TEXT_SUFFIXES and not (SKIP_DIRS & set(path.parts)):
            out.append(path)
    return out


def test_no_hardcoded_api_keys_in_repository() -> None:
    offenders = []
    for path in _files():
        if "tests" in path.relative_to(ROOT).parts:
            continue  # test fixtures intentionally contain obviously fake keys
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pattern in KEY_PATTERNS:
            if pattern.search(text):
                offenders.append(str(path.relative_to(ROOT)))
    assert not offenders, f"possible hardcoded credentials in: {offenders}"


def test_dotenv_is_gitignored_and_untracked() -> None:
    ignore = (ROOT / ".gitignore").read_text()
    assert ".env" in ignore.splitlines()
    tracked = subprocess.run(
        ["git", "ls-files", ".env"], cwd=ROOT, capture_output=True, text=True, check=False
    ).stdout
    assert tracked.strip() == ""


def test_terraform_provisions_secret_manager_without_secret_value() -> None:
    tf = ROOT / "infra" / "terraform"
    combined = "\n".join(p.read_text() for p in tf.glob("*.tf"))
    assert "google_secret_manager_secret" in combined
    assert "secret_data" not in combined, "secret values must never be stored in Terraform"
    assert "secret_key_ref" in combined
    assert "google_cloud_run_v2_job" in combined


def test_dockerfile_and_ci_do_not_embed_keys() -> None:
    for rel in ("Dockerfile", ".github/workflows/ci.yml"):
        text = (ROOT / rel).read_text()
        assert "GEMINI_API_KEY=" not in text.replace("GEMINI_API_KEY is injected", "")


def test_only_gemini_api_key_is_used_for_models() -> None:
    src = "\n".join(p.read_text() for p in (ROOT / "src").rglob("*.py"))
    for forbidden in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ELEVENLABS", "import openai"):
        assert forbidden not in src
