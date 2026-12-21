"""Phase 1 tests: settings loading, secret handling, Git ignore rules and imports."""

import importlib
import shutil
import subprocess
from pathlib import Path

import pytest

from rag.config import ConfigError, Settings, get_settings, load_settings

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Environment isolation for every test lives in conftest.py.


def test_defaults_load_without_env() -> None:
    settings = load_settings(env_file=None)

    assert settings.openrouter_api_key is None
    assert settings.openrouter_model is None
    assert settings.request_timeout_seconds == 60.0
    assert settings.data_dir == Path.cwd() / "data"
    assert settings.index_dir == Path.cwd() / "index"
    assert settings.embedding_model == "BAAI/bge-small-en-v1.5"
    assert settings.reranker_model == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert settings.chunk_size == 1200
    assert settings.chunk_overlap == 150
    assert settings.search_mode == "hybrid"
    assert settings.search_rerank is True
    assert settings.exclude_patterns == ()
    assert settings.max_files == 2000
    assert settings.max_file_bytes == 2_000_000


def test_exclude_patterns_from_environment_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXCLUDE_PATTERNS", '["a/*.md", "b.md"]')

    assert load_settings(env_file=None).exclude_patterns == ("a/*.md", "b.md")


def test_environment_variables_override_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "example/model")
    monkeypatch.setenv("CHUNK_SIZE", "500")
    monkeypatch.setenv("CHUNK_OVERLAP", "50")
    monkeypatch.setenv("DATA_DIR", "docs_corpus")

    settings = load_settings(env_file=None)

    assert settings.chunk_size == 500
    assert settings.chunk_overlap == 50
    assert settings.data_dir == Path.cwd() / "docs_corpus"
    creds = settings.require_llm()
    assert creds.api_key.get_secret_value() == "test-key"
    assert creds.model == "example/model"


def test_generic_model_variable_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL", "ThinkPad")

    assert load_settings(env_file=None).openrouter_model is None


def test_fields_can_be_set_by_name() -> None:
    settings = Settings(_env_file=None, openrouter_api_key="k", openrouter_model="m")

    creds = settings.require_llm()

    assert creds.api_key.get_secret_value() == "k"
    assert creds.model == "m"


def test_env_file_is_read(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "OPENROUTER_API_KEY=file-key\nOPENROUTER_MODEL=file/model\n", encoding="utf-8"
    )

    creds = load_settings(env_file=env_file).require_llm()

    assert creds.api_key.get_secret_value() == "file-key"
    assert creds.model == "file/model"


def test_relative_paths_resolve_against_the_env_file_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    absolute_index = tmp_path / "elsewhere" / "index"
    (project / ".env").write_text(f"DATA_DIR=docs\nINDEX_DIR={absolute_index}\n", "utf-8")
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)

    settings = load_settings(env_file=project / ".env")

    assert settings.data_dir == project.resolve() / "docs"
    assert settings.index_dir == absolute_index


def test_resolved_paths_do_not_follow_a_later_change_of_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = load_settings(env_file=None)
    monkeypatch.chdir(tmp_path.parent)

    assert settings.data_dir == tmp_path / "data"
    assert settings.data_dir.is_absolute()


def test_env_file_with_utf8_bom_is_read(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_bytes(b"\xef\xbb\xbfOPENROUTER_API_KEY=bom-key\nOPENROUTER_MODEL=m\n")

    creds = load_settings(env_file=env_file).require_llm()

    assert creds.api_key.get_secret_value() == "bom-key"


def test_env_file_that_is_not_utf8_raises_config_error(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("OPENROUTER_API_KEY=k\n", encoding="utf-16")

    with pytest.raises(ConfigError, match="must be saved as UTF-8"):
        load_settings(env_file=env_file)


def test_environment_variable_beats_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("OPENROUTER_MODEL=file/model\n", encoding="utf-8")
    monkeypatch.setenv("OPENROUTER_MODEL", "env/model")

    assert load_settings(env_file=env_file).openrouter_model == "env/model"


def test_get_settings_reads_dotenv_in_working_directory_once(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("OPENROUTER_MODEL=first\n", encoding="utf-8")
    first = get_settings()

    (tmp_path / ".env").write_text("OPENROUTER_MODEL=second\n", encoding="utf-8")

    assert first.openrouter_model == "first"
    assert get_settings() is first
    get_settings.cache_clear()
    assert get_settings().openrouter_model == "second"


def test_missing_llm_settings_name_both_variables() -> None:
    settings = load_settings(env_file=None)

    with pytest.raises(ConfigError, match=r"OPENROUTER_API_KEY, OPENROUTER_MODEL"):
        settings.require_llm()


@pytest.mark.parametrize(
    ("key", "model", "expected"),
    [
        ("   ", "example/model", "OPENROUTER_API_KEY"),
        ("test-key", "  ", "OPENROUTER_MODEL"),
    ],
)
def test_blank_llm_settings_count_as_missing(
    monkeypatch: pytest.MonkeyPatch, key: str, model: str, expected: str
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", key)
    monkeypatch.setenv("OPENROUTER_MODEL", model)

    with pytest.raises(ConfigError, match=f"Missing required setting\\(s\\): {expected}\\."):
        load_settings(env_file=None).require_llm()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("CHUNK_SIZE", "0"),
        ("CHUNK_SIZE", "not-a-number"),
        ("CHUNK_OVERLAP", "-1"),
        ("REQUEST_TIMEOUT_SECONDS", "0"),
    ],
)
def test_invalid_values_raise_config_error(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ConfigError, match=name.lower()):
        load_settings(env_file=None)


def test_overlap_must_be_smaller_than_chunk_size(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHUNK_SIZE", "100")
    monkeypatch.setenv("CHUNK_OVERLAP", "100")

    with pytest.raises(ConfigError, match="chunk overlap must be at least 0 and smaller"):
        load_settings(env_file=None)


def test_secret_is_hidden_in_repr_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "sk-test-should-not-appear"
    monkeypatch.setenv("OPENROUTER_API_KEY", secret)
    monkeypatch.setenv("OPENROUTER_MODEL", "example/model")
    settings = load_settings(env_file=None)

    assert secret not in repr(settings)
    assert secret not in str(settings)
    assert secret not in repr(settings.require_llm())

    monkeypatch.setenv("CHUNK_SIZE", "invalid")
    with pytest.raises(ConfigError) as excinfo:
        load_settings(env_file=None)
    assert secret not in str(excinfo.value)


@pytest.mark.parametrize(
    "module",
    [
        "rag",
        "rag.config",
        "rag.models",
        "rag.chunking",
        "rag.ingest",
        "rag.retrieve",
        "rag.llm",
        "rag.answer",
    ],
)
def test_package_modules_import(module: str) -> None:
    assert importlib.import_module(module) is not None


def _git() -> str:
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is not installed")
    probe = subprocess.run(
        [git, "rev-parse", "--show-toplevel"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode != 0:
        pytest.skip("project is not a Git repository")
    return git


@pytest.mark.parametrize(
    "path",
    [
        ".env",
        ".env.local",
        ".venv/x",
        "index/x",
        "rag/__pycache__/x",
        "node_modules/x",
        "app.tsbuildinfo",
        "info.txt",
        "~$notes.docx",
        ".vscode/settings.json",
        ".hypothesis/x",
    ],
)
def test_secrets_and_generated_files_are_git_ignored(path: str) -> None:
    result = subprocess.run(
        [_git(), "check-ignore", "--no-index", "-q", path], cwd=PROJECT_ROOT, check=False
    )
    assert result.returncode == 0, f"{path} should be ignored by Git"


@pytest.mark.parametrize("path", [".env.example", "rag/config.py", "data/.gitkeep"])
def test_project_files_are_not_git_ignored(path: str) -> None:
    result = subprocess.run(
        [_git(), "check-ignore", "--no-index", "-q", path], cwd=PROJECT_ROOT, check=False
    )
    assert result.returncode == 1, f"{path} should not be ignored by Git"
