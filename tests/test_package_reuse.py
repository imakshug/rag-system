"""Phase 4 test: the package works when installed into another project.

Builds a wheel, installs it into a separate folder and, from yet another working
folder, builds an index and searches it with explicit paths. The wheel's own
dependencies come from this environment, so nothing large is downloaded.
"""

import json
import os
import shutil
import subprocess
import sys
import textwrap
import zipfile
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SCRIPT = textwrap.dedent(
    """
    import hashlib, json, math, sys
    from pathlib import Path

    import rag
    from rag.config import Settings
    from rag.index import open_index
    from rag.ingest import build_index_from_settings, current_spec
    from rag.retrieve import Retriever

    class Embedder:
        model_name, revision, dimension = "fake/model", "fake-revision", 8

        def _vector(self, text):
            digest = hashlib.sha256(text.encode()).digest()
            raw = [digest[i] - 127.5 for i in range(self.dimension)]
            norm = math.sqrt(sum(x * x for x in raw))
            return [x / norm for x in raw]

        def embed_documents(self, texts):
            return [self._vector(t) for t in texts]

        def embed_query(self, text):
            return self._vector(text)

    data, index = Path(sys.argv[1]), Path(sys.argv[2])
    settings = Settings(
        _env_file=None,
        data_dir=data,
        index_dir=index,
        embedding_model="fake/model",
        embedding_model_revision="fake-revision",
    )
    embedder = Embedder()
    report, _ = build_index_from_settings(settings, embedder)
    target = next(c for c in report.chunks if c.source == "b.md")
    with Retriever(open_index(index, current_spec(settings)), embedder) as retriever:
        top = retriever.search(target.heading + "\\n\\n" + target.text, k=1)[0]
    print(json.dumps({"module": rag.__file__, "top": top.chunk.source}))
    """
)


def _files(folder: Path) -> set[str]:
    return {p.relative_to(folder).as_posix() for p in folder.rglob("*")}


def test_installed_wheel_searches_with_explicit_paths_from_another_folder(
    tmp_path: Path,
) -> None:
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv is not installed")
    dist, site, work = tmp_path / "dist", tmp_path / "site", tmp_path / "work"
    data, index = tmp_path / "corpus", tmp_path / "search-index"
    work.mkdir()
    data.mkdir()
    (data / "a.md").write_text("# A\n\nFirst page.\n", encoding="utf-8")
    (data / "b.md").write_text("# B\n\nSecond page.\n", encoding="utf-8")

    subprocess.run([uv, "build", "-q", "--out-dir", str(dist), str(PROJECT_ROOT)], check=True)
    wheel = next(dist.glob("*.whl"))
    names = zipfile.ZipFile(wheel).namelist()
    assert all(n.startswith("rag/") or ".dist-info/" in n for n in names), "only rag/ ships"
    subprocess.run(
        [
            uv,
            "pip",
            "install",
            "-q",
            "--no-deps",
            "--target",
            str(site),
            str(wheel),
            "--python",
            sys.executable,
        ],
        check=True,
    )
    installed_before = _files(site / "rag")

    env = {**os.environ, "PYTHONPATH": str(site), "PYTHONDONTWRITEBYTECODE": "1"}
    for name in ("DATA_DIR", "INDEX_DIR", "EMBEDDING_MODEL", "EMBEDDING_MODEL_REVISION"):
        env.pop(name, None)
    result = subprocess.run(
        [sys.executable, "-c", SCRIPT, str(data), str(index)],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    output = json.loads(result.stdout.strip().splitlines()[-1])
    assert Path(output["module"]).resolve().is_relative_to(site.resolve())
    assert output["top"] == "b.md"
    assert (index / "ACTIVE").is_file()
    assert _files(work) == set(), "nothing may be written to the working folder"
    assert _files(site / "rag") == installed_before, "the installed package must not change"
