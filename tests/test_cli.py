import io
import json
import tarfile
from pathlib import Path
from typing import Any

import pytest

from askpeps import cli, index, models
from askpeps import llm as llm_module
from askpeps.llm import LLMError
from askpeps.models import HashingEmbedder, OverlapReranker
from tests.conftest import FakeLLM, answer_reply


def fake_make_llm(provider: str, model: str | None = None, thinking_level: str | None = None) -> FakeLLM:
    def reply(system: str, prompt: str) -> dict[str, Any]:
        if "grader" in system:
            return {"correctness": "yes", "faithful": True, "reason": "ok"}
        return answer_reply("It assigns inside expressions [1].")

    return FakeLLM(reply, name=model or "gemini-3.5-flash-lite")


@pytest.fixture
def env(tmp_path: Path, peps_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ASKPEPS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ASKPEPS_PRICES_FILE", str(Path(__file__).parent.parent / "prices.json"))
    monkeypatch.setattr(models, "FastEmbedEmbedder", lambda model: HashingEmbedder())
    monkeypatch.setattr(index, "FastEmbedEmbedder", lambda model: HashingEmbedder())
    monkeypatch.setattr(index, "FastEmbedReranker", lambda model: OverlapReranker())
    monkeypatch.setattr(llm_module, "make_llm", fake_make_llm)

    # `download` reads a tarball of the python/peps repo: serve one built from the fixtures.
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for path in peps_dir.glob("pep-*.rst"):
            tar.add(path, arcname=f"peps-main/peps/{path.name}")
        tar.add(Path(__file__), arcname="peps-main/not-a-pep.py")
        decoy = next(peps_dir.glob("pep-*.rst"))
        tar.add(decoy, arcname="peps-main/pep_sphinx_extensions/tests/peps/pep-9999.rst")
    monkeypatch.setattr("urllib.request.urlopen", lambda url, timeout: io.BytesIO(buffer.getvalue()))
    return tmp_path


def test_full_flow(env: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    assert cli.main(["download"]) == 0
    assert "Downloaded 2 PEPs" in capsys.readouterr().out

    assert cli.main(["index"]) == 0
    assert "Indexed 2 PEPs" in capsys.readouterr().out

    assert cli.main(["search", "walrus operator", "--mode", "bm25"]) == 0
    assert "PEP 9001" in capsys.readouterr().out

    dataset = env / "q.jsonl"
    dataset.write_text(
        json.dumps(
            {"id": "k1", "question": "walrus?", "kind": "keyword", "gold_peps": [9001], "reference": "r"}
        )
        + "\n"
    )
    out = env / "results"
    assert cli.main(["eval-retrieval", "--dataset", str(dataset), "--out", str(out)]) == 0
    assert "`hybrid+rerank`" in (out / "retrieval.md").read_text()
    assert len(json.loads((out / "retrieval.json").read_text())) == 4

    assert cli.main(["ask", "What is the walrus operator?"]) == 0
    printed = capsys.readouterr().out
    assert "It assigns inside expressions [1]." in printed
    assert "1000 in / 200 out tokens" in printed

    assert cli.main(["eval-answers", "--dataset", str(dataset), "--out", str(out)]) == 0
    assert "`gemini-3.5-flash-lite`" in (out / "answers.md").read_text()
    assert json.loads((out / "answers-gemini-3.5-flash-lite.json").read_text())["correct"] == 1.0

    hits_file = env / "hits.jsonl"
    assert cli.main(["retrieve", "--dataset", str(dataset), "--out", str(hits_file)]) == 0
    assert json.loads(hits_file.read_text())["hits"][0][0].startswith("pep9001-")
    cached_out = env / "cached"
    args = [
        "eval-answers",
        "--dataset",
        str(dataset),
        "--search-results",
        str(hits_file),
        "--out",
        str(cached_out),
    ]
    assert cli.main(args) == 0
    assert json.loads((cached_out / "answers-gemini-3.5-flash-lite.json").read_text())["correct"] == 1.0

    started: dict[str, Any] = {}
    monkeypatch.setattr("uvicorn.run", lambda app, host, port: started.update(host=host, port=port))
    assert cli.main(["serve", "--port", "9000"]) == 0
    assert started == {"host": "127.0.0.1", "port": 9000}
    monkeypatch.setenv("ASKPEPS_ASK_PER_MINUTE", "5")
    assert cli.main(["serve"]) == 0

    def no_key(*args: Any) -> None:
        raise LLMError("Set GEMINI_API_KEY")

    monkeypatch.setattr(llm_module, "make_llm", no_key)
    assert cli.main(["serve"]) == 0
    assert "/ask is disabled" in capsys.readouterr().err


def test_index_without_download(env: Path) -> None:
    with pytest.raises(FileNotFoundError):
        cli.main(["index"])
