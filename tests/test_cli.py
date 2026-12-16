import io
import json
import tarfile
from pathlib import Path
from typing import Any

import pytest

from askpeps import cli, index, models
from askpeps.evals import Grade
from askpeps.models import HashingEmbedder, OverlapReranker
from tests.conftest import FakeClient, fake_response, text_block


class FakeAnthropic(FakeClient):
    def __init__(self) -> None:
        super().__init__(fake_response([text_block("It assigns inside expressions.", [(0, "quote")])]))
        self.messages = self

    def parse(self, **kwargs: Any) -> Any:
        response = fake_response([], model=kwargs["model"])
        response.parsed_output = Grade(correctness="yes", faithful=True, reason="ok")
        return response


@pytest.fixture
def env(tmp_path: Path, peps_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ASKPEPS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ASKPEPS_PRICES_FILE", str(Path(__file__).parent.parent / "prices.json"))
    monkeypatch.setattr(models, "FastEmbedEmbedder", lambda model: HashingEmbedder())
    monkeypatch.setattr(index, "FastEmbedEmbedder", lambda model: HashingEmbedder())
    monkeypatch.setattr(index, "FastEmbedReranker", lambda model: OverlapReranker())
    monkeypatch.setattr("anthropic.Anthropic", FakeAnthropic)

    # `download` reads a tarball of the python/peps repo: serve one built from the fixtures.
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for path in peps_dir.glob("pep-*.rst"):
            tar.add(path, arcname=f"peps-main/peps/{path.name}")
        tar.add(Path(__file__), arcname="peps-main/not-a-pep.py")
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
    assert "It assigns inside expressions. [1]" in printed
    assert "$" in printed

    assert cli.main(["eval-answers", "--dataset", str(dataset), "--out", str(out)]) == 0
    assert "`claude-opus-5-5`" in (out / "answers.md").read_text()
    assert json.loads((out / "answers-claude-opus-5-5.json").read_text())["correct"] == 1.0

    started: dict[str, Any] = {}
    monkeypatch.setattr("uvicorn.run", lambda app, host, port: started.update(host=host, port=port))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    assert cli.main(["serve", "--port", "9000"]) == 0
    assert started == {"host": "127.0.0.1", "port": 9000}
    assert "/ask is disabled" in capsys.readouterr().err

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    assert cli.main(["serve"]) == 0


def test_index_without_download(env: Path) -> None:
    with pytest.raises(FileNotFoundError):
        cli.main(["index"])
