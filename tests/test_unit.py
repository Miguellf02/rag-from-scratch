"""Offline unit tests: no Ollama needed. The network calls are replaced with monkeypatched fakes."""
import importlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import requests

import rag


def test_load_chunks_splits_paragraphs_and_drops_titles(tmp_path: Path) -> None:
    (tmp_path / "b.md").write_text("# Title B\n\n**Beta:** second file.\n", encoding="utf-8")
    (tmp_path / "a.md").write_text(
        "# Title A\n\n**Alpha:** first.\n\n\n\n  **Gamma:** spans\ntwo lines.  \n\n## Subtitle\n", encoding="utf-8"
    )
    (tmp_path / "ignored.txt").write_text("not markdown", encoding="utf-8")

    chunks = rag.load_chunks(tmp_path)

    # files in sorted order, blank lines split, whitespace stripped, title-only chunks removed
    assert chunks == ["**Alpha:** first.", "**Gamma:** spans\ntwo lines.", "**Beta:** second file."]


def test_load_chunks_keeps_heading_with_body(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("# Heading\nbody on the next line", encoding="utf-8")
    assert rag.load_chunks(tmp_path) == ["# Heading\nbody on the next line"]


def test_real_docs_have_no_title_chunks() -> None:
    chunks = rag.load_chunks(Path(__file__).parent.parent / "docs")
    assert chunks
    assert not any(c.startswith("#") and "\n" not in c for c in chunks)


def test_normalize_gives_unit_rows() -> None:
    m = np.array([[3.0, 4.0], [0.0, 2.0]])
    np.testing.assert_allclose(np.linalg.norm(rag.normalize(m), axis=-1), [1.0, 1.0])


@pytest.fixture
def fake_embed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replaces embed() so the question always maps to the direction (1, 1, 0)."""
    monkeypatch.setattr(rag, "embed", lambda texts: np.array([[1.0, 1.0, 0.0]] * len(texts)))


@pytest.mark.usefixtures("fake_embed")
def test_retrieve_ranks_by_cosine_and_truncates_to_k() -> None:
    chunks = ["x", "y", "z", "xy"]
    # Lengths differ on purpose: only the direction should matter.
    vectors = np.array([[5.0, 0.0, 0.0], [0.0, 0.1, 0.1], [0.0, 0.0, 2.0], [3.0, 3.0, 0.0]])

    hits = rag.retrieve("q", chunks, vectors, k=3)

    assert [i for i, _ in hits] == [3, 0, 1]
    assert hits[0][1] == pytest.approx(1.0)
    assert hits[1][1] == pytest.approx(1 / np.sqrt(2))
    assert hits[2][1] == pytest.approx(0.5)
    assert all(isinstance(i, int) and isinstance(s, float) for i, s in hits)


@pytest.mark.usefixtures("fake_embed")
def test_retrieve_always_returns_k_even_when_nothing_is_relevant() -> None:
    vectors = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0], [1.0, 0.0, 0.0]])
    hits = rag.retrieve("q", ["a", "b", "c"], vectors, k=2)
    assert len(hits) == 2
    assert hits[0][0] == 2


@pytest.mark.usefixtures("fake_embed")
def test_retrieve_rejects_misaligned_inputs() -> None:
    with pytest.raises(ValueError, match="aligned"):
        rag.retrieve("q", ["a", "b"], np.array([[1.0, 0.0, 0.0]]), k=1)


def test_build_prompt_contains_chunks_question_and_refusal() -> None:
    prompt = rag.build_prompt("What is QBER?", ["chunk one", "chunk two"])
    assert "chunk one\n\nchunk two" in prompt
    assert prompt.endswith("Question: What is QBER?")
    assert "say that you don't know" in prompt
    assert "nothing else" in prompt


class FakeResponse:
    def __init__(self, status_code: int, body: dict[str, Any] | None = None) -> None:
        self.status_code = status_code
        self._body = body or {}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")

    def json(self) -> dict[str, Any]:
        return self._body


def test_unreachable_ollama_gives_friendly_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise requests.ConnectionError("connection refused")

    monkeypatch.setattr(rag.requests, "post", refuse)
    with pytest.raises(rag.OllamaError, match="Ollama is not running") as exc:
        rag.embed(["hello"])
    assert exc.value.__suppress_context__  # raised `from None`: no chained traceback


def test_missing_model_tells_how_to_pull(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rag.requests, "post", lambda *a, **kw: FakeResponse(404))
    with pytest.raises(rag.OllamaError, match=f"ollama pull {rag.CHAT_MODEL}"):
        rag.ask_llm("hi")


def test_ask_llm_sends_deterministic_options(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: dict[str, Any] = {}

    def fake_post(url: str, json: dict[str, Any], timeout: int) -> FakeResponse:
        sent.update(url=url, json=json)
        return FakeResponse(200, {"message": {"content": "answer"}})

    monkeypatch.setattr(rag.requests, "post", fake_post)
    assert rag.ask_llm("prompt") == "answer"
    assert sent["url"] == f"{rag.OLLAMA_URL}/api/chat"
    assert sent["json"]["options"] == {"temperature": 0, "seed": 42}
    assert sent["json"]["stream"] is False


def test_settings_can_be_overridden_by_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_URL", "http://ollama:1234")
    monkeypatch.setenv("CHAT_MODEL", "other-model")
    monkeypatch.setenv("TOP_K", "5")
    try:
        importlib.reload(rag)
        assert rag.OLLAMA_URL == "http://ollama:1234"
        assert rag.CHAT_MODEL == "other-model"
        assert rag.TOP_K == 5
        assert rag.EMBED_MODEL == "nomic-embed-text"
    finally:
        monkeypatch.undo()
        importlib.reload(rag)  # restore the defaults for the other tests
