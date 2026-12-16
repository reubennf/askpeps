from pathlib import Path

import pytest

from askpeps.corpus import clean_rst, load_peps, parse_pep, slugify


def test_parses_header_and_sections(peps_dir: Path) -> None:
    peps = {p.number: p for p in load_peps(peps_dir)}
    pep = peps[9001]
    assert pep.title == "Assignment Expressions for **Testing**"
    assert pep.status == "Final"
    assert pep.url == "https://peps.python.org/pep-9001/"
    assert [s.heading for s in pep.sections] == ["Abstract", "Rationale", "Walrus details"]


def test_skips_references_and_copyright(peps_dir: Path) -> None:
    pep = next(p for p in load_peps(peps_dir) if p.number == 9001)
    body = " ".join(s.text for s in pep.sections)
    assert "public domain" not in body
    assert "Ignored reference" not in body


def test_cleans_markup_but_keeps_code(peps_dir: Path) -> None:
    pep = next(p for p in load_peps(peps_dir) if p.number == 9001)
    abstract, rationale = pep.sections[0].text, pep.sections[1].text
    assert "NAME := expr" in abstract
    assert "PEP 572" in abstract
    assert "docs for more" in abstract
    assert "while (chunk := f.read()):" in rationale
    assert "diagram.png" not in rationale
    assert "[#ref]_" not in rationale


def test_rejects_non_pep() -> None:
    with pytest.raises(ValueError):
        parse_pep("Title: no number\n\nBody")


def test_header_continuation_and_leading_comment() -> None:
    pep = parse_pep(".. comment\n   more\n\nPEP: 1\nTitle: Long\n  title\nStatus: Active\n\nBody text.\n")
    assert pep.title == "Long title"
    assert pep.sections[0].heading == "Introduction"


def test_overlined_titles() -> None:
    pep = parse_pep("PEP: 2\nTitle: T\n\n=====\nIntro\n=====\n\nHello.\n")
    assert pep.sections[0].heading == "Intro"


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        (":pep:`8`", "PEP 8"),
        (":func:`os.scandir`", "os.scandir"),
        (":ref:`label <target>`", "label"),
        ("``x``", "x"),
        ("`text`_", "text"),
    ],
)
def test_clean_rst_roles(raw: str, clean: str) -> None:
    assert clean_rst(raw) == clean


def test_slugify() -> None:
    assert slugify("Relative precedence of ``:=``") == "relative-precedence-of"
    assert slugify("Specification") == "specification"
