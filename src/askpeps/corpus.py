"""Load PEP source files and turn their reStructuredText into clean sections."""

from __future__ import annotations

import io
import re
import tarfile
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

# A fixed commit of python/peps, so the corpus and the eval numbers are reproducible.
# Set ASKPEPS_PEPS_REF=main to index the latest PEPs instead.
DEFAULT_PEPS_REF = "28335deee7de38c3aca2e76054e42355fc751917"
PEPS_TARBALL_URL = "https://codeload.github.com/python/peps/tar.gz/{ref}"
PEP_URL = "https://peps.python.org/pep-{number:04d}/"

# Sections that add noise rather than answers.
SKIP_SECTIONS = {"copyright", "references", "footnotes", "acknowledgements", "acknowledgments"}

_FILENAME = re.compile(r"^pep-(\d{4})\.rst$")
_UNDERLINE = re.compile(r"^([=\-~^\"'`#*+])\1{2,}\s*$")


@dataclass(frozen=True)
class Section:
    heading: str
    text: str
    anchor: str


@dataclass(frozen=True)
class Pep:
    number: int
    title: str
    status: str
    type: str
    created: str
    sections: list[Section] = field(default_factory=list)

    @property
    def url(self) -> str:
        return PEP_URL.format(number=self.number)


def download_peps(dest: Path, ref: str = DEFAULT_PEPS_REF) -> Path:
    """Download the python/peps repository at ``ref`` and extract only the PEP source files."""
    url = PEPS_TARBALL_URL.format(ref=ref)
    dest.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310 (fixed https URL)
        data = response.read()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for member in tar.getmembers():
            # Real PEPs live in <root>/peps/. Skip copies elsewhere, such as test fixtures.
            parts = Path(member.name).parts
            name = parts[-1]
            if member.isfile() and len(parts) == 3 and parts[1] == "peps" and _FILENAME.match(name):
                extracted = tar.extractfile(member)
                if extracted is not None:
                    (dest / name).write_bytes(extracted.read())
    return dest


def iter_pep_files(directory: Path) -> Iterator[Path]:
    for path in sorted(directory.rglob("pep-*.rst")):
        if _FILENAME.match(path.name):
            yield path


def load_peps(directory: Path) -> list[Pep]:
    return [parse_pep(path.read_text(encoding="utf-8")) for path in iter_pep_files(directory)]


def parse_pep(source: str) -> Pep:
    """Parse one PEP file: the RFC 822 style header, then the body split into sections."""
    lines = source.splitlines()
    headers, body_start = _parse_headers(lines)
    if "pep" not in headers:
        raise ValueError("not a PEP: missing 'PEP:' header")
    sections = _split_sections(lines[body_start:])
    return Pep(
        number=int(headers["pep"]),
        title=clean_title(headers.get("title", "")),
        status=headers.get("status", ""),
        type=headers.get("type", ""),
        created=headers.get("created", ""),
        sections=sections,
    )


def _parse_headers(lines: list[str]) -> tuple[dict[str, str], int]:
    headers: dict[str, str] = {}
    key: str | None = None
    i = 0
    # Some PEPs start with a comment block before the header.
    while i < len(lines) and (not lines[i].strip() or lines[i].startswith("..")):
        if lines[i].startswith(".."):
            i += 1
            while i < len(lines) and lines[i].startswith(" "):
                i += 1
        else:
            i += 1
    while i < len(lines) and lines[i].strip():
        line = lines[i]
        if line[0].isspace() and key is not None:
            headers[key] += " " + line.strip()
        elif ":" in line:
            name, _, value = line.partition(":")
            key = name.strip().lower()
            headers[key] = value.strip()
        i += 1
    return headers, i


def _split_sections(lines: list[str]) -> list[Section]:
    sections: list[Section] = []
    heading = "Introduction"
    buffer: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        is_title = (
            line.strip()
            and not line[0].isspace()
            and not _UNDERLINE.match(line)
            and _UNDERLINE.match(nxt)
            and len(nxt.rstrip()) >= len(line.rstrip())
        )
        if is_title:
            _flush(sections, heading, buffer)
            heading, buffer = line.strip(), []
            i += 2
            continue
        if _UNDERLINE.match(line) and nxt.strip() and i + 2 < len(lines) and _UNDERLINE.match(lines[i + 2]):
            # Over- and underlined title.
            _flush(sections, heading, buffer)
            heading, buffer = nxt.strip(), []
            i += 3
            continue
        buffer.append(line)
        i += 1
    _flush(sections, heading, buffer)
    return sections


def _flush(sections: list[Section], heading: str, buffer: list[str]) -> None:
    if heading.lower() in SKIP_SECTIONS:
        return
    text = clean_rst("\n".join(buffer))
    if text:
        sections.append(
            Section(heading=" ".join(clean_rst(heading).split()), text=text, anchor=slugify(heading))
        )


def clean_title(text: str) -> str:
    """Clean a one-line title: markup, backslash escapes and repeated spaces."""
    return " ".join(re.sub(r"\\(.)", r"\1", clean_rst(text)).split())


def slugify(heading: str) -> str:
    """Approximate the anchor ids that docutils gives section titles."""
    slug = re.sub(r"[^a-z0-9]+", "-", clean_rst(heading).lower())
    return slug.strip("-")


_ROLE = re.compile(r":(pep|rfc)(?::[a-z]+)?:`([^`<]*?)(?:\s*<[^>]*>)?`", re.IGNORECASE)
_GENERIC_ROLE = re.compile(r":[a-zA-Z:+-]+:`~?!?([^`<]*?)(?:\s*<[^>]*>)?`")
_LINK = re.compile(r"`([^`<]+?)\s*<[^>]+>`__?")
_REF = re.compile(r"`([^`]+)`_{1,2}")
_LITERAL = re.compile(r"``([^`]+)``")
_FOOTNOTE = re.compile(r"\s*\[(?:#[\w-]*|\d+|\*)\]_")


def clean_rst(text: str) -> str:
    """Strip reStructuredText markup but keep the words and code a reader would see."""
    kept: list[str] = []
    skipping_block = False
    for line in text.splitlines():
        stripped = line.strip()
        if skipping_block:
            if stripped and not line[0].isspace():
                skipping_block = False
            else:
                continue
        if stripped.startswith(".. _") or stripped.startswith(".. ["):
            continue
        if stripped.startswith(".."):
            directive = stripped[2:].strip()
            # Keep the body of code blocks and notes; drop comments, images, raw HTML.
            if re.match(r"(code-block|code|sourcecode|note|warning|important|tip|attention)::", directive):
                continue
            skipping_block = True
            continue
        kept.append(line.rstrip())

    out = "\n".join(kept)
    out = _ROLE.sub(lambda m: f"{m.group(1).upper()} {m.group(2).strip()}", out)
    out = _GENERIC_ROLE.sub(r"\1", out)
    out = _LINK.sub(r"\1", out)
    out = _LITERAL.sub(r"\1", out)
    out = _REF.sub(r"\1", out)
    out = _FOOTNOTE.sub("", out)
    out = out.replace("::\n", ":\n")
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()
