"""Check the public checkout and its documentation without network access."""
import ast
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
SKIP = {".git", ".venv", "__pycache__", "build", "dist", "results", "figures", ".pytest_cache"}
TEXT = {".md", ".py", ".stan", ".json", ".yaml", ".yml", ".toml", ".in", ".sh",
        ".csv", ".svg", ".txt", ".rst", ".cfg", ".tsv", ".html"}
# Match file references in command examples as well as Markdown links.
INPUT = re.compile(r"(?<![\w/])(?:examples|tests/fixtures|docs/assets|tools)/[\w./-]+\.(?:yaml|json|py|stan|ipynb|sh)\b")


def text_files(root):
    """Inspect source and documentation as UTF-8. Binary assets are link targets only."""
    for base, dirs, names in os.walk(root):
        base = Path(base)
        dirs[:] = [d for d in dirs if d not in SKIP and not d.endswith(".egg-info")]
        for name in dirs + names:
            if (base / name).is_symlink():
                raise ValueError(f"Nonportable symlink: {base / name}")
        for name in names:
            path = base / name
            if path.suffix.lower() in TEXT or name in {".gitignore", ".gitattributes", "PKG-INFO"}:
                yield path, path.read_text(encoding="utf-8")


def prose(text):
    """Omit fenced code blocks when finding headings and Markdown links."""
    fence = ""
    for line in text.splitlines():
        stripped = line.lstrip()
        if fence:
            if stripped.startswith(fence) and not stripped.rstrip().strip(fence[0]):
                fence = ""
        elif match := re.match(r"`{3,}|~{3,}", stripped):
            fence = match.group()
        else:
            yield line


def anchors(text):
    """Collect explicit IDs and GitHub-style fragments for the guides' # headings."""
    used = set()
    for line in prose(text):
        used.update(re.findall(r"""<(?:a|h[1-6])\b[^>]*\b(?:name|id)=["']([^"']+)["']""", line, re.I))
        heading = re.match(r"^ {0,3}#{1,6}\s+(.+)", line)
        if not heading:
            continue
        title = re.sub(r"\s+#+\s*$", "", heading.group(1)).strip()
        title = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", title)
        title = re.sub(r"<[^>]+>", "", title)
        slug = re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
        candidate = slug
        i = 0
        while candidate in used:
            i += 1
            candidate = f"{slug}-{i}"
        used.add(candidate)
    return used


def link_errors(root, pages):
    sections = {path: anchors(text) for path, text in pages.items()}
    for path, text in pages.items():
        for name in INPUT.findall(text):
            if not (root / name).is_file():
                yield f"{path.name}: missing example input {name}"
        for line in prose(text):
            for target in re.findall(r"\]\(\s*<?([^>\s)]+)>?(?:\s+[^)]*)?\)", line):
                url = urlsplit(target)
                if url.scheme or url.netloc:
                    continue
                dest = (path.parent / unquote(url.path)).resolve() if url.path else path
                if not dest.is_relative_to(root) or not dest.exists():
                    yield f"{path.name}: missing local target {target}"
                elif url.fragment and dest.suffix.lower() == ".md":
                    if unquote(url.fragment) not in sections.get(dest, set()):
                        yield f"{path.name}: missing Markdown section {target}"


class DocumentationTests(unittest.TestCase):
    def test_portability_and_links(self):
        # Split the literals so this test does not match its own source.
        forbidden = ("/ho" "me/", "/nf" "s/", "stats_" "dept", "/Users" "/")
        pages = {}
        for path, text in text_files(ROOT):
            with self.subTest(file=path.relative_to(ROOT)):
                self.assertFalse(any(x in text for x in forbidden), "Machine-specific path")
            if path.suffix.lower() == ".md":
                pages[path] = text
        self.assertEqual(list(link_errors(ROOT, pages)), [])

    def test_observed_inputs(self):
        for example in ("midge", "eight_schools", "lupus"):
            path = ROOT / "examples/preset" / f"{example}.json"
            self.assertTrue(path.is_file(), str(path))

    def test_method_options(self):
        source = (ROOT / "priorlens/methods/registry.py").read_text(encoding="utf-8")
        resolver = next(n for n in ast.parse(source).body
                        if isinstance(n, ast.FunctionDef) and n.name == "resolve_method")
        allowed = next(ast.literal_eval(n.value) for n in resolver.body
                       if isinstance(n, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == "allowed" for t in n.targets))
        catalog = (ROOT / "docs/architecture.md").read_text(encoding="utf-8")
        # A mention in the overview or budget table is not a parameter definition.
        reference = catalog.partition('name="manifest-method-options"')[2].partition("</details>")[0]
        documented = set(re.findall(r"^\|\s*`([a-z_]+)`\s*\|", reference, re.MULTILINE))
        self.assertSetEqual(documented, allowed)

    def test_epss_parameters(self):
        from dataclasses import fields
        from inspect import Parameter, signature
        from priorlens import epss
        from priorlens.execution.request import AnalysisRequest

        expected = {p.name for p in signature(epss).parameters.values()
                    if p.kind != Parameter.VAR_KEYWORD and not p.name.startswith("_")}
        expected.update(field.name for field in fields(AnalysisRequest))
        documented = set()
        for name in ("preset.md", "general.md", "architecture.md"):
            text = (ROOT / "docs" / name).read_text(encoding="utf-8")
            for line in prose(text):
                if match := re.fullmatch(r"#{2,4} `([a-z_][a-z0-9_]*)`", line):
                    documented.add(match.group(1))
        self.assertSetEqual(documented, expected)


class LinkCheckerTests(unittest.TestCase):
    def test_sections_and_binary_assets(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            page = root / "guide.md"
            for name in ("plot.pdf", "image.png", "raw.bin"):
                (root / name).write_bytes(b"\xff\x00")
            page.write_text("## `risk_aggregation`\n## Results!\n## Results!\n"
                            "```sh\n# dummy\n```\n", encoding="utf-8")
            readme = root / "README.md"
            readme.write_text("## Quick start\n[local](#quick-start) [risk](guide.md#risk_aggregation)\n"
                              "[second](guide.md#results-1) [plot](plot.pdf#page=2) ![](image.png)",
                              encoding="utf-8")
            pages = dict(text_files(root))
            self.assertEqual(set(pages), {page, readme})
            self.assertEqual(list(link_errors(root, pages)), [])
            for target in ("#missing", "guide.md#dummy", "guide.md#typo", "missing.pdf"):
                with self.subTest(target=target):
                    broken = {**pages, readme: f"[broken]({target})"}
                    self.assertIn(target, "\n".join(link_errors(root, broken)))
