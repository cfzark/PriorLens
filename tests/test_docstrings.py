"""Run examples in package docstrings as part of unittest discovery."""
import doctest
from importlib import import_module
from pathlib import Path


def load_tests(loader, tests, pattern):
    """Keep related prompts in one namespace per docstring."""
    root = Path(__file__).resolve().parents[1]
    for source in sorted((root / "priorlens").rglob("*.py")):
        if b">>>" not in source.read_bytes():
            continue
        module = source.relative_to(root).with_suffix("")
        if module.name == "__init__":
            module = module.parent
        tests.addTests(doctest.DocTestSuite(import_module(".".join(module.parts))))
    return tests
