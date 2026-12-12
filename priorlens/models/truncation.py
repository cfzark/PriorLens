"""Explicit common support for a Stan joint kernel, on its natural parameter scale."""

import math
import re

from priorlens.core import DefinitionError


def bounded_stan_source(source, bounds):
    """Narrow named scalar real parameters; reject unsupported declarations.

    Only the parameters block is edited. Stan then applies the correct bounded
    transform and Jacobian in every fit. Unlisted parameters are untouched.
    """
    if not isinstance(bounds, dict) or not bounds:
        raise DefinitionError("truncation must map each bounded Stan parameter to [lower, upper]")
    # Mask comments and string literals without changing declaration offsets.
    code = re.sub(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"', lambda m: " " * len(m[0]), source, flags=re.S)
    blocks = [m for m in re.finditer(r"\b(?:(transformed)\s+)?parameters\s*\{", code) if not m[1]]
    if len(blocks) != 1 or re.search(r"#\s*include\b", code):
        raise DefinitionError("truncation requires a self-contained Stan file with one parameters block")
    start = blocks[0].end()
    end = code.find("}", start)
    if end < 0 or "{" in code[start:end]:
        raise DefinitionError("Unsupported Stan parameters block for truncation")
    edits = []
    for name, pair in bounds.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
            raise DefinitionError("truncation keys must be scalar parameter names")
        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in pair)
            or not pair[0] < pair[1]
        ):
            raise DefinitionError(f"{name}: supply two finite, increasing bounds")
        lo, hi = map(float, pair)
        if lo >= hi:
            raise DefinitionError(f"{name}: bounds coincide in floating-point precision")
        pat = rf"(?:^|(?<=;))\s*(real)(?:\s*<([^<>;]+)>)?\s+{name}\s*;"
        match = re.search(pat, code[start:end])
        if match is None:
            raise DefinitionError(f"{name}: expected a scalar real declaration in parameters")
        for constraint in match[2].split(",") if match[2] else ():
            part = re.fullmatch(
                r"\s*(lower|upper)\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*", constraint
            )
            if not part:
                raise DefinitionError(f"{name}: only literal Stan lower/upper bounds can be narrowed")
            if (part[1] == "lower" and lo < float(part[2])) or (part[1] == "upper" and hi > float(part[2])):
                raise DefinitionError(f"{name}: truncation cannot widen the original support")
        edits.append(
            (start + match.start(1), start + match.end(), f"real<lower={lo!r}, upper={hi!r}> {name};")
        )
    for left, right, replacement in sorted(edits, reverse=True):
        source = source[:left] + replacement + source[right:]
    return source
