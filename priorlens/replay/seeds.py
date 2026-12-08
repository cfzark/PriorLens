"""Keep the recorded stream identifier independent of module and method names."""
from priorlens.core import seed_for


def seed(*parts):
    return seed_for(20260312, "lin_nested_v1", *parts, scheme="sha256_64_v2")
