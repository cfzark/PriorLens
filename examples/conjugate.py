"""Quick coverage EPSS examples. Run with python -m examples.conjugate."""
from priorlens import epss


def main():
    for model, y, center in [
        ("normal_known", [-1.2, -0.4, 0.2, 0.8, 1.1], 0.0),
        ("beta_binomial", [0, 1, 1, 0, 1], 0.5),
        ("poisson_gamma", [1, 2, 3, 0, 2], 2.0),
    ]:
        result = epss({"y": y}, model=model, location=center,
                      method="coverage", candidates=[0, 1, 2], reps=12, seed=42)
        print(model, result[["location", "epss"]].to_string(index=False))


if __name__ == "__main__":
    main()
