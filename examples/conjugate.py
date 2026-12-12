"""Quick coverage EPSS examples. Run with python -m examples.conjugate."""

from priorlens import epss


def main():
    print(f"{'Model':<16} {'Location':>8} {'EPSS':>8}")
    for model, y, center in [
        ("normal_known", [-1.2, -0.4, 0.2, 0.8, 1.1], 0.0),
        ("beta_binomial", [0, 1, 1, 0, 1], 0.5),
        ("poisson_gamma", [1, 2, 3, 0, 2], 2.0),
    ]:
        result = epss(
            {"y": y},
            model=model,
            location=center,
            method="coverage",
            candidates=[0, 1, 2],
            reps=12,
            seed=42,
        )
        print(f"{model:<16} {center:8.1f} {result.epss.iloc[0]:+8.3f}")


if __name__ == "__main__":
    main()
