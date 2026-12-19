# py-naive-bayes

A Gaussian naive Bayes classifier with class priors, variance smoothing and numerically stable log-probability scoring.

A algorithm written in Python — no third-party dependencies, no build magic, just the code and the tests that prove it behaves.

## Highlights

- Fits per-class means and variances in one pass
- Log-space scoring to avoid underflow
- Returns normalised class probabilities

Domain: algorithm. Keywords: `machine-learning`, `classification`, `probabilistic`.

## Layout

```text
.
├── naive_bayes.py           # implementation
├── demo.py               # runnable example
├── tests/
│   ├── __init__.py
│   └── test_naive_bayes.py
├── Makefile
├── CHANGELOG.md
└── .github/workflows/ci.yml
```

## Quick start

```python
from naive_bayes import GaussianNaiveBayes

model = GaussianNaiveBayes().fit(
    [[1.0], [1.2], [0.9], [8.0], [8.4], [7.9]],
    ["a", "a", "a", "b", "b", "b"],
)
print(model.predict([[1.1]]))          # ['a']
print(model.predict_proba([[1.1]]))    # [{'a': ..., 'b': ...}]
```

## API

| Symbol | Description |
| --- | --- |
| `GaussianNaiveBayes()` | Create an empty classifier. |
| `fit(features, labels)` | Estimate priors, means and variances. |
| `predict(features)` | Most likely label per sample. |
| `predict_proba(features)` | Normalised class probabilities. |

## Tests

```bash
make test
```

The suite is plain `unittest` for Python and a self-contained assert harness for C. Both run with zero external services, which keeps the build reproducible on a Raspberry Pi.

## Design notes

The Gaussian assumption is strong: features should be roughly normal and roughly independent. Variances are floored at 1e-9 to stay stable.

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Samy Alderson.
