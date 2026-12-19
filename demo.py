from __future__ import annotations

from naive_bayes import GaussianNaiveBayes

def main() -> None:
    features = [[170.0], [172.0], [168.0], [180.0], [182.0], [178.0]]
    labels = ["short", "short", "short", "tall", "tall", "tall"]
    model = GaussianNaiveBayes().fit(features, labels)
    for height in (169.0, 181.0):
        probabilities = model.predict_proba([[height]])[0]
        print(height, model.predict([[height]])[0], f"{max(probabilities.values()):.2f}")


if __name__ == "__main__":
    main()
