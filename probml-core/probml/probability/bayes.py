
class BayesianUpdater:

    def __init__(self, priors: dict[str, float]):
        if not priors:
            raise ValueError("Priors cannot be empty.")

        if any(p < 0 or p > 1 for p in priors.values()):
            raise ValueError("Each prior must be between 0 and 1.")

        if abs(sum(priors.values()) - 1.0) > 1e-9:
            raise ValueError("Priors must sum to 1.")

        self.beliefs = priors.copy()

    def total_probability(self, likelihoods: dict[str, float]) -> float:

        if set(likelihoods) != set(self.beliefs):
            raise ValueError("Likelihoods must match the prior hypotheses.")

        if any(p < 0 or p > 1 for p in likelihoods.values()):
            raise ValueError("Each likelihood must be between 0 and 1.")

        return sum(
            likelihoods[h] * self.beliefs[h]
            for h in self.beliefs
        )

    def update(self, likelihoods: dict[str, float]) -> dict[str, float]:

        evidence_probability = self.total_probability(likelihoods)

        if evidence_probability == 0:
            raise ValueError("Evidence has zero probability.")

        posterior = {}

        for hypothesis in self.beliefs:
            posterior[hypothesis] = (
                likelihoods[hypothesis] * self.beliefs[hypothesis]
            ) / evidence_probability

        self.beliefs = posterior.copy()

        return self.beliefs.copy()

    def sequential_update(
        self,
        evidence_stream: list[dict[str, float]]
    ) -> list[dict[str, float]]:

        history = []

        for likelihoods in evidence_stream:
            posterior = self.update(likelihoods)
            history.append(posterior.copy())

        return history


if __name__ == "__main__":

    print("Running bayes.py tests...\n")

    priors = {
        "B1": 0.5,
        "B2": 0.5
    }

    likelihoods = {
        "B1": 0.8,
        "B2": 0.3
    }

    model = BayesianUpdater(priors)

    posterior = model.update(likelihoods)

    assert abs(posterior["B1"] - 0.7272727273) < 1e-9
    assert abs(posterior["B2"] - 0.2727272727) < 1e-9

    print("Test 1: Box and ball problem PASSED")
    print("Posterior:", posterior)

    assert abs(sum(posterior.values()) - 1.0) < 1e-9

    print("Test 2: Posterior normalization PASSED")

    model = BayesianUpdater({
        "H1": 0.5,
        "H2": 0.3,
        "H3": 0.2
    })

    probability = model.total_probability({
        "H1": 0.8,
        "H2": 0.3,
        "H3": 0.1
    })

    assert abs(probability - 0.51) < 1e-9

    print("Test 3: Total probability PASSED")

    model = BayesianUpdater({
        "Fraud": 0.2,
        "NotFraud": 0.8
    })

    evidence_stream = [
        {"Fraud": 0.8, "NotFraud": 0.3},
        {"Fraud": 0.8, "NotFraud": 0.3}
    ]

    history = model.sequential_update(evidence_stream)

    assert len(history) == 2
    assert abs(history[0]["Fraud"] - 0.4) < 1e-9
    assert abs(history[1]["Fraud"] - 0.64) < 1e-9

    for step in history:
        assert abs(sum(step.values()) - 1.0) < 1e-9

    print("Test 4: Sequential updating PASSED")
    print("After first evidence:", history[0])
    print("After second evidence:", history[1])

    try:
        BayesianUpdater({"H1": 0.6, "H2": 0.6})
        assert False
    except ValueError:
        print("Test 5: Invalid priors detected")

    print("ALL CURRENT BAYES TESTS PASSED")
