
class BayesianUpdater:

    def __init__(self, priors: dict[str, float]):
        if not priors:
            raise ValueError("Priors cannot be empty.")

        if any(p < 0 or p > 1 for p in priors.values()):
            raise ValueError("Each prior must be between 0 and 1.")

        if abs(sum(priors.values()) - 1.0) > 1e-9:
            raise ValueError("Priors must sum to 1.")

        self.beliefs = priors.copy()

    def total_probability(
        self,
        likelihoods: dict[str, float]
    ) -> float:

        if set(likelihoods) != set(self.beliefs):
            raise ValueError(
                "Likelihoods must contain exactly the same hypotheses as priors."
            )

        if any(p < 0 or p > 1 for p in likelihoods.values()):
            raise ValueError("Each likelihood must be between 0 and 1.")

        probability = sum(
            likelihoods[h] * self.beliefs[h]
            for h in self.beliefs
        )

        return probability

    def update(
        self,
        likelihoods: dict[str, float]
    ) -> dict[str, float]:

        evidence_probability = self.total_probability(likelihoods)

        if evidence_probability == 0:
            raise ValueError(
                "Evidence has zero probability; Bayesian update is undefined."
            )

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

    # Test 1: Box and ball problem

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

    assert abs(posterior["B1"] - 0.7272727) < 1e-6
    assert abs(posterior["B2"] - 0.2727273) < 1e-6

    print(" Test 1: Box and ball problem PASSED")
    print("  Posterior:", posterior)

    # Test 2: Samar's job-selection problem
    # Example probabilities: replace with the exact values
    # from your worked problem when available.

    priors = {
        "Job1": 0.6,
        "Job2": 0.4
    }

    likelihoods = {
        "Job1": 0.7,
        "Job2": 0.3
    }

    model = BayesianUpdater(priors)

    posterior = model.update(likelihoods)

    expected_job1 = (0.7 * 0.6) / ((0.7 * 0.6) + (0.3 * 0.4))

    assert abs(posterior["Job1"] - expected_job1) < 1e-9

    print(" Test 2: Job-selection Bayes calculation PASSED")
    print("  Posterior:", posterior)

    # Test 3: Sequential fraud detection

    priors = {
        "Fraud": 0.2,
        "NotFraud": 0.8
    }

    evidence_stream = [
        {
            "Fraud": 0.8,
            "NotFraud": 0.3
        },
        {
            "Fraud": 0.8,
            "NotFraud": 0.3
        }
    ]

    model = BayesianUpdater(priors)

    history = model.sequential_update(evidence_stream)

    first_posterior = history[0]
    second_posterior = history[1]

    print("  After first flag:", first_posterior)
    print("  After second flag:", second_posterior)

    assert abs(first_posterior["Fraud"] - 0.4) < 1e-9

    assert abs(second_posterior["Fraud"] - 0.64) < 1e-9

    print(" Test 3: Sequential fraud detection PASSED")

    # Test 4: Probability normalization

    assert abs(sum(priors.values()) - 1.0) < 1e-9

    for posterior in history:
        assert abs(sum(posterior.values()) - 1.0) < 1e-9

    print(" Test 4: Probability normalization PASSED")

    # Test 5: Total probability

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

    expected_probability = (
        0.5 * 0.8 +
        0.3 * 0.3 +
        0.2 * 0.1
    )

    assert abs(probability - expected_probability) < 1e-9

    print("Test 5: Total probability PASSED")

    # Test 6: Invalid prior probabilities

    try:
        BayesianUpdater({
            "H1": 0.6,
            "H2": 0.6
        })
        assert False
    except ValueError:
        print(" Test 6: Invalid priors detected")

    
    print("ALL BAYES TESTS PASSED")
    
