from itertools import combinations


def complement(omega: set, A: set) -> set:
    return omega - A


def is_sigma_algebra(
    omega: set,
    F: list[set]
) -> tuple[bool, str]:

    omega = set(omega)
    F_set = {frozenset(A) for A in F}

    if frozenset(omega) not in F_set:
        return False, "The sample space omega is missing from F."

    for A in F:
        A_complement = complement(omega, A)

        if frozenset(A_complement) not in F_set:
            return False, (
                f"The complement of {A} is missing from F."
            )

    for A, B in combinations(F, 2):
        union = A | B

        if frozenset(union) not in F_set:
            return False, (
                f"The union of {A} and {B} is missing from F."
            )

    return True, ""


if __name__ == "__main__":

    print("Running sigma_algebra.py tests\n")

    omega = {1, 2, 3, 4, 5, 6}

    F_valid = [
        set(),
        omega,
        {1, 2},
        {3, 4, 5, 6}
    ]

    result, reason = is_sigma_algebra(
        omega,
        F_valid
    )

    assert result is True
    assert reason == ""

    print("Test 1: Valid sigma-algebra PASSED")


    F_missing_complement = [
        set(),
        omega,
        {1, 2}
    ]

    result, reason = is_sigma_algebra(
        omega,
        F_missing_complement
    )

    assert result is False
    assert "complement" in reason.lower()

    print("Test 2: Missing complement detected")


    F_missing_union = [
        set(),
        omega,
        {1, 2},
        {3, 4, 5, 6},
        {1, 3},
        {2, 4, 5, 6}
    ]


    result, reason = is_sigma_algebra(
        omega,
        F_missing_union
    )

    assert result is False
    assert "union" in reason.lower()

    print("Test 3: Missing union closure detected")


    A = {1, 2}

    expected_complement = {3, 4, 5, 6}

    result = complement(omega, A)

    assert result == expected_complement

    print("Test 4: complement() PASSED")

    print("ALL SIGMA-ALGEBRA TESTS PASSED")