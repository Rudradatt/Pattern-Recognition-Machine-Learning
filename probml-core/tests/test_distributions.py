from probml.probability.sigma_algebra import complement, is_sigma_algebra


def test_complement():
    omega = {1, 2, 3, 4}
    assert complement(omega, {1, 2}) == {3, 4}


def test_valid_sigma_algebra():
    omega = {1, 2, 3, 4, 5, 6}
    family = [set(), omega, {1, 2}, {3, 4, 5, 6}]
    valid, message = is_sigma_algebra(omega, family)
    assert valid
    assert message == ""


def test_missing_sample_space():
    omega = {1, 2, 3}
    family = [set(), {1}, {2, 3}]
    valid, message = is_sigma_algebra(omega, family)
    assert not valid
    assert "sample space" in message.lower()


def test_missing_complement():
    omega = {1, 2, 3, 4}
    family = [set(), omega, {1, 2}]
    valid, message = is_sigma_algebra(omega, family)
    assert not valid
    assert "complement" in message.lower()


def test_missing_union():
    omega = {1, 2, 3, 4, 5, 6}
    family = [
        set(), omega, {1, 2}, {3, 4, 5, 6},
        {1, 3}, {2, 4, 5, 6}
    ]
    valid, message = is_sigma_algebra(omega, family)
    assert not valid
    assert "union" in message.lower()
