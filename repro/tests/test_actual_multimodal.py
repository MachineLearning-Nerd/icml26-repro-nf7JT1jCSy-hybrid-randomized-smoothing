import itertools

import numpy as np
import pytest

from actual_multimodal import (
    certify_radius,
    clopper_pearson_lcb,
    grouped_uniform,
    sample_suffixes,
    validate_exactly_ten_routes,
)


def test_exactly_ten_route_contract_rejects_route_eleven():
    validate_exactly_ten_routes(range(1, 11))
    with pytest.raises(ValueError):
        validate_exactly_ten_routes(range(1, 12))


def test_grouped_uniform_distributions_normalize():
    for d, beta, size in itertools.product((1, 2, 4), (0.1, 0.25, 0.5), (5, 101)):
        clean, adversarial, ratios = grouped_uniform(d, beta, size)
        assert abs(clean.sum() - 1.0) < 1e-12
        assert abs(adversarial.sum() - 1.0) < 1e-12
        assert np.allclose(adversarial, clean * ratios, atol=1e-12)


def test_confidence_bound_and_radius_are_conservative_and_monotone():
    assert 0.8 < clopper_pearson_lcb(950, 1000) < 0.95
    clean, adversarial, ratios = grouped_uniform(1, 0.25, 101)
    # The paper's safety decision is thresholded far below majority vote; use
    # a conservative nonzero threshold here to exercise the hybrid radius.
    low = certify_radius(0.7, 0.01, 0.05, clean, adversarial, ratios)
    high = certify_radius(0.9, 0.01, 0.05, clean, adversarial, ratios)
    assert 0 <= low < high


def test_suffix_sampler_uses_empty_symbol_and_is_deterministic():
    vocabulary = ["", "red", "blue", "green"]
    left = sample_suffixes("caption", [0, 0], vocabulary, 0.5, 20, np.random.default_rng(7))
    right = sample_suffixes("caption", [0, 0], vocabulary, 0.5, 20, np.random.default_rng(7))
    assert left == right
    assert all(text.startswith("caption") for text in left)
    assert any(text != "caption" for text in left)
