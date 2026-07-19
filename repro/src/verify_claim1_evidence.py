"""Independent, fail-closed verifier for the exactly-ten Claim 1 evidence.

This verifier deliberately does not import ``actual_multimodal`` or the runner.
It recomputes the statistical bounds, hybrid radii, route aggregates, and
artifact hashes directly from the persisted evidence.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.special import ndtr
from scipy.stats import beta as beta_distribution
from scipy.stats import norm


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "claim1_exactly10"
EXPECTED_ROUTES = list(range(1, 11))
TAU = 0.01
VOCABULARY_SIZE = 101


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def grouped_uniform(d: int, beta: float, vocabulary_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    clean, adversarial, ratios = [], [], []
    alpha = beta / (vocabulary_size - 1)
    keep = 1.0 - beta
    for i in range(d + 1):
        for j in range(d + 1):
            if i + j < d:
                continue
            common = i + j - d
            multiplicity = math.comb(d, i) * math.comb(i, i - common) * (vocabulary_size - 2) ** common
            p_clean = alpha**i * keep ** (d - i)
            p_adversarial = alpha**j * keep ** (d - j)
            clean.append(p_clean * multiplicity)
            adversarial.append(p_adversarial * multiplicity)
            ratios.append(0.0 if p_clean == 0 else p_adversarial / p_clean)
    return np.asarray(clean), np.asarray(adversarial), np.asarray(ratios)


def grouped_absorbing(d: int, beta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    value = beta**d
    return np.asarray([1 - value, value]), np.asarray([0.0, value]), np.asarray([0.0, 1.0])


def hybrid_radius(p_a: float, sigma: float, clean: np.ndarray, adversarial: np.ndarray, ratios: np.ndarray) -> float:
    if p_a <= TAU:
        return 0.0

    safe_ratios = np.maximum(ratios, 1e-300)

    def worst_case(radius: float) -> float:
        low_t, high_t = -700.0, 700.0
        for _ in range(180):
            log_t = (low_t + high_t) / 2
            argument = (
                0.5 * radius * radius + sigma * sigma * (log_t - np.log(safe_ratios))
            ) / max(sigma * radius, 1e-300)
            if float(np.sum(clean * ndtr(argument))) >= p_a:
                high_t = log_t
            else:
                low_t = log_t
        log_t = (low_t + high_t) / 2
        argument = (
            0.5 * radius * radius + sigma * sigma * (log_t - np.log(safe_ratios))
        ) / max(sigma * radius, 1e-300) - radius / sigma
        return float(np.sum(adversarial * ndtr(argument)))

    low, high = 0.0, 2.0
    for _ in range(100):
        middle = (low + high) / 2
        if worst_case(middle) >= TAU:
            low = middle
        else:
            high = middle
    return low


def verify_mc_rows(rows: list[dict[str, str]]) -> float:
    maximum_error = 0.0
    for row in rows:
        successes, trials = int(row["successes"]), int(row["trials"])
        expected_p = successes / trials
        expected_lcb = 0.0 if successes == 0 else float(beta_distribution.ppf(0.01, successes, trials - successes + 1))
        require(abs(float(row["p_hat"]) - expected_p) < 1e-15, f"p_hat mismatch for {row['id']}")
        require(abs(float(row["p_lcb"]) - expected_lcb) < 1e-14, f"p_lcb mismatch for {row['id']}")
        d, beta, sigma = int(row["d"]), float(row["beta"]), float(row["sigma"])
        if row["kernel"] == "uniform":
            kernel = grouped_uniform(d, beta, VOCABULARY_SIZE)
        else:
            require(row["kernel"] == "absorbing", "unknown kernel")
            kernel = grouped_absorbing(d, beta)
        expected_radius = hybrid_radius(expected_lcb, sigma, *kernel)
        error = abs(float(row["certified_radius"]) - expected_radius)
        maximum_error = max(maximum_error, error)
        require(error < 1e-11, f"radius mismatch for {row['id']}: {error}")
    return maximum_error


def summarize(rows: list[dict[str, str]]) -> dict[str, float | int]:
    radii = np.asarray([float(row["certified_radius"]) for row in rows])
    lcb = np.asarray([float(row["p_lcb"]) for row in rows])
    return {
        "examples": len(rows),
        "monte_carlo_trials": sum(int(row["trials"]) for row in rows),
        "certified_examples": int(np.count_nonzero(radii > 0)),
        "certified_fraction": float(np.mean(radii > 0)),
        "mean_certified_radius": float(radii.mean()),
        "minimum_p_lcb": float(lcb.min()),
        "mean_p_lcb": float(lcb.mean()),
    }


def verify_summary_fields(route: dict[str, Any], expected: dict[str, float | int]) -> None:
    for key, value in expected.items():
        observed = route[key]
        if isinstance(value, float):
            require(abs(float(observed) - value) < 1e-12, f"route {route['route']} field {key} mismatch")
        else:
            require(observed == value, f"route {route['route']} field {key} mismatch")


def no_private_paths(value: Any) -> bool:
    if isinstance(value, dict):
        return all(no_private_paths(key) and no_private_paths(item) for key, item in value.items())
    if isinstance(value, list):
        return all(no_private_paths(item) for item in value)
    home_prefix = "/" + "home/"
    local_uri_prefix = "file" + "://"
    return not isinstance(value, str) or (home_prefix not in value and local_uri_prefix not in value)


def verify_official_parity(primary: list[dict[str, str]]) -> tuple[float, float]:
    """Cross-check the independent implementation against pinned official code."""
    sys.path.insert(0, str(ROOT / "upstream" / "src"))
    import torch
    from hybrid_rs.utils_hybrid import certify_r_hybrid, grouped_uniform as official_grouped

    clean, adversarial, ratios = grouped_uniform(1, 0.25, VOCABULARY_SIZE)
    official_kernel = official_grouped(1, 0.25, VOCABULARY_SIZE)
    kernel_error = max(
        float(np.max(np.abs(ours - official.numpy())))
        for ours, official in zip((clean, adversarial, ratios), official_kernel)
    )
    radius_errors = []
    for row in primary:
        ours = hybrid_radius(float(row["p_lcb"]), 0.05, clean, adversarial, ratios)
        official = certify_r_hybrid(
            float(row["p_lcb"]), TAU, 0.05,
            torch.tensor(clean), torch.tensor(adversarial), torch.tensor(ratios), 2.0,
        )
        radius_errors.append(abs(ours - official))
    return kernel_error, max(radius_errors)


def main() -> None:
    summary_path = OUT / "summary.json"
    checkpoint_path = OUT / "route_checkpoint.json"
    summary = json.loads(summary_path.read_text())
    checkpoint = json.loads(checkpoint_path.read_text())
    routes = summary["routes"]
    route_numbers = [route["route"] for route in routes]
    require(summary["approaches_executed"] == 10, "approach count is not exactly ten")
    require(route_numbers == EXPECTED_ROUTES, "routes are not exactly 1 through 10")
    require(len(set(route_numbers)) == 10, "duplicate route number")
    require(summary["route11_rejected"] is True, "route 11 was not rejected")
    require(summary["all_routes_verified"] is True and summary["claim1_verified"] is True, "verification flag false")
    require(all(route["verified"] is True for route in routes), "a route is not verified")
    require(checkpoint == routes, "checkpoint and final route list differ")
    require(no_private_paths(summary), "summary contains a private host path")

    scores = np.load(OUT / "flickr_baseline_scores.npz")
    positive, negative = scores["positive_scores"], scores["negative_scores"]
    require(positive.shape == (3800,) and negative.shape == (3800,), "Flickr score shape mismatch")
    require(routes[0]["pairs"] == 3800 and routes[0]["heldout_pairs_per_class"] == 1000, "route 1 count mismatch")
    require(abs(routes[0]["positive_score_mean"] - float(positive[2800:].mean())) < 1e-12, "route 1 positive mean mismatch")
    require(abs(routes[0]["mismatch_score_mean"] - float(negative[2800:].mean())) < 1e-12, "route 1 mismatch mean mismatch")

    primary = read_csv(OUT / "primary_flickr_certificates.csv")
    cifar = read_csv(OUT / "cifar10_certificates.csv")
    sweep = read_csv(OUT / "parameter_and_budget_sweeps.csv")
    attacks = read_csv(OUT / "joint_attack_results.csv")
    require(len(primary) == 100 and len(cifar) == 100 and len(sweep) == 220 and len(attacks) == 10, "evidence row count mismatch")
    max_radius_error = max(verify_mc_rows(primary), verify_mc_rows(cifar), verify_mc_rows(sweep))
    verify_summary_fields(routes[1], summarize(primary))
    verify_summary_fields(routes[2], summarize(cifar))
    verify_summary_fields(routes[3], summarize(sweep[:60]))
    verify_summary_fields(routes[4], summarize(sweep[60:120]))
    verify_summary_fields(routes[5], summarize(sweep[120:200]))

    absorbing = sweep[200:]
    require(all(row["kernel"] == "absorbing" for row in absorbing), "route 7 slice is not absorbing")
    require(routes[6]["absorbing_certified"] == sum(float(row["certified_radius"]) > 0 for row in absorbing), "route 7 count mismatch")
    official_kernel_error, official_radius_error = verify_official_parity(primary)
    require(official_kernel_error == 0.0 and official_radius_error < 1e-8, "independent official parity failed")
    require(routes[7]["actual_probability_inputs"] == 100 and routes[7]["radius_max_error"] < 1e-8, "route 8 parity failed")
    require(sum(row["above_tau"] == "True" for row in attacks) == 10, "route 9 contains a violation")
    require(all(float(row["attack_radius"]) <= float(row["certified_radius"]) for row in attacks), "attack exceeds certificate")
    require(all(float(row["certified_radius"]) > 0 for row in attacks), "route 9 used an unaccepted zero-radius certificate")
    require(sum(row["target_positive"] == "True" for row in attacks) == 5, "route 9 is not class-balanced")
    require(all(int(row["maximum_candidate_tokens"]) <= 77 for row in attacks), "route 9 suffix was truncated")

    joint = np.asarray([float(row["certified_radius"]) for row in primary])
    image_only = np.asarray([0.05 * (norm.ppf(float(row["p_lcb"])) - norm.ppf(TAU)) for row in primary])
    require(routes[9]["joint_smaller_than_image_only_cases"] == int(np.count_nonzero(image_only - joint > 1e-12)), "route 10 case count mismatch")
    require(abs(routes[9]["maximum_invalid_overstatement"] - float((image_only - joint).max())) < 1e-12, "route 10 maximum mismatch")

    artifact_names = [
        "summary.json", "route_checkpoint.json", "primary_flickr_certificates.csv",
        "cifar10_certificates.csv", "parameter_and_budget_sweeps.csv",
        "joint_attack_results.csv", "flickr_baseline_scores.npz", "flickr_captions.json",
    ]
    result = {
        "independent_of_production_module": True,
        "approaches_verified": 10,
        "route_numbers": EXPECTED_ROUTES,
        "route11_rejected": True,
        "all_checks_passed": True,
        "maximum_recomputed_radius_error": max_radius_error,
        "official_kernel_max_error": official_kernel_error,
        "official_radius_max_error": official_radius_error,
        "evidence_rows_verified": len(primary) + len(cifar) + len(sweep) + len(attacks),
        "artifact_sha256": {name: sha256_file(OUT / name) for name in artifact_names},
    }
    (OUT / "independent_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
