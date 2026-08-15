"""Verify the reader-facing publication surface without launching inference."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
FINAL_NAME = "icml26-hybrid-randomized-smoothing"
PAPER_ID = "nf7JT1jCSy"
CANONICAL_AUTHOR = "MachineLearning-Nerd"
CANONICAL_EMAIL = "MachineLearning-Nerd@users.noreply.github.com"
EXPECTED_BRANCHES = {"main"}
OFFICIAL_COMMIT = "3707eec87a65501692f57682e4853583685669f9"
SPACE_SHA = "8a9b8651925507234e25f310cd5f35cab4e81b60"


def run_git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def load_json(relative_path: str) -> object:
    return json.loads((ROOT / relative_path).read_text(encoding="utf-8"))


def check(condition: bool, message: str, errors: list[str]) -> None:
    if not condition:
        errors.append(message)


def tracked_text_errors(errors: list[str]) -> None:
    stale_name = "icml26-repro-nf7JT1jCSy-hybrid-randomized-smoothing"
    private_path = re.compile(r"(?:/Users/|/home/|[A-Za-z]:\\Users\\)")
    for relative in run_git("ls-files", "-z").split("\0"):
        if not relative or relative == "repro/src/verify_publication.py":
            continue
        file_path = ROOT / relative
        if not file_path.is_file():
            continue
        try:
            content = file_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        check(not private_path.search(content), f"private absolute path in {relative}", errors)
        check(stale_name not in content, f"stale repository name in {relative}", errors)


def verify() -> dict[str, object]:
    errors: list[str] = []
    required = [
        "README.md",
        "STATUS.md",
        "CLAIM1_APPROACH_LEDGER.md",
        "CLAIM_EVIDENCE.md",
        "BRANCH_AUDIT.md",
        "SOURCE_MANIFEST.md",
        "sources.json",
        "evidence/claim_summary.json",
        "outputs/c1_summary.json",
        "outputs/c2_summary.json",
        "outputs/claim1_exactly10/official_verdict.json",
        "outputs/claim1_exactly10/summary.json",
        "outputs/claim1_exactly10/route_checkpoint.json",
        "outputs/claim1_exactly10/independent_verification.json",
        "upstream/src/hybrid_rs/utils_hybrid.py",
        "repro/src/verify_claim1_evidence.py",
    ]
    for relative in required:
        check((ROOT / relative).is_file(), f"missing required file: {relative}", errors)

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for phrase in (
        "Certified Robustness under Heterogeneous Perturbations via Hybrid Randomized Smoothing",
        "Blaise Delattre",
        "Hengyu Wu",
        "Paul Caillon",
        "Wei Yang Bryan Lim",
        "Yang Cao",
        "C1",
        "C2",
        "4/4",
        "Thank you",
        FINAL_NAME,
        "arxiv.org/abs/2605.12876",
    ):
        check(phrase in readme, f"README missing required content: {phrase}", errors)

    sources = load_json("sources.json")
    check(isinstance(sources, dict), "sources.json is not an object", errors)
    if isinstance(sources, dict):
        paper = sources.get("paper", {})
        check(isinstance(paper, dict), "paper source record is missing", errors)
        if isinstance(paper, dict):
            check(paper.get("identifier") == f"OpenReview:{PAPER_ID}", "paper identifier changed", errors)
            check(paper.get("arxiv") == "https://arxiv.org/abs/2605.12876", "arXiv URL changed", errors)
            check(len(paper.get("authors", [])) == 5, "paper author record is incomplete", errors)
        official = sources.get("official_source", {})
        check(isinstance(official, dict), "official source record is missing", errors)
        if isinstance(official, dict):
            check(official.get("commit") == OFFICIAL_COMMIT, "official source pin changed", errors)
            check(official.get("local_path") == "upstream/", "official source snapshot path changed", errors)

    summary = load_json("evidence/claim_summary.json")
    check(isinstance(summary, dict), "claim summary is not an object", errors)
    if isinstance(summary, dict):
        check(summary.get("repository") == FINAL_NAME, "claim summary has wrong repository name", errors)
        check(summary.get("official_author_endorsement") is False, "author endorsement must remain false", errors)
        claims = summary.get("claims", {})
        check(isinstance(claims, dict), "claim records are missing", errors)
        if isinstance(claims, dict):
            check(claims.get("C1", {}).get("status") == "VERIFIED_ACTUAL_MODEL_DATA_SCOPED", "C1 boundary changed", errors)
            check(claims.get("C2", {}).get("status") == "VERIFIED_NUMERICAL_CLEAN_ROOM", "C2 boundary changed", errors)
        challenge = summary.get("official_challenge_result", {})
        check(
            isinstance(challenge, dict)
            and challenge.get("score") == 4
            and challenge.get("maximum_score") == 4
            and challenge.get("quality") == "high"
            and challenge.get("space_sha") == SPACE_SHA
            and challenge.get("promoted_as_new_score") is False,
            "official challenge boundary changed",
            errors,
        )

    official_verdict = load_json("outputs/claim1_exactly10/official_verdict.json")
    check(isinstance(official_verdict, dict), "official verdict is not an object", errors)
    if isinstance(official_verdict, dict):
        check(official_verdict.get("sha") == SPACE_SHA, "official verdict SHA changed", errors)
        check(official_verdict.get("score") == 4 and official_verdict.get("maximum_score") == 4, "official score changed", errors)
        check(official_verdict.get("quality") == "high", "official quality changed", errors)
        claims = official_verdict.get("claims", [])
        check(isinstance(claims, list) and len(claims) == 2, "official claim record count changed", errors)
        if isinstance(claims, list):
            check(all(claim.get("verdict") == "verified" for claim in claims), "official claim verdict changed", errors)

    route_summary = load_json("outputs/claim1_exactly10/summary.json")
    check(isinstance(route_summary, dict), "C1 route summary is not an object", errors)
    if isinstance(route_summary, dict):
        check(route_summary.get("approaches_executed") == 10, "C1 approach count changed", errors)
        check(route_summary.get("route_numbers") == list(range(1, 11)), "C1 route numbers changed", errors)
        check(route_summary.get("route11_rejected") is True, "C1 route 11 boundary changed", errors)
        check(route_summary.get("all_routes_verified") is True and route_summary.get("claim1_verified") is True, "C1 verification flag changed", errors)
        routes = route_summary.get("routes", [])
        check(isinstance(routes, list) and len(routes) == 10, "C1 route records are incomplete", errors)
        if isinstance(routes, list):
            check([route.get("route") for route in routes] == list(range(1, 11)), "C1 route ordering changed", errors)
            check(all(route.get("verified") is True for route in routes), "a C1 route is not verified", errors)

    checkpoint = load_json("outputs/claim1_exactly10/route_checkpoint.json")
    if isinstance(route_summary, dict):
        check(checkpoint == route_summary.get("routes"), "C1 checkpoint differs from final routes", errors)

    independent = load_json("outputs/claim1_exactly10/independent_verification.json")
    check(isinstance(independent, dict), "independent C1 verification is not an object", errors)
    if isinstance(independent, dict):
        check(independent.get("independent_of_production_module") is True, "C1 independence flag changed", errors)
        check(independent.get("approaches_verified") == 10, "independently verified route count changed", errors)
        check(independent.get("route_numbers") == list(range(1, 11)), "independent route numbers changed", errors)
        check(independent.get("route11_rejected") is True and independent.get("all_checks_passed") is True, "independent C1 result changed", errors)
        check(independent.get("evidence_rows_verified") == 430, "C1 evidence row count changed", errors)
        check(float(independent.get("maximum_recomputed_radius_error", 1.0)) == 0.0, "C1 recomputed radius error changed", errors)
        check(float(independent.get("official_kernel_max_error", 1.0)) == 0.0, "official kernel error changed", errors)
        check(float(independent.get("official_radius_max_error", 1.0)) < 1e-8, "official radius parity failed", errors)

    c1 = load_json("outputs/c1_summary.json")
    check(isinstance(c1, dict), "C1 mathematical summary is not an object", errors)
    if isinstance(c1, dict):
        check(c1.get("model_agnostic", {}).get("ok") is True, "C1 model-agnostic check failed", errors)
        check(c1.get("nontrivial", {}).get("ok") is True and c1.get("nontrivial", {}).get("n_pos") == c1.get("nontrivial", {}).get("n_tot"), "C1 nontrivial check failed", errors)
        check(c1.get("valid_tight", {}).get("ok") is True and float(c1.get("valid_tight", {}).get("max_err", 1.0)) < 1e-3, "C1 tightness check failed", errors)

    c2 = load_json("outputs/c2_summary.json")
    check(isinstance(c2, dict), "C2 summary is not an object", errors)
    if isinstance(c2, dict):
        check(c2.get("gaussian_limit", {}).get("ok") is True and float(c2.get("gaussian_limit", {}).get("max_diff_V", 1.0)) < 1e-8, "C2 Gaussian limit failed", errors)
        check(c2.get("discrete_limit", {}).get("ok") is True, "C2 discrete limit failed", errors)
        check(c2.get("np_optimality", {}).get("ok") is True and float(c2.get("np_optimality", {}).get("rel_err", 1.0)) < 0.05, "C2 NP check failed", errors)
        check(c2.get("strict_generalization", {}).get("ok") is True, "C2 strict-generalization check failed", errors)
        check(c2.get("neg_control", {}).get("ok") is True, "C2 negative control failed", errors)

    tracked = run_git("ls-files")
    check(not any(line == ".trackio" or line.startswith(".trackio/") for line in tracked.splitlines()), "tracked .trackio export remains", errors)
    tracked_text_errors(errors)

    local_branches = set(run_git("for-each-ref", "--format=%(refname:short)", "refs/heads").splitlines())
    remote_branches = {
        ref.removeprefix("origin/")
        for ref in run_git("for-each-ref", "--format=%(refname:short)", "refs/remotes/origin").splitlines()
        if ref not in {"origin/HEAD", "origin"} and not ref.endswith("/HEAD")
    }
    check(local_branches == EXPECTED_BRANCHES, f"local branch surface mismatch: {local_branches}", errors)
    check(remote_branches == EXPECTED_BRANCHES, f"remote branch surface mismatch: {remote_branches}", errors)
    check(run_git("branch", "--show-current") == "main", "current branch is not main", errors)
    check(FINAL_NAME in run_git("remote", "get-url", "origin"), "origin remote still uses the old repository name", errors)

    branch_audit = (ROOT / "BRANCH_AUDIT.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| `[^|]+` \| `[^|]+` \|", branch_audit, flags=re.MULTILINE)
    check(len(rows) == 1, f"branch audit has {len(rows)} data rows", errors)
    check("`main`" in branch_audit, "branch audit is missing main", errors)

    identities = run_git("log", "--all", "--format=%an%x09%ae%x09%cn%x09%ce").splitlines()
    for identity in identities:
        fields = identity.split("\t")
        check(
            len(fields) == 4
            and fields[0] == CANONICAL_AUTHOR
            and fields[1] == CANONICAL_EMAIL
            and fields[2] == CANONICAL_AUTHOR
            and fields[3] == CANONICAL_EMAIL,
            f"non-canonical commit identity: {identity}",
            errors,
        )

    return {"status": "PASS" if not errors else "FAIL", "errors": errors}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-write", action="store_true", help="do not write outputs/verification.json")
    args = parser.parse_args()
    result = verify()
    if not args.no_write:
        output = ROOT / "outputs/verification.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
