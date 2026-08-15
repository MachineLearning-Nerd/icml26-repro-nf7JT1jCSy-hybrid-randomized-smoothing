# Claim evidence production paths

This ledger explains how each paper claim becomes a repository result. The
official judge record, the clean-room mathematical checks, the actual-model
repair, and the negative controls are kept distinct.

## C1 — model-agnostic joint text–image certificates

### Producer and inputs

- Producer: `repro/src/run_claim1_exactly10.py`.
- Certificate implementation: `repro/src/actual_multimodal.py`.
- Actual model: pinned `openai/clip-vit-base-patch32`, revision
  `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`, 151,277,313 parameters.
- Primary data: 3,800-row Flickr30k shard with the recorded repository and
  SHA-256 pins.
- Cross-dataset control: 10,000-row CIFAR-10 test parquet with its recorded
  SHA-256 pin.
- Confidence bound: Clopper–Pearson lower confidence bound with `alpha=0.01`.
- Certificate threshold: `τ=0.01`; route-specific `β`, `σ`, and discrete
  budget values are recorded in the route artifacts.

The runner checks data hashes before loading them, exposes only black-box CLIP
class counts to the certificate, checkpoints the route list, and requires
exactly routes `1..10`. It explicitly tries route 11 and requires that the
validator reject it.

### Ten-route ledger

| Route | Code path | Evidence and status |
| ---: | --- | --- |
| 1 | `execute_flickr_baseline` | Full 3,800-pair classifier audit; held-out AUROC `0.997462`, balanced accuracy `0.9725`; verified. |
| 2 | `run_mc_examples` with the primary examples | 100 balanced Flickr pairs, 2,048 trials each, 97 positive certificates; all three adverse cases retained; verified. |
| 3 | `execute_cifar_route` | Full 10,000-image baseline; held-out AUROC `0.9676991`, 74/100 positive certificates; verified. |
| 4 | `summarize_mc_route` over `β={0.1,0.25,0.5}` | 60 actual-model runs, 58 certificates; verified. |
| 5 | `summarize_mc_route` over `σ={0.025,0.05,0.1}` | 60 actual-model runs, 58 certificates; verified. |
| 6 | `summarize_mc_route` over `d=1..8` | 80 runs, 18 positive certificates; the large-budget loss of radius is retained; verified. |
| 7 | `grouped_uniform` and `grouped_absorbing` | 19/20 certificates under each kernel; verified. |
| 8 | `official_parity` | 100 probability inputs; kernel error `0`, maximum radius error `4.249434137904018e-12`; verified. |
| 9 | `empirical_joint_attack` | Five match and five mismatch attacks; 10/10 nonviolations inside accepted certificates; verified. |
| 10 | `composition_control` | Invalid image-only composition overstates all 100 joint radii, maximum `0.14296690380343355`; verified as a negative control. |

### Independent verification

`repro/src/verify_claim1_evidence.py` recomputes the binomial bounds, hybrid
radii, route summaries, attack constraints, official parity, and artifact
hashes from persisted evidence. It does not import the production
`actual_multimodal` module or the route runner. Its durable result is
`outputs/claim1_exactly10/independent_verification.json`:

- routes verified: `10`, route numbers exactly `[1..10]`;
- route 11 rejected: `true`;
- evidence rows checked: `430`;
- maximum recomputed radius error: `0.0`;
- official kernel error: `0.0`;
- official radius error: `4.249434137904018e-12`.

### C1 boundary

The repair closes the original `toy` gap by applying the certificate to a real
multimodal model and real data. It is an independent model/data test of the
model-agnostic claim, not a claim that the paper's LLaVA-Guard/Hateful-Memes
benchmark was rerun. The novelty word “first” is not machine-checkable.

## C2 — closed form generalizes Gaussian and discrete smoothing

- Producer: `repro/src/run_c2.py`.
- Implementation: `repro/src/hybrid_rs_cr.py`, a NumPy/SciPy clean-room mirror
  of the official hybrid certificate routines.
- Gaussian limit: with `γ=1`, the closed form matches the Cohen Gaussian
  formula; recorded maximum function error is `1.4980239271267237e-12` and
  maximum radius error is `2.5632829192545614e-12`.
- Discrete limit: at `σ=1e5`, the value equals the likelihood-ratio staircase
  (`0.65` in the fixed channel).
- Neyman–Pearson check: closed form `0.33971435716812753` versus Monte Carlo
  `0.3396745`, relative error `0.00011732553330920384`.
- Strict intermediate check: hybrid radius `0.7587708814553957` versus pure
  Gaussian radius `0.8416212335729143`.
- Negative control: separable/Gaussian-only value `0.4500598055175086` differs
  from the joint closed form `0.33971435716812753`.
- Durable output: `outputs/c2_summary.json`.
- Promoted status: `VERIFIED_NUMERICAL_CLEAN_ROOM`.

## Official challenge record

`outputs/claim1_exactly10/official_verdict.json` preserves the judge's exact
Space SHA, quality `high`, score `4/4`, claim statements, and accepted evidence
boundary. It is a provenance record, not an author endorsement.

## Reproduction commands

```bash
PYTHONPATH=repro/src python repro/src/run_c1.py
PYTHONPATH=repro/src python repro/src/run_c2.py
python repro/src/verify_claim1_evidence.py
python -m pytest -q
```

The full actual-model command and its data requirements are documented in the
root README. The publication gate intentionally does not launch it.
