# Source manifest

## Paper and venue

| Purpose | Source | Audit note |
| --- | --- | --- |
| Paper record | [arXiv:2605.12876](https://arxiv.org/abs/2605.12876) | Primary bibliographic source; lists the exact title, five authors, and ICML 2026 venue. |
| Review record | [OpenReview: nf7JT1jCSy](https://openreview.net/forum?id=nf7JT1jCSy) | Canonical paper link retained; the page required browser verification during this audit. |
| Official venue listing | [ICML 2026 downloads](https://icml.cc/Downloads/2026) | Official ICML listing contains the exact paper title. |
| Author-linked implementation | [`tdsai-lab/hybrid-randomized-smoothing`](https://github.com/tdsai-lab/hybrid-randomized-smoothing) | Campaign pin: commit `3707eec87a65501692f57682e4853583685669f9`; copied under `upstream/`. |

Authors, in the arXiv order, are Blaise Delattre, Hengyu Wu, Paul Caillon,
Wei Yang Bryan Lim, and Yang Cao.

## Pinned model and data

| Artifact | Pin or digest |
| --- | --- |
| Paper PDF | SHA-256 `a44a1d0dfa3b8684b3b004854933c94c37b0bb7dcdef8747156979e545d9138e` |
| Model | `openai/clip-vit-base-patch32@3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`; 151,277,313 parameters |
| Flickr30k | `nlphuji/flickr30k@2b239befc81b6e3f035ce6bd52f5f4d60f5625f7`; 3,800-row shard SHA-256 `d3739eb8f763b43ea4150161b7282580fb5b2c4bcd08b7331a5f63111cc51879` |
| CIFAR-10 | `uoft-cs/cifar10`, 10,000-row test parquet SHA-256 `841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de` |

## Official reproduction result

- Space: [DineshAI/nf7JT1jCSy](https://huggingface.co/spaces/DineshAI/nf7JT1jCSy).
- Exact judged Space SHA: `8a9b8651925507234e25f310cd5f35cab4e81b60`.
- Judged at: `2026-07-19T03:50:03+00:00`.
- Result: quality `high`, score `4/4`, both claims `verified`.
- Durable record: `outputs/claim1_exactly10/official_verdict.json`.

This challenge result is historical provenance. It is not an author
endorsement, and this cleanup does not claim a new judge score.

## Access and scope limitations

The final OpenReview page was browser-challenge protected at audit time; arXiv,
the official ICML listing, and the author-linked code repository provide the
accessible primary metadata. The C1 repair uses CLIP/Flickr30k/CIFAR-10 to
close the original actual-model gap. It does not claim a rerun of the paper's
LLaVA-Guard/Hateful-Memes benchmark. The novelty word “first” is not
machine-checkable.

The tracked `.trackio/` export is removed from the repository surface. The
public Space URL above is retained as historical provenance, not as the source
of truth for the paper citation.

## Citation

```bibtex
@inproceedings{delattre2026hybrid,
  title={Certified Robustness under Heterogeneous Perturbations via Hybrid Randomized Smoothing},
  author={Delattre, Blaise and Wu, Hengyu and Caillon, Paul and Lim, Wei Yang Bryan and Cao, Yang},
  booktitle={Proceedings of the International Conference on Machine Learning},
  year={2026},
  url={https://arxiv.org/abs/2605.12876}
}
```

## Thank-you note

Thank you to Blaise Delattre, Hengyu Wu, Paul Caillon, Wei Yang Bryan Lim, and
Yang Cao for the research and for making the paper and official implementation
available for independent study. This repository is a respectful, independent
reproduction audit and does not imply review, approval, or endorsement by the
authors.
