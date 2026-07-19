# Conclusion

---
<!-- trackio-cell
{"type":"markdown","id":"cell_conclusion_actual","created_at":"2026-07-19T03:34:00+00:00","title":"Executive result","pinned":true,"pinned_at":"2026-07-19T03:34:05+00:00"}
-->
**Both claims are reproduced; the C1 `toy` gap is directly closed.**

C1 now runs exactly ten frozen approaches on a pinned 151.3M-parameter
multimodal model and real data. The decisive primary experiment performs
204,800 black-box CLIP predictions on 100 balanced held-out Flickr30k pairs and
produces 97 positive joint certificates. A full 10,000-image CIFAR control and
100 additional certificates generalize the result. Official and clean-room
radii agree within 4.25e-12; balanced joint attacks are nonviolating 10/10;
invalid unimodal composition is rejected 100/100.

C2 remains verified through exact Gaussian/discrete limits and an independent
Neyman–Pearson computation.

The independent verifier passes 430 raw evidence rows with zero recomputed
radius error, ten tests pass, route numbers are exactly 1–10, and route 11 is
rejected. Adverse and zero-radius outcomes are disclosed rather than filtered.
