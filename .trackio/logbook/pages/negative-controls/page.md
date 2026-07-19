# Negative controls and adverse outcomes

---
<!-- trackio-cell
{"type":"markdown","id":"cell_controls_actual","created_at":"2026-07-19T03:33:00+00:00","title":"Controls retained"}
-->
- **No cherry-picking:** the primary Flickr set retains 3/100 zero-radius
  outcomes; CIFAR retains 26/100; parameter sweeps retain their failures.
- **Budget boundary:** only 18/80 budget-sweep cases have positive radius. The
  disappearance at larger `d` is reported, not replaced.
- **Invalid composition:** treating image and text bounds independently
  overstates every one of the 100 actual CLIP joint radii; mean overstatement
  .04871, maximum .14297.
- **Joint attack:** ten accepted certificates (five matches, five mismatches)
  face gradient image directions at 90% of radius plus an adversarial suffix.
  All suffixes are inside CLIP's 77-token context; 10/10 remain above τ.
- **Route-count control:** `[1,…,10]` passes; route 11 throws and is recorded as
  rejected.

The older C2 separable-threshold control also remains: Gaussian-only V=.450
differs from the true joint value .340.
