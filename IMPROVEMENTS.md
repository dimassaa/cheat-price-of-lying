# Improvements and deferred minors

Tracked, never gitignored. Each item is a real deferral, not a silent drop.

1. **Challenge belief (resolved formula, open gate).** Revision 5 replaces
   the combinatorial prior with the belief posterior and fixes the responder /
   `u` accounting defects. The smoke gate still fails G1, G2 and G4: with
   `N = u` at the opening, `P(false) = lambda_hat`, so every `tau >= 0.50`
   calls every possible claim; always-call O2 then stalls at the cap. This is
   a design-level result for the controller (the allowed knobs are `tau_0`,
   the `m_r`/`N` accounting and the suspicion grid), not a code tweak. The
   campaign is blocked until a gate cycle passes.
2. **tau_abs bisection.** The spec asks for an 8-step 2,000-game bisection to
   turn the projected challenge frequency into a threshold. Phase A uses the
   frequency directly and `tau_g` as the nearest grid tau. Implement before the
   full campaign if the controller wants the exact H4 marker.
3. **O7 O6 candidate.** The 69-policy class includes O6 (adaptive). The
   simulator supports O6 only as an opponent, so the O7 candidate labelled
   `O6-approx` is a threshold policy at 0.5. A focal adaptive policy would
   remove the approximation.
4. **Smoke sample size.** The spec's 300-game smoke does not fit three minutes
   on one core because stalled full-game cells run to the 200-play cap. Phase A
   uses 100 games per cell; the full campaign uses 20,000.
5. **RB1 scope.** RB1 reruns one headline cell, not the whole pooled D. A full
   rerun of the six-tau field would cost 2.16M games; the directional check is
   reported with that scope stated.
6. **RB4 sample.** The 2,000-game subsample is split over five blocks; the
   smoke uses 300. The challenge-rate comparison is a coarse 3 pp check.
7. **Play-length histogram schema.** `reduced_profile.json` stores a histogram
   array without a separate `n_games` key; the test checks its sum and the
   sample count is in `n_games` at the top level of the profile run.
8. **Figure f5 label.** The bar is the best in-class payoff; the exact
   lower-bound gain against a named target needs the target's profile value and
   is reported descriptively, not as a full exploitability number.
9. **Median-of-blocks RB3.** The alternative metric is computed on evaluation
   blocks only; a full-sample version would be a stronger robustness check.
10. **Deal split.** The spec mentions a seed-derived permutation for the
    train/evaluation split while also naming block ids 0-49 and 50-99. The
    implementation uses the ids directly; the permutation wording is
    ambiguous and should be reconciled in a spec revision.
