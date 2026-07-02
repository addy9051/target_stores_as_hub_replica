# P3: The Walk-In Protection Penalty π

> **You must own this math.** Re-derive the identity below on paper and verify
> the implementation in `src/omnifulfill/policies/p3_inventory_aware.py` and
> `src/omnifulfill/stats.py`. This is the intellectual core of the thesis —
> expect viva questions here. Belongs in the thesis appendix next to the P2
> formulation.

## The decision problem P2 gets wrong

P2 minimizes the cost of the current batch. But picking a unit from a store
displaces a possible future *walk-in* sale at that store, which the simulator
will charge later as a walk-in lost sale. P3 prices that externality into the
assignment objective. Nothing else about the P2 model changes — π is added to
the per-line coefficient `c^line_{i,n}` for store nodes only (DCs face no
walk-in demand).

## Derivation

Fix a store n and SKU k at decision time t. Let:

- `s` = current record stock (what the policy can see),
- `D` = remaining walk-in demand for (n,k) over `(t, T]`, modeled as
  Poisson with mean `μ = rate_hat[n,k] · (T − t)`, where `rate_hat` is the
  **noisy forecast** — the policy never sees realized demand.

With stock `s`, expected walk-in units eventually sold is `E[min(D, s)]`.
Removing one unit changes it by:

```
E[min(D, s)] − E[min(D, s−1)] = E[min(D,s) − min(D,s−1)] = E[1{D ≥ s}] = P(D ≥ s)
```

(the bracketed difference is 1 exactly when demand reaches the current stock
level, else 0 — check this case by case: D < s−1, D = s−1, D ≥ s).

So the expected walk-in margin displaced by picking `q` units telescopes:

```
π[n,k,q] = walkin_lost_factor · margin_k · Σ_{j=0}^{q−1} P(D ≥ s − j)
```

This is exactly the value the simulator would, in expectation, charge later as
walk-in lost sales — the term that makes the myopically-cheap store pick
correctly expensive when stock is scarce relative to forecast demand.

Intuition checks:
- Abundant stock (`s ≫ μ`): `P(D ≥ s) ≈ 0`, π ≈ 0, P3 ≡ P2. (H2 predicts
  policy convergence under ample inventory — this is the mechanism.)
- Scarce stock (`s ≤ μ`): `P(D ≥ s) ≈ 1`, π ≈ full walk-in margin per unit —
  the store is effectively "reserved" for walk-ins unless shipping economics
  overwhelm the margin.

## Computation (`stats.poisson_sf`)

`P(D ≥ s)` = 1 − CDF(s−1), computed by iterative pmf summation for μ ≤ 50 and
by a normal approximation with continuity correction,
`Φ((μ − s + 0.5)/√μ)`, for μ > 50. The approximation error there (< ~1e−2) is
negligible against the forecast noise feeding μ.

## Approximations to state in the thesis (and defend)

1. **Constant coefficient within a batch.** π is evaluated against stock at
   batch start; if the same batch assigns several lines to the same (n,k),
   later units should carry a higher π than charged. The within-line part is
   exact (the telescoped sum over q), the across-line part is underestimated.
   Batches are 30 minutes, so the bias is small; quantify it in the results
   chapter if store picks cluster.
2. **Finite-horizon end effect.** μ → 0 as t → T, so π → 0 and P3 degenerates
   to P2 near the horizon. This is an artifact of the 28-day episode, not of
   the policy; a rolling forecast horizon would remove it. Exclude the final
   days from headline metrics or note the effect.
3. **Record stock, not true stock.** π uses the record (as any real OMS must);
   phantom-inventory scenarios (RQ4) therefore distort π slightly.
4. **Poisson demand.** Consistent with the generator by construction — but say
   so, because with real data this becomes a modeling assumption to validate.

## Positioning

This is the simplest instance of the opportunity-cost/protection-level idea in
Acimovic & Graves (2015); their version values inventory via an LP dual.
Cite them, state the simplification honestly, and position P3 as "the
practical middle ground between myopic routing and full dynamic programming."
