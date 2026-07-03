# Empirical Results Summary

Source of truth for the thesis results chapter. Every number below comes from
the Parquet files in `results/` (back them up — they are gitignored) and can
be regenerated with the commands given. All comparisons are paired via common
random numbers (per-component RNG streams; PROJECT_PLAN.md §3.6) with
t-based 95% CIs over 10 seeds. Figures: `python -m omnifulfill.figures`.

Experiments were executed on Modal (Linux containers); cross-platform
bit-identity with local Windows runs was verified on the smoke experiment
(16/16 rows identical to the last digit).

## Data inventory

| File | Design | Rows |
|---|---|---|
| `headline.parquet` | stores {20,50,100} × store-share {0.5,0.8} × cover {7,21} × sortation {off,on} × P0–P3 × 10 seeds | 960 |
| `sensitivity_shipping.parquet` | ship_per_km {0.015,0.03,0.06,0.12} (sortation rate linked) × sortation {off,on} | 320 |
| `sensitivity_cover.parquet` | cover {7,14,21,35,56} | 200 |
| `sensitivity_rq4.parquet` | forecast error {0,25,50%} × record inaccuracy {0,5%} | 240 |

Integrity on all 1,720 rows: inventory conservation holds, cost ≥ P4a lower
bound, zero MILP fallbacks/patches, max CBC solve 2.9 s.

## Headline (RQ1/RQ2) — figure `headline_forest`

- **P0, P2, P3 each beat P1 significantly in all 24 cells**; P3 posts the
  largest saving in every cell (mean −9.1% vs P1). Ordering P3 < P2 < P0 < P1
  throughout.
- **H1 verdict: stores-as-hubs pays only with inventory-aware sourcing.**
  P3 vs P0: −0.5% to −0.7%, significant in 24/24 cells. P1 (the naive
  ship-from-nearest-store rule) is *worse than doing no store fulfillment*
  everywhere — at 21-day cover it costs up to $750k more than P0 per run.
- Mechanism: P1 cannibalizes walk-in sales; its damage grows with everything
  that gives it more store stock to misuse (cover, store share, store count).
- Gaps to the provable P4a floor (figure `gap_to_lb`): P3 ≈ 13%, P1 up to 36%
  at ample cover. The day-clairvoyant benchmark P4b lands *above* P3 —
  multi-day forecast protection beats within-day clairvoyance (value of
  look-ahead).

Command: `python -m omnifulfill.analysis results/headline.parquet --metric cost_total --baseline p1`

## Last-mile rate sweep (H1 dose-response, H3 magnitude) — figures `h1_dose_response`, `h3_sortation_trap`

- Raising ship_per_km 8× (0.015 → 0.12 $/km): P2's store share rises 5% → 51%,
  P3's 2% → 12%, and P3-vs-P0 advantage grows −1.0% → −4.4% (all significant).
  The muted store usage at default calibration is a property of cheap
  shipping, not of the model.
- **The sortation trap (headline finding).** Paired effect of enabling
  sortation, by last-mile rate:

  | rate $/km | P1 | P2 | P3 |
  |---|---|---|---|
  | 0.015 | −$2.9k | **+$2.9k** | −$0.1k |
  | 0.03 | −$9.7k | **+$15.6k** | −$0.3k |
  | 0.06 | −$25.5k | **+$30.9k** | −$2.0k |
  | 0.12 | −$59.1k | **+$32.0k** | −$4.6k |

  Sortation makes store fulfillment cheaper, which pulls the inventory-blind
  P2 deeper into stores; the extra walk-in cannibalization (+$2.4k per $0.5k
  of shipping saved at default rate) swamps the savings. P0's effect is
  exactly $0 at every level (built-in pairing validation). **The value of
  last-mile aggregation infrastructure depends on inventory awareness in the
  sourcing policy** — H3's original phrasing is refuted in this direction.

## Cover sweep (H2, refined) — figure `h2_inverted_u`

Paired P3−P1 cost difference by cover: −$93k (7 d) → −$452k (14) →
**peak −$778k (21)** → −$516k (35) → −$206k (56); same inverted-U for P3−P2
(peak −$35k at 21 d, −$5k at 56 d). All marked points significant except
P3−P2 at 14 d.

**H2 refined: inventory awareness matters most at *intermediate* scarcity** —
under extreme scarcity the walk-in sales are lost regardless of policy; under
abundance nothing needs protecting. The original "tighter = bigger gap"
phrasing is superseded.

## Robustness (RQ4) — figure `rq4_robustness`

- **Forecast error:** P3's paired edge over P2 is −$34.6k with a perfect
  forecast, −$32.3k at 25% CV error, −$28.0k at 50% — **81% of the value
  retained under heavy error**, significant in all cells. π = f(P(D ≥ s)) is
  insensitive to μ errors except where stock ≈ expected demand.
- **Record inaccuracy (5% phantom rate)** costs $13.3–14.6k per run
  (~0.3% of cost), nearly uniform across policies **including P0, which never
  touches stores** — the cost is inventory shrinkage (walk-in sales lost to
  nonexistent stock), not fulfillment disruption. P1's 1,064 phantom reroutes
  per run add only ~$1.3k over P0's zero.
- Validation: P0/P1/P2 ignore the forecast; their rows are bit-identical
  across forecast-error levels (60/60).

## Limitations to state

1. Synthetic instances; cost parameters calibrated to public figures with
   sensitivity sweeps on the dominant rates (that is what the shipping sweep
   is). No claim of replicating any retailer's actuals.
2. No replenishment: scarcity effects are episode-scoped; the cover sweep
   shows results are not an artifact of one scarcity level.
3. P4a ignores inventory/capacity coupling (gap numbers are conservative);
   P4b is a benchmark, not a bound.
4. One-package-per-order-node simplification; forecast provided, not fitted.
