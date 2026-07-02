# P2: Batch Cost-Minimizing Assignment MILP

> **You must own this math.** Re-derive this on paper before the viva and
> verify each claim below against `src/omnifulfill/policies/p2_milp.py` and the
> cost model in `src/omnifulfill/costs.py`. This file belongs in the thesis
> appendix (translated to LaTeX).

## Setting

Every `batch_minutes` window, the buffered orders are assigned jointly. At
solve time the policy knows: the record inventory `R[n,k]`, remaining daily
pick capacity `Q[n]`, and the cost parameters. It never sees future demand.

## Sets and parameters

| Symbol | Meaning |
|---|---|
| `O` | orders in the batch; order `o` has lines `L_o` |
| `(k_i, q_i)` | SKU and quantity of line `i` (quantities are atomic — a line is never split across nodes) |
| `N_{o,i}` | candidate nodes for line `i` of order `o` (pruning below) |
| `N_o = ∪_i N_{o,i}` | nodes that could ship anything for order `o` |
| `c^{ship}_{o,n}` | fixed + distance part of shipping one package from `n` to customer `o`: `min(direct, via-sortation)` at zero weight, from `best_package_shipping` |
| `c^{pkg}` | per-package fixed cost |
| `c^{line}_{i,n}` | `labor_rate(n)·q_i + ship_per_kg·q_i·w_{k_i}` |
| `c^{rej}_i` | `online_lost_factor · margin_{k_i} · q_i` |
| `R[n,k]`, `Q[n]` | record stock and remaining pick capacity |

## Decision variables

- `x_{o,i,n} ∈ {0,1}` — line `i` of order `o` fulfilled by node `n ∈ N_{o,i}`
- `y_{o,n} ∈ [0,1]` — node `n` ships a package for order `o` (continuous, see Exactness)
- `r_{o,i} ∈ [0,1]` — line rejected (continuous, see Exactness)

## Model

```
min   Σ_{o,n}  (c^{ship}_{o,n} + c^{pkg}) · y_{o,n}
    + Σ_{o,i,n} c^{line}_{i,n} · x_{o,i,n}
    + Σ_{o,i}   c^{rej}_i · r_{o,i}

s.t.  Σ_{n ∈ N_{o,i}} x_{o,i,n} + r_{o,i} = 1          ∀ o, i     (assign or reject)
      x_{o,i,n} ≤ y_{o,n}                              ∀ o, i, n  (package linking)
      Σ_{o,i: k_i=k} q_i · x_{o,i,n} ≤ R[n,k]          ∀ n, k     (inventory)
      Σ_{o,i} q_i · x_{o,i,n} ≤ Q[n]                   ∀ n        (capacity)
```

Consolidation is rewarded through `y`: a second node used for the same order
pays its own `c^{ship} + c^{pkg}`, so multi-line orders gravitate to one node
unless split genuinely saves money.

## Exactness claims (verify each)

1. **The objective equals the simulator's realized cost for the batch.**
   The simulator makes one package per (order, node) pair and prices it with
   the same `best_package_shipping` min. The per-kg weight component is linear
   in lines and identical on both routes (direct and sortation both charge
   `ship_per_kg`), so it separates out of the min and can be charged per line
   (`c^{line}`) instead of per package. Distance + base parts depend only on
   (order, node) — charged on `y`. Labor and lost-sale costs are per line.
   *(Caveat: exact given the one-package-per-order-node simplification of §3.4;
   if packages ever get weight limits, this decomposition must be revisited.)*
2. **`y` may be continuous.** Its objective coefficient is positive and it only
   appears in `x ≤ y`, so at any optimum `y = max_i x_{o,i,n} ∈ {0,1}` when `x`
   is integral.
3. **`r` may be continuous.** `r = 1 − Σ_n x_{o,i,n}` is integral whenever `x`
   is integral.
4. **Rejection keeps the model always feasible** (`x = 0, r = 1`), so
   infeasibility can only mean a construction bug.

## Candidate pruning (scale control, PROJECT_PLAN.md §3.5)

`N_{o,i}` = nearest `candidate_stores` stores to the customer + all DCs,
filtered to nodes with `R[n,k_i] ≥ q_i` and `Q[n] ≥ q_i`. If that set is empty,
the nearest 3 feasible nodes anywhere are added, so pruning alone never causes
a rejection that P1 would have filled. Pruning makes P2 an approximation of the
unpruned batch optimum — state this in the thesis.

## Solver and robustness

- CBC via PuLP, single-threaded (deterministic for a fixed input and version),
  `milp_time_limit_s` per batch.
- Only proven-`Optimal` solutions are used. Anything else (timeout, failure)
  falls back to the myopic P1 rule for the whole batch (`n_fallback_batches`).
- Extracted picks are re-validated against a `BatchLedger`; an infeasible pick
  (impossible for a proven optimum; guards solver quirks) is patched to the
  nearest feasible node (`n_patches`). Both counters should be ~0 in reports —
  check them.

## Size estimate

~200 orders × ~1.9 lines × ≤12 candidates ≈ 4.5k binary `x`; `y`, `r`
continuous. The LP relaxation is a tight assignment-like polytope; CBC solves
these in seconds (milestone: 200-order batch < 30 s).

## Known limitation (by design — P3's job)

P2 is *batch-myopic*: it ignores the opportunity cost of depleting store stock
that walk-in customers will want later. P3 adds the inventory-protection
penalty `π[n,k]` to `c^{line}` — nothing else in this model changes.
