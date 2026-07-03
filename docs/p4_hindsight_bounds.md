# P4: Hindsight Benchmarks — a Bracket on the True Optimum

> **You must own this math.** The lower-bound proof below is short but it is
> what makes your "optimality gap" numbers defensible. Verify it against
> `src/omnifulfill/policies/p4_hindsight.py`.

## Why not the exact hindsight MILP

The full-horizon problem (every line × every node × inventory that couples
days through cumulative depletion and walk-in sales) has ~5M binaries at the
default 28-day / 2,000-orders-per-day scale — far beyond CBC and beyond
PuLP's model-building speed. PROJECT_PLAN.md §3.5 anticipated this. Instead
of one mislabeled number, P4 reports a **bracket**:

```
P4a  ≤  OPT_hindsight  ≤  realized cost of ANY strategy, including P4b
(provable LB)                (achievable clairvoyant benchmark)
```

Report each policy's gap to P4a (rigorous, possibly loose) and its distance
to P4b (tight in practice, but a benchmark — not a bound on the policy).

## P4a: the provable lower bound

Total measured cost = fulfillment-side costs + walk-in lost sales. Bound each
part independently (a sum of lower bounds is a lower bound).

### Fulfillment: per-order unconstrained minimum

Relax (i.e. delete) inventory and capacity constraints. Then orders decouple:
each order can be fulfilled any way at all, so its realized cost is at least
the minimum over *all* assignments of its lines. Two observations collapse
that minimum to three easy candidates:

1. A line's cost at node n is `labor_rate(n)·q + ship_per_kg·w·q` — it depends
   on n only through the labor rate, which takes just two values (store, DC).
2. Any assignment using both a store and a DC is dominated: keep the DC
   package, move every fulfilled line to it (DC labor is the cheaper class),
   drop the store package and its `y` cost.
   *(If DC labor were ever configured above store labor, the same argument
   runs with the classes swapped — the code takes min over both candidates,
   so the bound stays valid either way.)*

So: `min( all-fulfilled-at-cheapest-store, all-at-cheapest-DC, rejection mix )`,
where within each candidate every line independently takes
`min(line cost, lost-sale cost)`, and "cheapest" is by the fixed+distance
shipping part with the direct-vs-sortation route min (route choice is
weight-independent because both routes charge the same per-kg rate).
Reroute fees only ever add realized cost, so ignoring them keeps the bound.

### Walk-in: structural scarcity

For each store n and SKU k, units sold to walk-ins over the measured window
cannot exceed the initial true stock (inventory only depletes; online picks
deplete it further). Hence measured walk-in lost units are at least
`max(measured demand − initial true stock, 0)`, valued at the walk-in margin
factor. This is the "unavoidable by any policy" part of walk-in loss.

### Validity summary

Every realized run satisfies: fulfillment cost ≥ Σ per-order minima (its
actual assignment is feasible in the relaxed problem) and walk-in loss ≥
structural scarcity (physics of depletion). Therefore
`cost_total ≥ lb_total` for **every policy, every seed** — this is asserted
in tests across P0–P3. Looseness comes from ignored couplings: when
inventory is tight or capacity binds, the true OPT sits well above P4a.

## P4b: the day-clairvoyant benchmark

A cheating policy, run through the ordinary simulator for cost accounting:

- one batch per day (perfect intra-day consolidation, no batching frictions);
- sees the day's **realized** walk-in demand and co-optimizes: sell variables
  `s[n,k] ≤ w_today[n,k]` share stock with picks (`picks + s ≤ true stock`)
  and earn back the walk-in margin in the objective;
- uses **true** (phantom-corrected) stock, so record inaccuracy cannot hurt it;
- is myopic across days: it does not protect stock for *future* days' walk-ins
  (that is P3's forecast-based job — P4b can lose to P3 on multi-day traces,
  which is itself a reportable finding about the value of look-ahead).

Its realized cost is achievable under within-day clairvoyance, so it upper
bounds `OPT_hindsight` and serves as the practical yardstick: a policy close
to P4b has little left to gain from better same-day information.

## Reporting guidance for the thesis

- Headline: `gap_to_lb = cost_total / lb_total − 1` per policy per cell, with
  paired CIs like every other metric.
- Always show P4b in the same table so readers see how much of the P4a gap is
  looseness of the bound vs. genuine policy slack.
- State plainly that P4a ignores inventory/capacity coupling and that P4b is
  a benchmark, not a bound on policies. Never call either "the optimum".
