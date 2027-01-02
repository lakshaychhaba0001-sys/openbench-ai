# Statistical Methodology

This document describes the statistical primitives in `openbench.stats`. They are
standard-library only and operate on per-item values that the caller has already aligned on
stable record IDs, filtered and sorted by ID.

> **Where they are used.** `openbench analyze` (paired comparison, section 14),
> `stats.decompose_variability` (repeated runs, section 15), `openbench preferences analyze`
> (section 16) and `evaluate --confidence-intervals` (section 17) apply these primitives to
> stored results. Without those commands and flags, existing outputs and scores are unchanged.

Every procedure below states its assumptions and whether its inference is **exact** or
**approximate**. Nothing here is a claim of scientific validation or of absolute model
quality: results describe these models, prompts, settings and reference answers on the
analysed items.

---

## 1. Unit of analysis and estimands

- By default the independent unit is the **dataset item**. With repeated runs, an item's
  value is the mean of its metric over that model's valid repetitions. Each item counts once.
  With clustered paired analysis, the independent units are the groups of items (section 14).
- **Paired difference:** d_i = y_B,i − y_A,i, with A the baseline and B the challenger. The
  estimand is the population mean difference Δ = E[d], treating the analysed items as a
  random sample from a larger population of similar items.

## 2. Metric kinds (`score_kind`)

`BaseMetric.score_kind` is a class attribute: `"binary"`, `"bounded_continuous"` or
`"unknown"` (the default for custom metrics). It only selects statistical procedures and
never changes scores.

| Metrics | `score_kind` |
| --- | --- |
| `exact_match`, `accuracy`, `number_match`, `regex_match`, `checklist_solved` | `binary` |
| `keyword_coverage` (`keyword_match`), `precision`, `recall`, `f1`, `rouge`, `rouge_1`, `rouge_l`, `bleu`, `semantic_similarity`, `lexical_similarity`, `structured_output`, `field_match`, `checklist`, `llm_judge` | `bounded_continuous` |

`select_difference_test(score_kind, repetitions_a, repetitions_b)` returns
`"mcnemar_exact"` (binary, one repetition per arm), `"sign_flip"` (bounded-continuous, or
binary with more than one repetition in an arm), or `None` (unknown: interval only).

## 3. Confidence intervals: paired percentile bootstrap

`bootstrap_mean_ci` / `paired_bootstrap_ci`:

- **Defaults:** B = 10,000 resamples (a warning below 1,000); confidence level 0.95, which
  must lie in [0.5, 0.999].
- **Algorithm:** each resample draws n indices with replacement from the `bootstrap` random
  stream and computes the mean with `math.fsum`. The percentiles use the linear-interpolation
  convention of `compute_percentile`. The reported standard error is the sample SD of the
  resampled means, computed exactly and rounded once so that it is identical on Python
  3.10–3.13 (v0.4.0).
- **Optional stratified resampling:** within each stratum, keeping each stratum's size, with
  one stream per stratum (`stratum:<label>`).
- **Edge cases:** n < 2 gives no interval (`insufficient_items`). If all values are equal,
  the interval is a single point with warning `degenerate_zero_variance`.

**Interpretation.** The interval describes uncertainty about the mean over a population of
similar items, for these fixed models, prompts, settings and references. It does not cover
run-to-run generation noise, other datasets, or errors in references. It is never evidence of
equivalence on its own, and the percentile bootstrap tends to under-cover at very small n.

## 4. Exact McNemar test (binary, one repetition per arm)

`mcnemar_exact(b, c)`, with b = #(A wrong, B right) and c = #(A right, B wrong).

- **Hypothesis:** among discordant items, either direction is equally likely (P = ½).
- **p-value:** min(1, 2·P(X ≤ min(b, c))) with X ~ Binomial(b + c, ½), computed in exact
  rational arithmetic. The doubling is conservative.
- **Assumptions:** independent items; one binary outcome per item per arm; the same metric
  definition in both arms.
- **Edge cases:** b + c = 0 gives p = 1 and warning `no_discordant_pairs`; b + c < 10 gives
  warning `few_discordant_pairs`.

## 5. Paired sign-flip permutation test (difference test)

`sign_flip_test(differences)` tests the null of no difference, two-sided, for
bounded-continuous metrics and for per-item means of repeated runs.

**Statistic.** The studentized mean t = d̄/(s/√n) is reported. Under any sign flip
Σd_i² is unchanged, so t is a strictly increasing function of the mean. **Studentization
therefore gives exactly the same p-values as the plain mean: it does not improve, and does
not change, the test's validity.** The implementation compares exact sums of signed
differences: floats are converted to integers over a common power-of-two denominator, so
there is no rounding drift.

**What the p-value means:**

| Null hypothesis | Status |
| --- | --- |
| **Sharp exchangeability:** the two arms are interchangeable on every item, so each d_i is symmetric about 0 | **Exact.** All 2ᵏ sign patterns are equally likely given the \|d_i\|. |
| **Zero mean difference** only | **Approximate.** First-order asymptotically valid for independent items with finite variance; not exact under skew or ties. |

**Permutation distribution:**

- **Exact enumeration** (Gray-code order) when k ≤ 20 non-zero differences (limit decided
  from the Stage 1 timing: about 0.5 s at k = 20).
- **Monte Carlo** otherwise: P = 9,999 sign vectors from the `permutation` stream, with
  p = (1 + count)/(P + 1). The p-value is never zero, and its Monte Carlo standard error is
  reported. For larger `k`, the Monte Carlo loop evaluates signed sums via precomputed bit-chunk
  lookup tables (10-bit or 8-bit blocks), giving the exact same integer sums and p-values for
  every seed while substantially speeding up multi-model pairwise ranking (#73).

**Labels.** `permutation_distribution` (`exact_enumeration` or `monte_carlo`) describes how
the null distribution was computed, not whether the inference is exact. `validity` states
`{"sharp_exchangeability_null": "exact", "mean_difference_null": "approximate"}`. Reports
never say "exact test" without that qualifier.

**Edge cases:** n < 2 gives `insufficient_items`; all differences zero gives p = 1 and
warning `all_differences_zero`.

**Power depends on k, not n.** When only 0 < k < 10 differences are non-zero, the warning
`few_nonzero_differences` is emitted, and `details.minimum_attainable_p_two_sided` reports
2/2ᵏ (1/(P + 1) on the Monte Carlo path). For example, with k ≤ 5 a two-sided test can never
reach α = 0.05, whatever n is.

## 6. Multiple comparisons

`adjust_p_values(p, method)`:

- **Holm** (default; controls the familywise error rate under arbitrary dependence).
- **Benjamini–Hochberg** (`"bh"`, warning `controls_fdr_not_fwer`).
- **None** (warning `no_multiplicity_correction`).

Raw and adjusted values are both reported. Equivalence tests form a separate Holm family
(section 9).

## 7. Significance, practical importance and equivalence are separate

1. **Significance:** a p-value compared with α. A non-significant result is never described
   as "equivalent", "the same" or "no difference".
2. **Practical importance:** `classify_practical_importance(lower, upper, δp)` classifies a CI
   as `exceeds_practical_threshold`, `below_practical_threshold` or
   `inconclusive_relative_to_threshold`. This is descriptive and makes no equivalence claim.
3. **Equivalence:** only through a formal TOST with a margin δe fixed before the analysis
   (sections 8–9).

**Effect sizes.** `paired_effects` reports:
- the mean difference (primary, in metric units);
- the SD of differences;
- d_z (descriptive);
- the probability of superiority, (wins + ½·ties)/n, with ties defined as |d| ≤ 1e-9;
- win, loss and tie counts.

`binary_paired_counts` reports the 2 × 2 table and the risk difference.

**Sample-size warnings:**
- n < 10: `very_small_sample`.
- n < 30: `low_power_wide_intervals`.
- Binary with b + c < 10: `few_discordant_pairs`.
- Sign-flip with 0 < k < 10 non-zero differences: `few_nonzero_differences`.

**Input validation.** Every exported function in `openbench.stats`, including the
low-level helpers `studentized_mean`, `score_statistic`, `binary_exact_p_upper`,
`binary_exact_p_lower` and `binary_exact_interval`, validates direct calls:

- NaN and infinite data values, margins, tolerances and `delta0` raise `ValueError`.
- Integer parameters (resamples, permutations, limits, counts, repetitions, seeds) must be
  integers, so booleans and floats raise `TypeError`. `alpha`, `margin` and
  `decision_alpha` must be real numbers (not booleans).
- Margins must be positive and finite (`tost_bootstrap_t`), or lie in (0, 1) for the
  binary procedures. `delta0` must lie in (-1, 1); `tolerance` must be positive and
  finite; `alpha` and `decision_alpha` must lie in (0, 0.5).
- `binary_paired_counts` accepts the numbers 0 and 1 (int or float) and rejects booleans.

Internal tight loops call an unchecked core (`_score_statistic`) after the public entry
point has validated its inputs, so validation adds no per-cell cost.

## 8. Equivalence for binary metrics: exact unconditional score TOST

`tost_paired_binary_exact(b, c, n, margin, alpha)` applies to binary metrics with one
repetition per arm.

**Model and estimand.**
- The counts (b, c, n − b − c) are trinomial, with q₀₁ = P(A wrong, B right) and
  q₁₀ = P(A right, B wrong).
- The estimand is Δ = q₀₁ − q₁₀, estimated by Δ̂ = (b − c)/n.
- **Nuisance parameter:** at a boundary value Δ₀, q₀₁ = θ + Δ₀ and q₁₀ = θ, with θ in
  [max(0, −Δ₀), (1 − Δ₀)/2].

**Hypotheses.**
- Lower: H01 Δ ≤ −δe, against Δ > −δe.
- Upper: H02 Δ ≥ +δe, against Δ < +δe.
- Equivalence is established (unadjusted) iff p_TOST = max(p₁, p₂) ≤ α. This is the
  intersection–union principle.

**Statistic (Tango 1998).**
- Restricted MLE: θ̃ is the admissible root of 2nθ² + Bθ + C = 0, with
  B = −(b + c) + Δ₀(2n − b + c) and C = −cΔ₀(1 − Δ₀). It is computed in a cancellation-free
  form: (−B + √D)/(4n) if B ≤ 0, otherwise 2C/(−B − √D).
- Score statistic: Z = (b − c − nΔ₀)/√V, with V = n(2θ̃ + Δ₀(1 − Δ₀)).

**Exact unconditional p-value.**
- **Upper:** p₂ = sup over θ of P_θ{Z(+δe) ≤ z_obs + 1e-12}. Ties count as at least as
  extreme.
- **Lower:** p₁ is the same calculation on the swapped counts (c, b).
- **Validity:** for every θ on the boundary, P_θ(p ≤ u) ≤ u, because p ≥ F_θ(z_obs) and the
  probability integral transform holds for discrete Z. So the size is ≤ α at **every** n.
  There is **no minimum sample size** for validity; small n simply gives large p-values, and
  sample-size warnings are reported.
- **Asymptotic p-value:** the normal p-value Φ(Z) is reported as a diagnostic only. It is
  never used for the decision, and never as a fallback.

**Certified numerical supremum.** The tail probability is a polynomial f(θ). The reported
p-value is a **certified upper bound** on its supremum:

1. **Rejection region.** For every m = b + c, the rejection region in b is checked to be a
   prefix {0..k_m} by scanning all outcomes. If it is not, the result is `not_established`
   with reason `non_monotone_rejection_region`. Then f(θ) = Σ_m Bin(m; n, ψ)·BinCDF(k_m; m, π),
   with ψ = 2θ + Δ₀ and π = (θ + Δ₀)/ψ, is evaluated in O(n) by walking the binomial CDF.
2. **Zeroth-order enclosure on a cell [θ₁, θ₂].**
   - Bin(m; n, ψ) is unimodal in ψ, so it is at most its value at ψ = m/n clipped to
     [ψ(θ₁), ψ(θ₂)].
   - BinCDF(k; m, π) is decreasing in π, so it is at most its value at the smaller of
     π(θ₁) and π(θ₂).
   - The product of these per-term maxima bounds every term, so it bounds f on the cell.
3. **First-order enclosure** (cells narrower than 10⁻⁴).
   - f′(θ) = n[G₁ + G₂] − 2n·G₃, where G₁–G₃ are probabilities of three shifted prefix sets
     at size n − 1.
   - Each Gᵢ is enclosed by evaluating the cell probabilities at the favourable cell
     endpoints.
   - This gives f(θ) ≤ f(mid) + (h/2)·max(0, U′, −L′) on the cell.
4. **Branch and bound.** Start with 32 cells. Repeatedly split the cell with the largest
   bound until the gap between the largest bound and the best evaluated value is at most
   10⁻⁹ (above the floating-point allowance below). The bound remains valid if the refinement
   cap is reached, and this is flagged.
5. **Floating-point allowance and upward rounding.** Each evaluation carries an explicit
   absolute allowance A = S·(64ε(log n! + 1) + 8ε) + 16nε, with ε the machine epsilon.
   - S is the **actual** number of probability terms in the walks for the threshold arrays
     involved. It is counted, not assumed, so the bound does not rely on k_m being
     monotone in m.
   - The 64ε(log n! + 1) per term assumes `math.lgamma` is within 8 ulp; the test suite
     checks this for k ≤ 1,001 against 60-digit `decimal` arithmetic (measured worst
     case: 3.21 ulp).
   - It also uses pmf·|k log π| ≤ log m! + 1, so terms with tiny π are covered.
   - The 16nε covers evaluation points whose (ψ, π) are rounded off the exact boundary.
   - **Outward widening:** the cell-enclosure parameters (ψ, π and the q₀₁, q₁₀, R used
     in the derivative enclosure) are widened by 8ε, so their own rounding cannot shrink
     an enclosure.
   - **Rounding up:** the allowance is added to every bound, and the result is rounded up
     to the next float. Early-exit decisions compare exactly that rounded value with α, so
     a decision and a full computation can never disagree.

The reported p-value is therefore never below the true supremum, under that floating-point
model. The model is an engineering bound with safety factors, not a machine-checked
interval-arithmetic proof. Against exact rational evaluation (n ≤ 30), the measured error stays
below 1% of the allowance. The gap is reported (`numerical.*.gap`); typically it is below 2·10⁻⁸.

- **Independent checks** in the test suite:
  - exact-rational polynomial bounds for small n, where p lies between a dense-grid lower
    bound and a Lipschitz upper bound;
  - a NumPy full-enumeration reference;
  - the analytic case n = 20, b = c = 0, which gives 0.9²⁰;
  - the published Tango interval for b = 1, c = 7, n = 21 ([−0.5172, −0.0260], from the
    `contingencytables` package as printed in the `ratesci` vignette);
  - exact enumeration of the production rule's size.
- **Interval.** The (1 − 2α) interval inverts the **same conservative** one-sided tests. It
  uses a 21-point scan (the margin points are added) and bisection to 10⁻⁵, deciding each
  point with the certified bound. It is reported as an open interval (L, U) whose endpoints
  are certified-rejected values, so every non-rejected Δ₀ lies strictly inside. A
  non-monotone scan is flagged `interval_non_monotone`. The decision always comes from p₁ and
  p₂. The interval agrees with it on every reference case and on every table with n ≤ 6.
- **Boundary rule at Δ₀ = ±1.** These points are decided exactly, not computed.
  - H: Δ ≥ −1 and H: Δ ≤ +1 are the whole parameter space, so they are never rejected.
  - H: Δ ≥ +1 forces every item to be (A wrong, B right), so it is rejected exactly when
    b < n. This is also the limit of the test as Δ₀ → 1.
  - H: Δ ≤ −1 is rejected exactly when c < n.
  - So tables where every item is discordant in one direction (b = n or c = n) have an
    interval ending at ±1. For b = n the lower end is 2α^(1/n) − 1, which the test suite
    checks analytically.
- **Computation limit.** n ≤ 500 (decided from the Stage 1 timing: about 40 s per
  comparison with its interval at n = 500). Above this limit the result is
  `not_established` with reason `exact_computation_limit` and no p-value. It **never**
  falls back to the asymptotic test. Callers may pass a larger `max_n` explicitly.

**Assumptions:**
- independent items forming a random sample from the item population;
- one repetition per arm, with the same metric definition in both arms;
- a margin fixed in advance.

For a fixed set of heterogeneous items, the test is expected to be conservative but is not
claimed exact.

## 9. Holm adjustment and intervals for equivalence

`equivalence_family_holm(results, alpha)` adjusts p_TOST across one equivalence family.
Members are the results that have a p_TOST and are not descriptive-only.

**Fields reported per comparison:**
- the margin and α;
- the unadjusted p-values and `result_unadjusted`;
- `adjusted_p_tost` and `familywise_result` (**the headline decision**);
- the family's ID, size and correction;
- the per-comparison interval, with `multiplicity_adjusted: false`.

**Interval policy.**
- **No Holm-related or simultaneous interval is reported.** The per-comparison interval
  agrees with the **unadjusted** decision only.
- **Fixed label:** "90% interval for this comparison alone (not adjusted for multiple
  comparisons). The familywise equivalence decision uses the Holm-adjusted p-value."

## 10. Continuous equivalence: disabled in v0.4.0 (opt-in bounded method in v0.5.0)

> **v0.5.0:** the bootstrap-t TOST below is still descriptive only. A different, opt-in
> method with a finite-sample guarantee is available: `--continuous-equivalence
> empirical_bernstein` (section 22).

`tost_bootstrap_t(differences, margin, alpha)` implements the null-imposed bootstrap-t TOST:
- translated null;
- plug-in resample standard error;
- B = 9,999 resamples (α(B + 1) is an integer);
- (1 + count)/(B + 1) p-values;
- degenerate resamples kept;
- an order-statistic dual interval.

**It never produces an equivalence claim.** The pre-specified calibration did not validate
any minimum sample size: six of 150 cells failed the unchanged criterion, including cells at
n = 500. So every result is `not_established` with reason `method_not_validated` (or an
earlier gate: `insufficient_items`, `degenerate_zero_variance`). Results are marked
`descriptive_only`, and they are excluded from the Holm family. Enabling the method would
need a new, pre-specified calibration protocol and separate approval.

## 11. Determinism

- **Random streams:** each procedure uses its own stream, `random.Random(seed)` with
  seed = first 8 bytes of SHA-256(f"{analysis_seed}|{purpose}|{metric}|{arm_a}|{arm_b}"). The
  purposes are `bootstrap`, `permutation`, `equivalence` and `stratum:<label>`.
- **Same inputs, same results:** identical inputs, parameters and seed give identical
  results, regardless of the order in which analyses run.

## 12. Literature

- **Tango (1998), Statistics in Medicine 17:891–908:** the source of the score statistic.
- **Davidson & MacKinnon (2000):** Monte Carlo test sizing.
- **Efron & Tibshirani (1993, ch. 16):** the translated-data bootstrap test.
- **Hall & Wilson (1991):** bootstrap-test guidelines.
- **Hall (1992):** Edgeworth theory for bootstrap-t.
- **Holm (1979), Scandinavian Journal of Statistics 6:65–70:** step-down familywise correction (sections 6, 18).
- **Connor (1987), Biometrics 43:207–211:** sample size for paired binary comparisons (section 19).
- **Maurer & Pontil (2009), COLT:** empirical Bernstein bounds (section 22).
- **Angelopoulos, Bates, Fannjiang, Jordan & Zrnic (2023), Science 382:669–674:** prediction-powered inference (section 21).

These citations still need to be checked against the original papers. None of the validity
arguments above depends on them.

## 13. Known limitations

- **Binary:** the size guarantee depends on the trinomial (random-sample) model and on the
  stated floating-point allowance, which is an engineering bound with safety factors, not a
  machine-checked proof.
- **Continuous:** the bootstrap-t method is asymptotic and not validated, so it stays
  descriptive. The v0.5.0 bounded method (section 22) is valid but needs many items.
- **Sign-flip:** approximate for the zero-mean-difference null.
- **Holm:** gives familywise decisions only, with no simultaneous intervals.
- **Small datasets:** the built-in 20-item datasets have low power. Equivalence there is
  typically not established, which is not evidence of a difference.

## 14. Paired comparison pipeline (`openbench analyze`)

1. **Alignment.** Items are aligned on record IDs. An arm's per-item value is the mean of
   its valid repetitions. Each aligned item contributes one value to the point estimate.
2. **Missing data.** `complete_case` (default) uses items that both arms have an answer for;
   `missing_as_failure` scores missing outputs 0.0. Refused, empty and broken answers score 0.0
   with either (v0.6.1; before, `complete_case` left them out). The policy, the sample count
   and the exclusions by reason are recorded.
3. **Default method selection by `score_kind`** (section 2). Binary metrics with one repetition
   per arm use exact McNemar. Continuous metrics and repeated binary metrics use the sign-flip
   test. Unknown metrics get a CI only. The CI is always the paired percentile bootstrap.
4. **Multiplicity.** Every difference test forms one family (Holm by default); equivalence
   forms a separate Holm family; failure-rate comparisons form a third. Category and
   difficulty breakdowns are descriptive unless stratum tests are requested.
5. **Compatibility.** Hard incompatibilities (record content, metric version, options or
   normalization) block inference. The exploratory mode is descriptive only.

### Clustered paired comparisons

When `--cluster-by` names a metadata field, the sampling units are the **independent
clusters**. Scores within a cluster may be dependent. Let `S_g` be the sum of the paired
differences in cluster `g` and `n_g` its item count. The estimate is
`sum(S_g) / sum(n_g)`, so larger clusters contribute more items. For the approximate
percentile interval each bootstrap draw samples the observed number of clusters with
replacement and computes this same ratio using the sizes of the sampled clusters.

Each aligned item must agree across arms and repetitions on its cluster ID and on whether
that ID is missing. An item whose ID is absent, null or blank in every source forms its
own singleton. The report warns if any items needed this fallback and reports both the
cluster count and the missing-ID item count for each comparison. With all IDs missing,
the resampling units are the individual items and the analysis is equivalent to item-wise inference.

The two-sided `cluster_sign_flip` test flips one sign on each whole-cluster sum `S_g`
for binary and continuous metrics. Independent clusters and exchangeability of the two
arms for each whole cluster give the sharp null under which sign randomization is exact.
A zero mean difference alone gives an approximate justification. The enumeration limit
applies to the number of nonzero cluster sums (20 by default). Above that limit, the
test samples signs and applies the Monte Carlo correction from section 5. For single-run
binary scores with one item per cluster, the number of positive discordances has an
exact binomial distribution under sign flips. It gives the McNemar p-value at any size.

With at least two clusters, all-zero cluster sums give p = 1 even when individual
items differ. Fewer than 20 clusters trigger an instability warning and fewer than two
leave the CI and test unavailable. Category, difficulty and failure-rate results show
counts for their own items. Clustered breakdowns are descriptive. The CLI rejects
`--stratum-tests` and `--stratified-bootstrap` with `--cluster-by`.

**Null calibration.** A fixed-seed simulation (seed 90) generated 1,200 datasets of
12 independent passages with four binary questions each. Each passage favored either
model with equal probability. Each question independently followed its passage's sign
with probability 0.85, giving zero marginal difference and within-passage correlation
0.49. At a nominal 5% level the cluster test rejected in 41 trials (3.42%) and the
item-wise exact McNemar test in 211 (17.58%). For a true 5% rejection rate, the 99.9th
percentile is 85 rejections across 1,200 independent trials. The observed rates describe
this simulation design.

An exact check with nine independent passages and two identical differences per passage
gave 20 clustered rejections versus 92 item-wise rejections across all 512 equiprobable
null datasets. With the statistical reference dependencies installed, run
`python -m pytest tests/reference/test_reference_clustered.py` to reproduce both checks
and the independent bootstrap and permutation comparisons.

## 15. Repeated-run variability

Generation variability is measured within items: per-item variance across valid
repetitions, the share of items that change, and the binary flip rate and pairwise
agreement. Item variation is the spread of per-item means, with a percentile bootstrap CI
over items. Failures are reported per repetition.

These three are kept separate. Repetition noise never enters the question-level standard
error: changing only the repetition pattern around fixed per-item means leaves the CI
unchanged, and a test checks this. v0.5.0 adds variance components and a two-level CI
alongside these (section 20); the question-level CI is unchanged.

## 16. Human preference statistics

- **Win rate.** Each task's value is the mean of its annotations (A = 1, tie = 0.5, B = 0;
  `neither` excluded). The headline is the mean over tasks.
- **CI.** A percentile bootstrap over tasks, which treats annotations of one task as a
  cluster.
- **Assumptions.** Tasks are a sample of similar tasks and annotators are exchangeable
  within a task. Annotator effects are not modelled.
- **Agreement.** Cohen's κ (pairwise) and Fleiss' κ (tasks with the modal number of
  ratings) are descriptive. They are unstable with few shared tasks and sensitive to
  imbalanced categories.
- **Elo.** Order-dependent and relative to the pool; it does not replace the win-rate
  statistics.
- **Bradley-Terry (`--ratings bradley-terry`).** A Bradley-Terry model is fitted to all
  usable comparisons at once by maximum likelihood with the MM algorithm (no
  dependencies; models in stable sorted order; stops when the largest per-iteration
  change in log strength is below 1e-10, at most 10,000 iterations). Ties count as half
  a win for each model; `neither` is excluded from the fit but kept in the win-rate
  summary. Log strengths are centred on the pool and relative to it; comparisons are
  treated as independent, so task clustering and annotator effects are not modelled and
  the fit provides point estimates only. To allow for numerical error, models within
  `1e-9` of the highest log strength in a rank share that rank (e.g. 1, 1, 3).
  Ratings appear in JSON, Markdown and HTML. CSV keeps its fixed preference table.
  A disconnected comparison graph or a win digraph that is not strongly connected
  (e.g. a model that never wins or never loses) prevents a finite, identifiable fit.
  Even a finite fit can converge slowly when few comparisons connect two groups.
  If the iteration limit is reached without convergence, the report gives the reason
  `did_not_converge` and withholds ratings and ranks.

## 17. Opt-in evaluation confidence intervals

`evaluate --confidence-intervals` reports, per metric, two percentile bootstrap CIs over
items:

- `headline`: missing responses count as 0.0, so the estimate equals the headline score;
- `evaluated_only`: only items with a response.

The same interpretation and small-sample caveats as section 3 apply.



## 18. Ranking several models (`openbench rank`, v0.5.0)

- **Input.** Items shared by all models, complete cases only; per-item values as in section 14.
- **Pairwise tests.** Every pair of models is compared with the same test `analyze` would use
  (exact McNemar for single-run binary metrics, otherwise the sign-flip test). All
  `k (k - 1) / 2` p-values form one Holm family.
- **Rank intervals.** A model's best possible rank is `1 + (number of models significantly
  better)`; its worst is `k - (number significantly worse)`. Because Holm controls the
  familywise error rate, all intervals hold together with probability of about `1 - alpha`.
  Holm with directional conclusions is not formally guaranteed to control directional errors
  in every dependence structure, so the calibration study below checks it.
- **Not told apart from the top** (`tied_with_top` in the JSON). Not significantly different from the
  best observed model after Holm. It isn't a tie: a tie has to be shown, as in section 8.
- **Missing results (v0.6.0).** A significant pair is tested again with every missing score at the end of its
  range (0 or 1) that is worst for the model ahead, and all pairs adjusted that way together.
  If it isn't significant any more, a warning names the pair. The p-value only grows when the model ahead scores
  lower or the other one higher, so this one case stands for every way to fill the gaps. `analyze` does the same,
  for equivalence too, with both ends. The reported numbers stay those of the complete cases.
- **`p_best_bootstrap`.** The share of item resamples (up to 2,000) in which the model has the
  highest mean. It describes how stable the top spot is; it is not the probability that the
  model is truly best.
- **Calibration.** `tests/reference/_ref_v050_calibration.py`, 300 simulated datasets in each
  of six configurations (continuous and binary, 3 to 5 models, ties in the truth, 30 to 100
  items): simultaneous coverage was 0.997 to 1.000 against a required 0.925. The intervals are
  conservative, so they are wider than a sharper (non-simultaneous) method would give.
- **Baseline mode.** `--baseline ARM` keeps the shared item set and adds a separate family of
  `k - 1` comparisons, one per challenger, with Holm correction across that family. Each
  comparison reports the signed challenger-minus-baseline difference, an unadjusted
  per-comparison bootstrap CI, the Holm-adjusted p-value and a verdict. When the adjusted
  p-value is at most alpha, the verdict is `better` if the difference favours the challenger
  in the metric's declared direction and `worse` if it favours the baseline; otherwise it is
  `not distinguishable`.
  The CI is not used for the verdict and is not simultaneous. With one challenger, Holm
  leaves the p-value unchanged. The all-pairs rank intervals are still reported and use their
  own Holm family.
- **Baseline calibration.** Under a global null where every arm is drawn from the baseline's
  distribution, the familywise rate of at least one challenger being declared better or worse
  was 0.023 to 0.047 across six configurations (2 to 5 models, 30 to 100 items, continuous
  and binary), against a nominal 0.05 and a one-sided Monte Carlo threshold of 0.075
  (300 simulations per configuration).

## 19. Sample-size planning (`openbench plan`, v0.5.0)

- **Binary metrics** use the exact McNemar test. With `p01` = P(baseline wrong, challenger
  right) and `p10` = P(baseline right, challenger wrong), power at `n` items is computed exactly:
  the number of disagreements is `Binomial(n, p01 + p10)` and, given `d` disagreements, the
  challenger's wins are `Binomial(d, p01 / (p01 + p10))`. Discordant counts more than 10 standard
  deviations from their mean are skipped (their weight is below 10^-16). Above 3,000 items a
  normal approximation (Connor 1987) is used.
- **Inputs.** Power depends on both the difference and how often the models disagree. Give
  the disagreement rate (`--discordance`), estimate it from two pilot runs (`--pilot-runs`), or
  give the baseline accuracy, in which case errors are assumed independent. Real models
  usually agree more than independent ones, so this usually overstates the sample size.
- **Discreteness.** Exact power is not monotone in `n`. The planner reports the smallest `n`
  that reaches the target and keeps it for the next 2% of items (5 to 25).
- **Continuous metrics** use `n = ((z_{1-alpha/2} + z_power) * sd / delta)^2`, with the SD of
  per-item differences given or estimated from pilot runs.
- **Check.** In six configurations the exact power matched the rejection rate of the real
  test in 4,000 simulations within 3 Monte Carlo standard errors; the reference tests also
  match brute-force enumeration over all outcomes for small `n`.

## 20. Variance components for repeated runs (v0.5.0)

- **Model.** `y_ir = mu + item_i + rep_ir` on complete cases (items valid in every repetition).
- **Estimates.** ANOVA (method of moments): `sigma2_rep = MSW`,
  `sigma2_item = max(0, (MSB - MSW) / R)`. The share of variance from re-running is
  `sigma2_rep / (sigma2_rep + sigma2_item)`. Negative item variance is clipped at zero and the
  unclipped value is reported.
- **Two-level CI.** Resample items with replacement, then repetitions with replacement within
  each chosen item; percentile interval (at most 2,000 resamples). It counts the within-item
  variance more than once, so it errs on the wide side when repetitions are few.
- **Calibration.** Six configurations, 400 simulated datasets each. Five met the
  pre-specified rule. The sixth (100 items, 3 repetitions, small repetition noise) reached
  0.920 against 0.928. A post-hoc check with 1,200 more datasets gave 0.948 for the two-level CI
  and 0.944 for the standard item-level bootstrap on the same data, so the miss looks like
  Monte Carlo error. Both results are kept in the committed file, and the method is described
  as approximate. With fewer than 30 items, percentile intervals of either kind run narrow
  (0.915 at 20 items).

## 21. Agreement with people and the LLM judge (v0.5.0)

- **Automatic labels.** A metric prefers the response with the higher score (tie within
  1e-9); the LLM judge's label is defined below.
- **Human label.** The strict majority of a task's A/B/tie annotations; `neither` is ignored.
  Tasks without a strict majority are excluded and counted.
- **Statistics.** Percent agreement with a bootstrap CI over tasks, Cohen's kappa between the
  automatic label and the human majority, agreement on decisive tasks, a confusion table and
  a breakdown by category. These describe how well the automatic method imitates these
  annotators; they do not measure correctness.
- **Judge, both orders.** Every pair is judged twice with the display order swapped. A verdict
  counts only if both orders agree; otherwise it is scored as a tie and counted as
  inconsistent.
- **Bias checks.** Position bias is the share of decisive single-order verdicts that pick the
  first-shown response, with a bootstrap CI (flagged when the CI excludes 0.5). Length bias is
  the share of consistent decisive verdicts won by the longer response (flagged when the CI is
  above 0.5). Self-preference is flagged when the judge model has the same name as a judged
  model.

### Checking a judge point by point, and correcting its solved rate (v0.6.0)

`openbench.judge_check` works on checklist marks: yes or no for each point of an answer. The
guide for readers without statistics is [checking_the_judge.md](checking_the_judge.md).

**Agreement (`judge_check`).**

- **Single people, not the majority.** A majority vote is steadier than any one person, so a
  judge compared with it looks better than a person could. For each point, the judge's value is
  the share of its people who gave the judge's mark, and the people's value is the share of its
  pairs of people who gave the same mark. Both are averaged over points.
- **Their difference** uses only the points that have the judge's mark and at least two people's.
  If the judge marks like one more person, exchangeable with the others, its expected value is 0,
  also when some points have more people than others.
- **Direction by model:** the judge's yes (1 or 0) minus the share of people who said yes,
  averaged over the points of one model.
- **Intervals** are percentile bootstrap intervals that resample whole tasks (the clustered
  bootstrap of section 14), because points of one task are not independent. **Approximate**, and
  too narrow with few tasks: below 20 there is a warning.
- **Kappa** is Cohen's kappa for each pair of raters, averaged with the shared points as weight.
  Pairs for which it isn't defined are left out. With more than 9 in 10 identical marks, percent
  agreement is high by chance, and there is a warning.

**Correction (`corrected_rates`).** For one model, with the judge's result J on all N tasks and
people's result P (averaged over people) on n of them:

`corrected rate = mean of J over all N + mean of (P - J) over the n marked tasks`

- **Where it comes from.** This is the estimator of prediction-powered inference (Angelopoulos and
  others 2023) for a mean, with the marked tasks counted among the N.
- **Assumptions.** Tasks are independent draws from a population of similar tasks. The n marked
  tasks are a simple random sample of the N, chosen without looking at any answer or mark. The
  judge wasn't tuned on them. Then the estimate is right on average **whatever the judge does**.
  A judge that is often wrong makes the interval wider, not the estimate biased. The function
  refuses any other way of drawing tasks. People's marks are the yardstick: a mistake that people
  share isn't corrected.
- **Interval.** Percentile bootstrap, **approximate**. Marked and unmarked tasks are drawn with
  replacement in two separate groups that keep their sizes. A marked task brings its J and its
  P - J together, so their dependence is kept. All models share the drawn tasks, so the interval
  for a difference between two models is a paired one. Intervals aren't adjusted for the number
  of pairs.
- **Missing results.** Only tasks with a judge result for every model count, so all rates are
  about the same tasks. A drawn task that nobody got to stays in the group of unmarked tasks. Both are
  counted and give a warning, since tasks that go missing for a reason can shift the result.
- **Answers that people left open.** They may be the very answers that one model got wrong, so they aren't
  left out. Each rate is worked out twice, with all open answers solved and with none. A difference between two
  models takes the open answers of one as solved and those of the other as not solved, and then the other way round.
  Every way to settle them lies between these two ends. If the ends put different models ahead, no leader is named.
  `corrected_rate` in the JSON is then the middle of the range.
- **The interval around such a range** is that of Imbens and Manski (2004, Econometrica 72:1845-1857) for a value that
  is only known to lie in a range. The truth can't be at both ends at once. So with a wide range, a 95% interval cuts
  off 5% of the resamples beyond each end, and with a range of no width 2.5%, as always. In between, `c` solves
  `F(c + width / error) - F(-c) = 0.95`, where F is the normal distribution and `error` the larger standard error of
  the two ends, and `1 - F(c)` is cut off. It holds the true value, not the whole range, in about 95% of tests.
  1,000 invented tests per row: 400 tasks, 100 drawn, models at 80% and 65%, and a judge that passes 30% of the wrong
  answers and misses 5% of the right ones. "2.5% at each end" is the interval without this step:

| Left open | Interval of the difference holds the truth: open tasks left out | 2.5% at each end | As it is | Shows that the first model is ahead: open tasks left out | 2.5% at each end | As it is |
| --- | --- | --- | --- | --- | --- | --- |
| Nothing | 95.5% | 95.5% | 95.5% | 85% | 85% | 85% |
| 1% of all, at random | 95.1% | 97.1% | 95.4% | 85% | 77% | 82% |
| 5% of all, at random | 94.8% | 99.5% | 99.2% | 83% | 38% | 51% |
| 30% of the second model's wrong ones | 90.9% | 96.8% | 93.7% | 71% | 12% | 20% |
| 60% of the second model's wrong ones | 79.2% | 97.1% | 93.8% | 48% | 0% | 0.2% |

  With two equal models at 70% and 60% of one model's wrong answers open, leaving them out made that model look ahead,
  beyond chance, in 14% of the tests. As it is, that is 6%, and 3% with 2.5% at each end. With nothing open it is 5% too,
  but for either of the two models. The price is still a wide range, so settling the open answers is worth more than
  marking new ones.
- **No clipping.** Rates and interval ends are reported as they come, also below 0 or above 1.
  Clipping would shift the average.
- **When people and the judge never differ** on the marked tasks, resampling can't show that the
  judge makes mistakes. The warning then gives the 95% upper limit for its share of mistakes,
  `1 - 0.05^(1/n)`. With 1 to 4 differences, there is a warning that the interval may be too
  narrow.

**Few marked tasks.** Below 20, the texts of both functions make no claim about how sure a direction
is. With two equally good models, a judge kind to one and 200 tasks, "more than chance" would have
been wrong in 67% of tests with 2 marked tasks, 37% with 5, 16% with 10 and 8% with 20, instead of 5%.
A judge that marks like one more person would have been called different in 14.5% of tests with
5 tasks and 10% with 10. The interval and `order_changed` are still in the result, with a warning.

**How many to mark.** `recommended_marked_tasks(total)`: 50 for up to 200 tasks, 100 for up to 500,
150 for up to 1,000 and 300 above that. Each group gets the number that held up at its largest size.
A check at 17 sizes from 20 to 10,000 tasks (255 set-ups, with the separate implementation below) gave:

- from 120 to 2,000 tasks, 148 of 150 set-ups pass, and the other two reach 92.4%;
- at 3,500 and 10,000 tasks, one model's rate goes down to 91.6%, and the difference stays at 93% or more;
- below 100 tasks, the interval for one model's rate can be far too narrow when that model solves nearly
  everything or nearly nothing. This is the usual weakness of a percentile interval when nearly all
  results are alike, and marking more can't cure it. The difference holds up much better. With at
  least 20 marked tasks, there is a warning when fewer than 5 of a model's marked tasks were solved
  by people's marks, or fewer than 5 weren't. The worst set-ups:

| All tasks | Marked | Lowest, one model | Lowest, difference |
| --- | --- | --- | --- |
| 20 | all | 62.5% | 94.2% |
| 30 | all | 77.0% | 94.6% |
| 50 | all | 91.0% | 94.2% |
| 60 | 50 | 89.0% | 91.1% |
| 75 | 50 | 90.0% | 93.4% |

**Calibration.** The rule, fixed in advance: a 95% interval passes if it holds the true value in 93% to
97% of 2,000 simulated tests, for each of two models and for their difference. A separate
implementation tried 375 set-ups: five kinds of judge (careful, very careful, somewhat or far too kind
to one model, too strict with one), solved rates from 10% to 95%, 100 to 5,000 tasks and 30 to 300 marked.
The main sizes:

| All tasks | Marked | Passes (93% to 97%) | Lowest, one model | Lowest, difference |
| --- | --- | --- | --- | --- |
| 100 | 50 | 15 of 15 | 94.2% | 93.7% |
| 200 | 30 | 16 of 40 | 87.0% | 91.3% |
| 200 | **50** | **40 of 40** | 93.4% | 93.4% |
| 200 | 100 | 40 of 40 | 93.8% | 93.8% |
| 500 | 50 | 4 of 15 | 85.0% | 92.0% |
| 500 | **100** | **15 of 15** | 93.1% | 93.8% |
| 1,000 | 50 | 2 of 40 | 77.0% | 90.7% |
| 1,000 | 100 | 35 of 40 | 90.6% | 93.2% |
| 1,000 | **150** | **15 of 15** | 93.3% | 93.2% |
| 5,000 | 100 | 2 of 15 | 72.2% | 90.5% |
| 5,000 | **300** | 14 of 15 | 91.5% | 93.0% |

The cause of the shortfalls is few differences between people and the judge, while the unmarked tasks
add almost no uncertainty of their own: the bootstrap distribution is then lumpy and skewed. The
corrected difference was right on average everywhere, within 0.6 percentage points, which is simulation noise.

A smaller grid is part of the test suite, `tests/reference/test_judge_correction_calibration.py`, and
runs the library's own function with 1,000 resamples. Its settings were chosen after trial runs, so that
they include cases that fall short:

| Invented test | All tasks | Marked | Interval holds the truth: A / B / difference | Passes |
| --- | --- | --- | --- | --- |
| Judge far too kind to B (both models solve 60%) | 200 | 30 | 94.5% / 93.3% / 93.9% | yes |
| Judge far too kind to B (both models solve 60%) | 200 | 50 | 94.5% / 94.0% / 94.7% | yes |
| Judge far too kind to B (both models solve 60%) | 200 | 100 | 95.6% / 95.2% / 95.3% | yes |
| Judge somewhat too kind to B (70% and 60%) | 200 | 30 | 92.8% / 92.8% / 94.7% | **no** |
| Judge somewhat too kind to B (70% and 60%) | 200 | 50 | 94.5% / 95.6% / 94.8% | yes |
| Judge somewhat too kind to B (70% and 60%) | 200 | 100 | 95.7% / 95.2% / 95.4% | yes |
| Careful judge, equally strict (70% and 60%) | 200 | 30 | 93.8% / 93.8% / 93.0% | yes |
| Careful judge, equally strict (70% and 60%) | 200 | 50 | 95.1% / 95.1% / 95.3% | yes |
| Careful judge, equally strict (70% and 60%) | 200 | 100 | 95.0% / 96.2% / 95.8% | yes |
| Models that solve nearly everything (90% and 85%), judge too kind to B | 200 | 30 | 91.7% / 89.0% / 92.2% | **no** |
| Models that solve nearly everything (90% and 85%), judge too kind to B | 200 | 50 | 94.6% / 94.5% / 94.5% | yes |
| Models that solve nearly everything (90% and 85%), judge too kind to B | 200 | 100 | 95.3% / 95.1% / 95.3% | yes |
| The same, with many tasks | 1,000 | 50 | 89.2% / 92.3% / 92.8% | **no** |
| The same, with many tasks | 1,000 | 100 | 93.7% / 93.5% / 93.7% | yes |

With open answers, every one of them wrong. An interval can hold the truth in more than 97% there, because the truth
then lies well inside the range:

| Invented test | All tasks | Marked | Interval holds the truth: A / B / difference | At least 93% |
| --- | --- | --- | --- | --- |
| Judge far too kind to B (both 60%), 10% of B's wrong answers left open | 200 | 50 | 94.5% / 95.2% / 95.2% | yes |
| The same | 200 | 100 | 95.7% / 94.9% / 95.7% | yes |
| Judge somewhat too kind to B (70% and 60%), 50% of B's wrong answers left open | 200 | 50 | 94.8% / 93.7% / 94.0% | yes |
| The same | 200 | 100 | 95.5% / 94.3% / 95.0% | yes |
| Careful judge (70% and 60%), 20% of the wrong answers of both left open | 200 | 50 | 96.0% / 94.5% / 99.5% | yes |
| The same | 200 | 100 | 93.9% / 95.2% / 99.9% | yes |

In every row without open answers, the average corrected difference is within 0.2 percentage points of the true one. The judge's own
difference is off by 14 percentage points in the first setting.

**When people's marks put a verdict in doubt (v0.6.0).** The report of `openbench verdict --review` says so at the top.
For a "better", that is when the corrected 95% range holds zero, or the correction puts another model ahead. Two models
that aren't told apart are nearly level, and there almost any correction puts another one ahead. So for them it takes a
corrected range that leaves out both zero and the judge's own difference, or, for a tie, a corrected difference as large
as the gap. 250 to 1,450 invented tests per row, 5% of the judge's marks wrong for both models unless said:

| Test | Judge | Of the ties, in doubt | Of the open results, in doubt |
| --- | --- | --- | --- |
| Both solve 80%, 200 tasks, 50 marked, gap 10 points | Treats both alike | 2% | 0% |
| The same | The same, but 10% wrong | 10% | 1% |
| Both solve 80%, 100 tasks, 50 marked, gap 20 points | Treats both alike | 0% | |
| 80% and 60%, 200 tasks, 50 marked, gap 10 points | Takes half of the second model's wrong answers for right | 95% | 83% |
| 80% and 65%, 200 tasks, 100 marked, gap 10 points | Takes 6 in 10 of them for right | 95% | 92% |
| 85% and 55%, 100 tasks, 50 marked, gap 20 points | Takes 6 in 10 of them for right | 99% | |

In the last three rows, the judge's other marks are wrong in 3% of cases.

With three models or more, a pair counts only if the result rests on it. Every pair of the winner does. A "better"
between two other models, or against a model that is out of a tie, counts only if no other "better" that people's marks
leave alone keeps the same model out. A pair that isn't "better" counts if both models are still in, or if the
correction puts a model that is out ahead of one that is in. 220 invented tests per row, 200 tasks, 50 marked, gap 10 points:

| Solved | Judge | Result | In doubt if every pair counts | In doubt |
| --- | --- | --- | --- | --- |
| 95%, 70%, 55% | Treats all alike, 5% wrong | Right winner | 11% | 0% |
| 90%, 70%, 70%, 50% | The same | Right winner | 10% | 3% |
| 85%, 85%, 70% | The same | Right tie | 26% | 12% |
| 85%, 85%, 70%, 55% | The same | Right tie (75 tests) | 33% | 9% |
| 80%, 65%, 55% | Takes 6 in 10 wrong answers of the second model for right | Wrong winner or tie | 98% | 98% |
| 80%, 65%, 60%, 50% | Takes 7 in 10 of them for right | Wrong winner or tie | 100% | 100% |
| 80%, 65%, 60%, 50% | The same | Open, with a wrong model in or out | 95% | 79% |

## 22. Bounded equivalence test for continuous metrics (v0.5.0, opt-in)

- **When.** `openbench analyze --equivalence-margin M --continuous-equivalence
  empirical_bernstein`, for bounded continuous metrics and repeated binary metrics.
- **Method.** Per-item differences lie in `[-1, 1]`. After rescaling to `[0, 1]`, the empirical
  Bernstein inequality (Maurer and Pontil 2009, Theorem 4) gives one-sided confidence bounds
  that hold for any distribution and any `n >= 2`. Each one-sided test of the TOST rejects when
  its bound clears the margin; its p-value is the smallest error level at which it does,
  found in closed form. `p_TOST = max(p_lower, p_upper)`, and the results join the
  equivalence Holm family.
- **Guarantee and price.** The size is at most `alpha` without normality, symmetry or
  large-sample assumptions. The bounds are wide, so equivalence typically needs several
  hundred items and a margin that is not tiny. For example, 500 items with an SD of
  differences of 0.15 do not establish equivalence within 0.05 (p_TOST is about 0.15).
- **Calibration.** On the same 150-cell grid that the v0.4.0 bootstrap-t failed (skewed, tied and
  zero-inflated differences; 30 to 500 items), with 2,000 replicates per cell, every cell passed
  the unchanged v0.4.0 rule. The largest empirical size was 0.000: the test is very
  conservative, as its finite-sample guarantee implies.
- **Default.** `--continuous-equivalence descriptive` keeps the v0.4.0 behaviour (section 10).

## 23. The verdict: better, tied or not settled (`openbench.verdict`, v0.6.0)

- **Input.** Tasks solved or not solved. Each pair is compared on the tasks that both models have a result
  for, out of those that every model was asked. With repetitions, a task counts as solved when more than half of them solved it, so each task is one
  binary outcome per model. If repetitions without a result could change that, the task has none.
- **Difference test.** The exact McNemar test (section 4) for each pair, Holm-adjusted over all
  pairs. *Exact* when the two models are interchangeable on every task they disagree on.
- **Tie test.** The exact unconditional score TOST (section 8) with the gap the user chose, in a
  Holm family of its own. *Exact* (conservative) when tasks are independent draws from a larger set
  of similar tasks and the gap was fixed beforehand. It covers up to 500 tasks. Above that it isn't
  run, and no tie is reported.
- **Order.** A pair is tied if the tie test passes, even when a real but smaller difference was
  found; otherwise better if the difference test passes; otherwise not settled. The absence of a
  significant difference is never reported as a tie.
- **Several models.** A model is out when some model is better than it. One model left: better.
  Several left, every pair tied: tied. Anything else: not settled.
- **Missing results.** They are rarely missing at random: a judge can fail most on wrong answers. So
  a pair is only better or tied if it stays so for every way to fill the gaps, over all tasks that
  every model was asked. Three cases stand for all of them: every gap against one model, every gap
  against the other, and the one that brings the two closest together. That is enough because the
  paired p-value and each side of the tie test only move one way as the leader wins or loses a task.
  With several pairs, Holm's method gets the worst p-value of every pair at once, which is safe and a
  little strict. *Checked* against every filling in 27,000 invented tests with 2 to 4 models and 1 to 6
  gaps: no result was said that some filling would change. With two models none was held back without
  need, and with three or four about 1% of those said or held back were. A result that is said
  therefore keeps the error rates below, whatever the reason for the gaps.
- **Pairs on different tasks.** With three or more models, a pair doesn't lose a task because a third model has no mark
  for it. The number of pairs in Holm's method stays the same, also for a pair that shares no marked task. A pair is
  only "better" or "tied" if every way to fill the gaps gives that, so it is one of the results that all marks would
  have given, and the error rate over all pairs is at most theirs. *Checked* in 240 invented tests with three and four
  models against a separate implementation: no pair's result was one that some filling changes. In simulation, 1,000
  tests per number, 60 tasks, gap 0.2, 5% allowed. The last model lacks marks:

| Marks that the last model lacks | Wrong "better" | Wrong "tied" | The same without filling the gaps |
| --- | --- | --- | --- |
| 3 in 10, at random | 0.020 | 0.010 | 0.026 and 0.014 |
| 8 in 10 on the harder tasks | 0.014 | 0.015 | 0.024 and 0.016 |
| 8 in 10 of its wrong answers | 0.018 | 0.011 | 0.518 and 0.140 |
| All of them | 0.012 | 0.010 | the same |

  Each number is the largest of five settings: three or four equal models, the last of three or four behind by the gap,
  and the second of three behind by the gap. The last column shows why comparing a pair on its marked tasks is not
  enough by itself.
- **What that costs.** Share of the "better" results on full data that are still said when marks are
  missing at random for every model alike (gap 0.1, 400 to 1,000 tests per number):

| Tasks | Solved | 1% missing | 5% | 10% |
| --- | --- | --- | --- | --- |
| 60 | 85% and 55% | 0.98 | 0.79 | 0.46 |
| 100 | 85% and 65% | 0.95 | 0.64 | 0.25 |
| 100 | 85% and 55% | 1.00 | 0.95 | 0.74 |
| 200 | 85% and 70% | 0.97 | 0.61 | 0.11 |
| 200 | 85% and 65% | 1.00 | 0.88 | 0.38 |

- **Interval.** A 95% percentile bootstrap interval per pair (section 3). *Approximate*, not adjusted
  for the number of pairs, and not used for the decision.
- **Large p-values of the tie test.** Certifying them to nine digits can take over a minute, so a
  p-value more than 0.001 above `alpha` is reported as an upper bound at most 0.001 too high (before
  the Holm adjustment). Decisions are the ones the full calculation makes.
- **More tasks.** *Approximate.* With disagreement `psi = max((only_a + only_b + 1) / (n + 2), gap)`
  and `alpha` divided by the number of pairs, take the larger of the exact McNemar sample size for a
  difference of `gap` (section 19) and `(z_{1-alpha} + z_{0.9})^2 * psi / gap^2` for a tie between
  models that do equally well, both at 80% power, minus the tasks done. The result is rounded up to
  two significant digits. If the plan ends above 500 tasks, a tie can't be confirmed, so only
  finding a difference is planned.
- **A second look.** The error rates below are for one look. Following the advice once, from 20 to
  100 tasks with gaps of 0.1 and 0.2, gave up to about 0.07 for each kind of mistake (60,000 tests
  each). Adding tasks in many small batches raises it further.
- **Error rates, two models.** Computed by adding up the probability of every outcome, with nominal
  `alpha` 0.05. "Disagree" is the share of tasks that exactly one model solves.

| Tasks | Gap | Disagree | "Better" when there is no difference | "Tied" when the difference is the gap |
| --- | --- | --- | --- | --- |
| 20 | 0.2 | 0.2 / 0.3 / 0.5 | 0.005 / 0.013 / 0.023 | 0.012 / 0.009 / 0.000 |
| 40 | 0.2 | 0.2 / 0.3 / 0.5 | 0.019 / 0.024 / 0.030 | 0.029 / 0.038 / 0.022 |
| 60 | 0.1 | 0.2 / 0.3 / 0.5 | 0.024 / 0.029 / 0.031 | 0.018 / 0.001 / 0.000 |

- **Error rates in simulation.** 1,500 invented tests per row, half of the tasks easy (solved 90% of
  the time) and half harder (60%). For three models, a mistake in any pair counts.

| Tasks | Gap | Models | Wrong "better" | Wrong "tied" |
| --- | --- | --- | --- | --- |
| 40 | 0.2 | 2, no difference / one behind by the gap | 0.024 | 0.045 |
| 100 | 0.1 | 2, no difference / one behind by the gap | 0.025 | 0.005 |
| 200 | 0.1 | 2, no difference / one behind by the gap | 0.043 | 0.036 |
| 40 | 0.2 | 3, no difference / one behind by the gap | 0.021 | 0.003 |
| 100 | 0.1 | 3, no difference / one behind by the gap | 0.022 | 0.000 |

- **Check.** `tests/reference/test_verdict_calibration.py` repeats these, apart from the rows with 200
  tasks, with `OPENBENCH_RUN_SLOW=1`.
- **People's marks alone (`--people`).** The same tests on a yes or no for each task and model: solved when
  more than half of the people who count for the task found it solved, not solved when less than half did. A
  person counts for a task only with a result for every model's answer. A task on which people are split evenly
  for any model is left out for all models, unless the splits are mostly about one model (below). An answer that people left open or "unsure" is a gap, as above under
  "Missing results": a result is only said if it holds for every way the open answers could have come out. If
  nobody marked all answers to a task, an answer is open as soon as one person passed over it, which means that
  their marks before and after it are there. Another person's marks for that answer alone don't settle the task. If
  another model's answer to the same task is known, that is used, as far as everyone who marked it settled it and
  most of them agree. A task that some model has no answer to is a gap too, although nobody could mark it. When
  only a part of the tasks was drawn, the same share of these tasks is drawn with it, rounded up. With three models or
  more, people mark the answers that are there, if two models or more gave one. Those are known results for the
  pairs without the gap, and the gap stays open. A split on such an answer always counts as open. Leaving out the
  task for all models, as elsewhere, would hide the gap beside it. Tasks at the end
  of the file that nobody got to are left out. The file is in random order, so that is a random part, as long as
  people go through it from the start. *Checked* against every filling of up to 3 open answers in 24 invented tests
  (`tests/test_people_verdict.py`). If the marking is blind and people slip equally often for every
  model, the difference test keeps its meaning for the tasks that count. 2,000 invented tests per row, with
  equal models, 5% of marks missing and 5% "unsure". These numbers are for leaving the open tasks out, without
  the rule about gaps. That rule only takes results back, so the last column can only get smaller. With so many
  open answers, few results would still be said:

| Tasks | People, and how often they slip | Tasks that count | Wrong "better" |
| --- | --- | --- | --- |
| 40 | 1 (10%) | 81% | 0.026 |
| 40 | 2 (10%, 25%) | 63% | 0.020 |
| 100 | 1 (10%) | 81% | 0.028 |
| 100 | 2 (10%, 25%) | 63% | 0.037 |
| 100 | 2 (10%, 25%), a third (10%) for the split tasks | 97% | 0.031 |
| 100 | 3 (10%, 25%, 10%) | 83% | 0.024 |

  **No rule removes a lean in the marking.** With all splits left out, if people miss 20% of one model's right
  answers and 5% of the other's, two equal models (60% solved, 100 tasks, two people) get a wrong "better" in 17% of
  the tests, and in 14% after a third person who slips in the same way. Counting a split as not solved is much worse, because a
  slip by either person is then enough. So the report counts the split answers of each model. If one model
  has at least 5 and at least twice as many as another, every split answer counts as open, like an answer that people
  left open, and the report says so. This takes back most of the wrong results, not all of them. The report also says
  so when 20% or more of the tasks are split. These limits are rules of thumb. 2,000 invented tests per row, two
  people, 100 tasks, without open answers. "Always open" isn't an option: honest slips alone split so many tasks that
  two people could hardly settle anything.

| Solved | How people slip | "Better", all splits left out | "Better", as it is |
| --- | --- | --- | --- |
| 60% and 60% | Take 1 in 3 of the second model's wrong answers for right, 5% elsewhere | 42%, always the second model | 11% |
| 60% and 60% | Miss 1 in 5 of the second model's right answers, 5% elsewhere | 13%, nearly always the first model | 3% |
| 60% and 60% | 10% for both models | 3% | 3% |
| 85% and 60% | 5% for both models | 96%, always the first model | 90% |
| 85% and 60% | 10% for both models | 90%, always the first model | 88% |

  **11% isn't the ceiling.** It grows with more tasks and the more often people are fooled in the same way: two people who take 1
  in 2 of the wrong answers for right give 15% with 100 tasks, and with 2 in 3 it is 39%. Two people who are fooled by
  the same answer don't split, so no rule can see that, and the sentence below stands beside only a third of those 39%.

  Most of the wrong results that are left come from splits just below the limit. So the report says right under the
  verdict that it rests on leaving out the split tasks, if the winner has at least 5 split answers, at least 1.5
  times as many as another model, and wouldn't win if all splits went against it. 2,000 invented tests per row:

| Solved | How people slip | Tasks | "Better", as it is | Of these, with that sentence |
| --- | --- | --- | --- | --- |
| 60% and 60% | Take 1 in 3 of the second model's wrong answers for right | 100 | 11%, always wrong | 7 of 11 |
| 60% and 60% | The same | 200 | 14%, always wrong | 12 of 14 |
| 60% and 60% | Take 1 in 2 of them for right | 100 | 15%, always wrong | 10 of 15 |
| 85% and 60% | 5% or 10% for both models | 100 | 86% to 90%, right | about 7 of 90 |
| 80% and 65% | 10% for both models | 200 | 81%, right | 3 of 81 |

  **With three models or more, the splits must also be more uneven than chance makes them most of the time.** One of
  several models often has 1.5 times as many split answers as another one by chance alone. So there the sentence stands
  only if splits this uneven would come by chance in at most 30% of cases (chi-square test for equal numbers).
  1,000 to 2,000 invented tests per row, 5% slips elsewhere:

| Solved | How people slip | Tasks, gap | Result | With the sentence, by the limits above alone | With this rule |
| --- | --- | --- | --- | --- | --- |
| Three times 80% | 5% for all models | 200, 15 points | 81% "tied", right | 31% | 17% |
| Four times 80% | The same | 200, 15 points | 58% "tied", right | 48% | 11% |
| Three times 80% | The same | 100, 20 points | 53% "tied", right | 37% | 2% |
| 85%, 60% and 60% | The same | 100, 10 points | 64% "better", right | 16% | 1% |
| 75%, 60% and 60% | Take 1 in 4 of the third model's wrong answers for right | 200, 15 points | 4% "tied", wrong | 91% | 91% |
| 75%, 75% and 60% | The same | 200, 15 points | 8% "tied", wrong | 82% | 81% |
| Three times 60% | Take 1 in 3 of the second model's wrong answers for right | 200, 10 points | 3% "better", wrong | 98% | 98% |
| Three times 60% | The same | 100, 10 points | 1.5% "better", wrong | 87% | 53% |

  With 100 tasks there are too few split answers to tell, so more of the wrong results go without the sentence. They
  are rare there. `tests/reference/test_split_note_calibration.py` repeats most of this with `OPENBENCH_RUN_SLOW=1`.

  **The same sentence stands under a tie**, by the same limits, for the tied model with the most split answers. A
  tie could break either way, but only that model's splits settled against it count. Counting both ways found
  up to 9 more in 100 of the wrong ties, but stood beside up to 8 more in 100 of the right ones. 4,000 invented tests per row.
  A tie is wrong if the models are the gap apart. That should happen in 5% of tests at most:

| Solved | How people slip | Tasks, gap | "Tied", as it is | Of these, with that sentence |
| --- | --- | --- | --- | --- |
| 75% and 60% | Take 1 in 3 of the second model's wrong answers for right, 5% elsewhere | 200, 15 points | 14%, wrong | 9 in 10 |
| 75% and 60% | Take 1 in 4 of them for right, 5% elsewhere | 200, 15 points | 24%, wrong | 8 in 10 |
| 60% and 75% | Miss 12% of the second model's right answers, 5% elsewhere | 200, 15 points | 8%, wrong | 6 in 10 |
| 70% and 60% | Take 1 in 3 of the second model's wrong answers for right, 5% elsewhere | 300, 10 points | 5%, wrong | nearly all |
| 75% and 60% | 5% for both models | 200, 15 points | 5%, wrong | 1 in 7 |
| 80% and 80% | 2% for both models | 200, 10 points | 57%, right | 1 in 6 |
| 80% and 80% | 5% for both models | 200, 15 points | 93%, right | 1 in 7 |
| 80% and 80% | 10% for both models | 200, 15 points | 91%, right | 1 in 14 |
| Three times 80% | 5% for all models | 200, 15 points | 81%, right | 1 in 6 |

  **What open answers cost.** 400 invented tests per row, 60 tasks, one person, without slips. "Before" leaves
  open tasks out:

| Solved | Answers left open | "Better" with all answers marked | Before | With the rule |
| --- | --- | --- | --- | --- |
| 70% and 70% | 40% of the second model's wrong ones | 1.0% | 5.8%, always the second model | 0.5% |
| 85% and 65% | 60% of the second model's wrong ones | 82% | 11% | 0.5% |
| 85% and 65% | 1% of all, at random | 81% | 80% | 75% |
| 85% and 65% | 5% of all, at random | 81% | 75% | 39% |
| 85% and 65% | none, but the last 30% of the file isn't marked yet | 81% | 43% | 43% |

  The tie test is about the solved rates *as marked*. Random slips shrink the difference between two models, so a
  tie as marked can hide a larger real difference. The report says so next to a tie. A smaller
  simulation is in `tests/test_people_verdict.py`.

## 24. Planned early looks (`openbench.stats.sequential`, v0.6.0)

A test can stop before its last task, as long as the looks are planned. `plan_looks` fixes them
before the test starts, and `check_looks` says after each one whether the result is `better`,
`tied`, or not settled yet. [`openbench pick --looks`](pick.md#stop-as-soon-as-it-is-settled) runs such a
test.

```python
from openbench.stats.sequential import check_looks, plan_looks

plan = plan_looks(120, 4, gap=0.1)        # looks after 30, 60, 90 and 120 tasks
result = check_looks(plan, [(7, 2), (15, 3)])  # (only B solved, only A solved), so far
result.outcome, result.winner, result.tasks_used  # ("better", "b", 60)
```

- **Range.** 3 to 5 evenly spaced looks and 40 to 500 tasks. Anything else is refused.
- **Better.** Given how many tasks the two models disagreed on by each look, every disagreement
  of two equal models is a fair coin flip. The chance of having stopped by look j is computed
  exactly from that walk and kept within j/K of alpha. Error that an early look can't use is
  carried to the next.
- **Tied.** The exact tie test of section 8, at levels that add up to alpha. The last look keeps
  nine tenths. A look at which no result could be a tie passes its share on to the last one.
- **Guarantee: exact.** Over all looks together, two equal models are called different at most
  5% of the time, and models at least the gap apart are called tied at most 5% of the time. At
  each look the tie is tested first.
- **Assumptions.** Independent tasks in random order. The number of tasks, the looks and the gap
  are fixed before the first result is seen, and both models have finished the same tasks at
  each look. A file whose easy tasks come first must be shuffled. The tasks weren't chosen by how either
  model did on them. No warning appears if only one of the two had answered them.
- **Missing results** (`openbench.looks`). `check_looks` needs a result for every task. If an answer or a mark is missing, `pick` and
  `verdict` follow every way to fill the gaps through all looks so far, and stop only if each way has
  stopped with the same result. What the missing results really are is one of these ways. So a wrong "better" or "tied"
  can't be said more often than without gaps, whatever made them go missing. The price is that tests with gaps
  stop later or stay open. With too many gaps to try every way, the test stays open.
- **Stopping for another reason.** Ctrl+C, a cost limit or a crash are never a look. The test goes on in the stored order, and
  the next look comes where it was planned.
- **Several models.** Divide alpha by the number of pairs. The error rates then hold for all pairs
  together. The savings below were measured at 5% only.

**What it saves.** Early looks usually save a fifth to a third of the tasks when one model is
clearly better. "Clearly better" means a true difference that one look at all tasks finds 90% of
the time. The figures are the smallest savings over models whose weaker side alone solves 1% to
25% of the tasks (exact for the smaller tests, 40,000 simulated tests per case for the larger):

| Tasks | 3 looks | 4 looks | 5 looks |
| --- | --- | --- | --- |
| 40 | 20.9% | 22.3% | 24.1% |
| 60 | 22.0% | 23.8% | 25.9% |
| 90 | 23.1% | 25.1% | 27.8% |
| 170 | 24.9% | 27.6% | 30.2% |
| 450 | 28.1% | 31.3% | 32.9% |

When the weaker model alone solves at least 1% of the tasks, the smallest value from 40 tasks up
was 20.7%. When it solves nothing that the other one misses, which is common, the saving is lower:
3 looks save about 19% up to about 85 tasks (18.8% at 41) and just under 20% up to about 110, and 4
looks as little as 19.9% (42 tasks). Closer models save less.

**What it costs.**

- The chance to confirm a tie drops by up to 8 percentage points against one look at all tasks (at most 6
  percentage points in the cases with 40 tasks or more). Below about 200 tasks, ties rarely end a test early.
- The chance to find the clearly better model drops by up to 4 percentage points.

**How the range was chosen.** The target, set before the study, was to save at least a fifth
with 2 to 5 looks and 20 to 500 tasks. **It was missed.** With 2 looks the smallest saving was 7%
at 20 tasks and 15% at 50. On 20 or 30 tasks no valid method with 2 looks can reach a fifth. So
the range was cut to 3 to 5 looks and at least 30 tasks, after seeing those results, and
tested on new task counts, gaps and shares of disagreement. All of those held, but a further check
of every small size found 19.9% at 30 and at 32 tasks with 3 looks. The smallest test was
therefore set at 40. That was a second cut, which the plan had ruled out, so read the savings as a
description and not as a target that was passed. The error rates held in every case, in and out of
the range.

**Adding tasks after "not settled".** Testing again at the full 5% gives luck a second chance: with
one extra round, a wrong result came up to about 7% of the time in simulations, and with five
evenly spaced tests a wrong "better" up to 12%. Planned looks are the safe way to do this. They
have to be planned from the start: a test that was already looked at can't be turned into one.

**Known answers.** The guarantee is for answers that nobody has seen. In simulations with equal models that give the
same answers again (60 to 200 tasks, 8,000 to 20,000 tests per case), a wrong "better" came up this often:

| What came before, on the same tasks | Wrong "better" |
| --- | --- |
| Nothing | 3.4% to 4.7% |
| A usual test of the same two models, and this one only if that wasn't settled (either of the two is wrong) | 4.0% to 5.9% |
| A usual comparison of 3 equal models. Then its best and its worst are tested | 8.3% to 9.3% |
| The same with 5 models | 18.3% to 21.1% |
| The same with 10 models | 43.7% to 46.2% |
| The same with 5 models, but only 20% of the tasks were in the comparison | 6.2% to 7.6% |
| The same with 10 models, but only 5% of the tasks were in the comparison | 3.8% to 6.1% |

If the models give new answers instead, choosing the best and the worst does no harm, but every further test does:
with a usual test and then one with looks, one of the two is wrong up to 8.0% of the time.

**Why there is no free number of known tasks.** What matters is how the tasks were chosen, and not only how many they
are. Known tasks that are shared by accident change no error rate. Tasks chosen by their result do. The highest rates
found, if all known tasks speak for the same model:

| Known tasks | Wrong "better", two equal models | Wrong "tied", one model ahead by exactly the gap |
| --- | --- | --- |
| 0 | 5.0% | 4.9% |
| 1 | 5.0% | 8.7% |
| 2 | 5.5% | 16% |
| 3 | 7.8% | 23% |
| 5 | 28% | 45% |

- Wrong "better": 40 to 500 tasks, 3 to 5 looks, any gap, 1 to 500 expected disagreements. The chance is worked out exactly
  for each of up to 4,000 drawn tests per case. With 2 known tasks it is above 5% only if the models disagree on 98% or more of
  the new tasks.
- Wrong "tied": 40 to 500 tasks, 3 or 5 looks, gaps of 0.02 to 0.2, 20,000 tests per case.

Choosing the rival that came closest has the same effect on ties. If one model is better than all others by the gap, and the
closest of 2, 4 or 9 is tested against it on the same tasks with the same answers, a wrong "tied" comes up in 7.6%, 12% and
20% of tests (100 tasks, 4 looks, gap 0.15).

A share of the tasks is no safe limit either: with 500 tasks of which the models disagree on 10, five chosen ones are a third
of all the evidence. So `pick --looks` mentions every known task, with the number (`openbench.look_history`). It
never refuses a test, and the verdict stays the same.

## 25. Worse than the baseline? (`openbench.gate`, v0.6.0)

`openbench suite check` compares each candidate with one baseline. It asks two one-sided questions.

- **Input.** As in section 23: one binary outcome per task and model.
- **Worse.** One-sided exact McNemar test: with `m` tasks that exactly one of the two solved, the
  p-value is `P(X >= only_baseline)` for `X ~ Binomial(m, 1/2)`. *Exact* when the two models are
  interchangeable on every task they disagree on.
- **Not worse by the gap or more** (`no_worse`). The lower half of the exact unconditional score TOST (section 8): the null hypothesis
  is that the candidate's solved rate is lower by the gap or more. *Exact* (conservative) when tasks
  are independent draws from a larger set of similar tasks and the gap was fixed beforehand. It
  covers up to 500 tasks. Above that it isn't run, and a candidate passes only when the one-sided
  McNemar test in the other direction shows that it is better.
- **Several candidates.** Each question is one Holm family over all candidates of the suite, also
  those without answers. The questions are not adjusted for each other: the limit of `alpha` holds
  for wrongly failing and for wrongly passing separately.
- **Order.** Better, or not worse by the gap, passes, even when a real loss smaller than the gap was found;
  otherwise worse; otherwise not settled. The absence of a significant loss never passes.
- **Tasks without a result.** Every answer has to hold however they come out, as in section 23.
  "Better" and "not worse" are tested on the worst case for the candidate, and "worse" on the best.
  So `suite check` can pass with missing marks. It never passes with missing answers. With
  repetitions, a task has no result when a missing mark could change its majority.
- **Agreement with the verdict.** For two models, a tie or a win in section 23 also passes here, and
  a win of the baseline there is "worse" here. The one-sided questions settle more often, so a
  result that is open there can be settled here. The check compares `k` pairs, one for each candidate, and
  the verdict `k (k + 1) / 2`, which adds to it.
- **What the text says then.** The check runs the verdict on the same results. It says "more than luck would
  explain" without a condition only if the verdict finds the same: the pair is "better" there, or tied with
  a two-sided p-value (Holm, worst case of the missing results) at or below `alpha`. Otherwise it says "On
  this one question". `holds_both_ways` and `verdict_result` in the JSON hold this. They change no result
  and no exit code.
- **More tasks.** *Approximate:* `(z_{1-alpha/k} + z_{0.8})^2 * psi / gap^2` tasks for `k` candidates,
  with `psi` as in section 23, for 80% power when the candidate does equally well.
- **Error rates, one candidate.** Computed by adding up the probability of every outcome, with nominal
  `alpha` 0.05. "Disagree" is the share of tasks that exactly one model solves. In these tests an equal
  candidate is called better just as often as worse, so the first column of rates holds for both.

| Tasks | Gap | Disagree | Equal, called worse | Worse by the gap, passes | Equal, passes | Worse by the gap, called worse |
| --- | --- | --- | --- | --- | --- | --- |
| 20 | 0.2 | 0.2 / 0.3 / 0.5 | 0.009 / 0.016 / 0.023 | 0.012 / 0.027 / 0.034 | 0.46 / 0.37 / 0.29 | 0.37 / 0.31 / 0.23 |
| 40 | 0.2 | 0.2 / 0.3 / 0.5 | 0.020 / 0.027 / 0.033 | 0.028 / 0.039 / 0.044 | 0.82 / 0.70 / 0.54 | 0.92 / 0.69 / 0.49 |
| 60 | 0.1 | 0.1 / 0.2 / 0.3 | 0.016 / 0.027 / 0.032 | 0.014 / 0.042 / 0.044 | 0.67 / 0.49 / 0.38 | 0.73 / 0.43 / 0.33 |
| 100 | 0.1 | 0.1 / 0.2 / 0.3 | 0.023 / 0.032 / 0.035 | 0.024 / 0.047 / 0.047 | 0.89 / 0.69 / 0.56 | 0.98 / 0.68 / 0.52 |

- **Error rates, three candidates.** 4,000 invented tests per row, half of the tasks easy (solved 90%
  of the time) and half harder (60%). A mistake about any candidate counts.

| Tasks | Gap | Candidates | Some equal one called worse | Some worse one passes |
| --- | --- | --- | --- | --- |
| 40 | 0.2 | all equal | 0.018 | - |
| 40 | 0.2 | all worse by the gap | - | 0.032 |
| 100 | 0.1 | all equal | 0.027 | - |
| 100 | 0.1 | all worse by the gap | - | 0.034 |
| 100 | 0.1 | one equal, two worse by the gap | 0.029 | 0.035 |

- **Repeated checks.** These rates are for one check. A check at every push gives luck a new chance
  each time.
- **Check.** `tests/reference/test_gate_calibration.py` repeats these with `OPENBENCH_RUN_SLOW=1`.

## 26. The difference in cost per task (`openbench.cost_difference`, v0.6.0)

- **Input.** For each task, the cost of model `b` minus the cost of model `a`. With repetitions, the
  cost of a task is the average over its answers. Tasks without a known cost for both models are left out.
- **Assumption.** The tasks are independent draws from a larger set of similar tasks, and no answer is
  missing.
- **Missing answers.** If any answer of either model failed or has no known cost, in any repetition,
  there is no range. What is missing is seldom missing by chance: long answers time out more often.
  With two models that cost the same, if every answer of one model above its 95% point fails, a
  range calls that model cheaper 15% of the time with 100 tasks and 57% with 300 (1,200 invented
  tests each). About 2% would be right.
- **Range.** *Approximate.* Whole tasks are drawn with replacement, 10,000 times by default. Above
  1,000 tasks there are fewer draws, but never fewer than 1,000 unless you ask for fewer. Each draw
  gives `t = (its mean - the mean) / its standard error`. The range is the wider end, on each
  side, of two bootstrap-t intervals from the same draws: one with the 2.5% and 97.5% points of `t`,
  and one with the 95% point of its absolute value. A few long answers skew the costs, and a
  plain percentile interval is then too narrow: with a few very long answers and 100 tasks it holds
  the true difference 87% of the time.
- **No range** below 80 tasks, if the difference is the same on every task, or if so few tasks differ
  that a draw often misses all of them.
- **Seed.** The draws come from the stream `bootstrap`, `cost_per_task` and the two run IDs in
  alphabetical order. So swapping the models only changes the sign.
- **Several pairs.** Each range is for its pair alone, without an adjustment.
- **Not a test.** It has no p-value and no effect on who is better or tied (sections 23 to 25). Of tied
  models, the report names the cheaper one only if every range between it and another tied model is
  wholly on one side of zero. The same difference on every task counts like such a range from 80
  tasks on. With two models of equal cost and answers of similar length, it then names one by chance
  in about 1 tie out of 20. If one of them has rare, very long answers, it can be more: about 1 in 5
  at 80 tasks in one simulation, and 1 in 50 at 200.
- **How often a 95% range holds the true difference.** 2,000 invented tests for each number, with
  1,000 draws. In all rows but the third, model `b` costs three times as much per token.

| Length of the answers | 80 tasks | 100 tasks | 200 tasks |
| --- | --- | --- | --- |
| Short answers | 96% | 96% | 96% |
| Short and long answers | 95% | 95% | 95% |
| Short and long answers, same cost | 97% | 97% | 96% |
| A few very long answers | 91% | 91% | 92% |
| 1 answer in 20 is 20 times longer | 89% | 90% | 94% |
| 1 answer in 50 is 30 times longer | 83% | 84% | 88% |

- **Why 80.** From there on the range is right 9 times in 10 or more, as long as no rare answer is
  very much longer than the others. With 50 tasks and a few very long answers it was right 88 to 90%
  of the time. The last two rows show what rare, very long answers do. A range can't know about a
  long answer that the test never saw, and that takes several hundred tasks. The report says so
  under every range.
- **After planned early looks** (section 24) the range is computed as if the number of tasks had been
  fixed. It can then be slightly off if cost and quality go together.
- **Check.** `tests/reference/test_cost_difference_calibration.py` repeats the table with
  `OPENBENCH_RUN_CALIBRATION=1`.

## 27. Is model B worth the extra cost? (`openbench.worth`)

Suppose B solves 20 more of 80 tasks than A and costs $0.90 more per task. At $1 per extra
solution the net benefit of B is `1 × 20/80 − 0.90 = −$0.65` per task. At $10 it is +$1.60.
At the second value, an extra $1.60 in B’s mean answer cost per task would erase its
observed advantage. The worth result is `not_settled` at both values. The quality verdict
continues to report which model solved more tasks.

- **Input.** `net_benefit` compares one pair at a fixed sample size. Choose the value `v` of
  one more solved task before seeing the results, in the currency of both models. Use the
  outcomes from `verdict.outcomes_from_arms` and the answer costs from `spend.task_costs` for
  the same task IDs. With repetitions, a strict majority decides whether a task was solved
  and the cost is the mean over its answers. Judge costs are excluded.
- **What is estimated.** For each task take `v × (solved_B − solved_A) − (cost_B − cost_A)`.
  `nmb` is the mean of these paired differences, in money per task. A solution always has
  the same value. Tasks are independent draws from a population of similar tasks. A hard task
  can be both expensive and unlikely to be solved. Drawing the two differences together keeps
  that relationship. At `v = 0` the estimate is the negative of the cost difference.
- **Extra cost that would erase B’s gain.** Holding the observed solve rates and A’s cost fixed,
  an increase of one currency unit per task in B’s mean cost reduces its NMB by one unit.
  `extra_cost_per_task_to_erase_gain` is therefore `max(0, nmb)`. Zero means B is already at
  or below break-even on the observed tasks. This descriptive amount can be reported for small
  samples. It is `null` when a cost is missing, currencies cannot be compared, or missing marks
  leave more than one possible mean.
- **Interval and worth.** For at least 80 tasks, estimate an approximate 95% bootstrap-t
  interval using the draws and seed rule in section 26. The interval applies to one
  prespecified pair and value at a fixed sample size. Across multiple comparisons the
  intervals are unadjusted. The result always reports `decision: "not_settled"`, including
  when the entire interval falls on one side of zero. Rare costs can be absent from the sample,
  as the stress check below shows.
- **Missing costs.** Count and omit tasks without both costs. A failed request or an unknown
  cost in any repetition precludes a range. Different or unknown currencies preclude an
  estimate. The range does not cover uncertainty in prices or estimated token counts.
- **Missing marks.** When `v > 0`, `nmb_bounds` gives the lowest and highest possible sample
  means instead of a single estimate. For up to four missing marks, take the lowest lower end
  and highest upper end over every binary completion. A mean is monotone in a mark, but a
  bootstrap endpoint need not be. If any completion has no range, or more than four marks are
  missing, give no range. This caps the work at 16 ranges. At `v = 0` the marks do not matter.

### Calibration

Each cell uses 4,000 invented comparisons and 1,000 draws per comparison. The true mean is
zero or ±2.5 population standard errors (SE), with ±3.5 SE also tested in the normal case.

- **Normal.** The two models solve the same tasks and the net benefit per task is normal
  with unit variance.
- **Paired.** Half the tasks are hard in expectation. On hard tasks A and B solve 50% and
  60% respectively, on easy tasks both solve 80%, independently given difficulty. Length
  is lognormal with log standard deviation 0.7 and mean 1.5 on hard tasks, 0.5 on easy ones.
  Costs are 0.025 and 0.075 times that length. At a value of 1, the expected gain in quality
  and the expected extra cost are both 0.05.
- **Rare long answers.** As above, with a 1 in 50 chance of multiplying length by 30. Divide
  lengths by 1.58 to preserve the mean. Both models share the same task length. To move the
  true mean away from zero, add a fixed charge to A or B.

For calibration only, consider the rule that calls B worth the cost when both interval
endpoints exceed zero, and calls it too expensive when both endpoints are negative.
The tables measure how this candidate rule would behave. The method reports the interval
and keeps worth unsettled for every sample.

The limits were set before simulation. Coverage must reach 90% in each case, 85% for rare
long answers. At break-even each wrong direction may occur at most 3.5% of the time. For a
normal mean with known SE the chance of a correct decision is `Φ(2.5 − 1.96) ≈ 70.5%` at 2.5 SE
and `Φ(3.5 − 1.96) ≈ 93.8%` at 3.5 SE. The 90% power check therefore applies at ±3.5 SE in the
normal case. The table gives the **lowest coverage** over the shifts in each row. Errors are
at zero. Power is the share of all comparisons decided correctly at the negative / positive
shift. A missing range counts as neither coverage nor a correct decision.

| Case | Tasks | Min coverage | Interval above zero at break-even | Interval below zero at break-even | Power at ±2.5 SE | Power at ±3.5 SE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal | 80 | 94.6% | 2.23% | 2.25% | 68.2% / 68.2% | 92.6% / 93.3% |
| Normal | 200 | 95.0% | 2.48% | 2.48% | 68.2% / 69.4% | 93.1% / 93.3% |
| Paired | 80 | 94.7% | 2.83% | 2.50% | 68.0% / 67.6% | — |
| Paired | 200 | 94.7% | 2.43% | 2.53% | 69.4% / 70.1% | — |
| Rare long answers | 80 | 95.0% | 2.53% | 2.05% | 68.6% / 68.2% | — |
| Rare long answers | 200 | 94.7% | 2.88% | 2.45% | 70.3% / 71.0% | — |

### When only one model has a long tail

An additional stress check **missed the 3.5% target**. Both models always solve the task
and have the same expected cost. Their log costs start with standard deviation 0.7 and
correlation 0.5. Only B has a 1 in 50 chance of costing 30 times as much. Dividing B's costs
by 1.58 keeps the expected costs equal. An interval excluding zero in either direction is a miss. Each row uses 2,000
comparisons with 1,000 draws each.

| Tasks | Interval entirely above zero | Interval entirely below zero |
| --- | ---: | ---: |
| 80 | 525 (26.25%) | 0 (0.00%) |
| 200 | 228 (11.40%) | 0 (0.00%) |
| 500 | 89 (4.45%) | 3 (0.15%) |

At 80 tasks the chance of seeing no such answer is `0.98^80`, about one in five.
Resampling those tasks cannot put the missing cost back. With 10,000 draws on the same
80-task samples, the interval still fell entirely above zero in 528 of 2,000 (26.40%)
comparisons. Increasing the number of draws cannot recover costly tasks absent from the
observations. This is why the interval is descriptive and worth stays unsettled.

To reproduce both tables, run
`OPENBENCH_RUN_CALIBRATION=1 pytest tests/reference/test_worth_calibration.py`.
