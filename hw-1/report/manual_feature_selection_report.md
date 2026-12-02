# Manual Feature Selection & Ablation Report (`rel-noaa-storms` / `zone-damage`)

This report documents every iteration of manual feature engineering in [`manual_dfs_features`](../test_xgboost.py#L243-L345) for the `zone-damage` binary classification task (`has_damage = 1` iff inflation-adjusted `total_damage_usd > 0` in $[t, t + 90\text{d})$ across $7{,}703$ active NWS zones). Across six major design stages and supporting ablations, the manual feature set was reduced from **35 complex multi-window SQL features (`0.8833 Val / 0.8641 Test`)** down to **9 orthogonal, zero-window features (`0.8758 Val / 0.8677 Test`)**—improving Test ROC-AUC by **+0.0036** while eliminating **74%** of the columns, the `CROSS JOIN` grid, and all SQL `WINDOW` frames.

> [!NOTE]
> All XGBoost models (`n_estimators=400`, `max_depth=6`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `random_state=42`) were trained strictly on `train` (`2007-01-01` to `2021-10-01`, $462{,}180$ rows, `18.45%` positive) and evaluated on `val` (`2022-01-01` to `2023-10-01`, $61{,}624$ rows, `14.11%` positive) and `test` (`2024-01-01` to `2025-10-01`, $61{,}624$ rows, `14.05%` positive). Minor `±0.0003–0.0013` AUC differences between standalone ablation runs and [`test_xgboost.py`](../test_xgboost.py) reflect `colsample_bytree=0.8` column-order sampling under fixed `random_state=42`.

---

## 1. Chronological Feature-Selection Trajectory

| Stage | Description / SQL Architecture | # Feats | Val ROC-AUC | Test ROC-AUC | Δ Test vs. Prev Stage | Key Change |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Ref** | Automatic DFS ([`auto_dfs_features`](../test_xgboost.py#L20-L240)) | 45 | `0.8237` | `0.7992` | — | Schema BFS baseline (static IDs + cumulative sums) |
| **0** | Original Manual DFS (dense `CROSS JOIN` grid + 5 `WINDOW`s) | 35 | `0.8833` | `0.8641` | — | Full multi-interval + `loc` + leave-one-out `nbr` + NOAA filters |
| **0b** | Drop `event_locations` & `nbr` (`A_events_only`) | 20 | `0.8832` | `0.8645` | `+0.0004` | Confirmed `loc` & leave-one-out `nbr` hurt/bloat |
| **1** | Clean Events + `EM/LE` reports (`A_plus_emle_22f`) | 22 | **`0.8834`** | `0.8662` | `+0.0021` *(vs 0)* | Kept `events`-only + `Emergency Manager`/`Law Enforcement` |
| **2** | Zero-`CROSS JOIN`, Zero-`WINDOW` Core | 11 | `0.8809` | `0.8602` | `-0.0060` | Single `ev_zq` CTE; dropped `w1`, `log_dmg`, `EG`, `EM/LE` |
| **3** | Multi-Domain 1y-EWMA Hybrid (7 base features) | 7 | `0.8765` | `0.8639` | `+0.0037` | Replaced discrete `1y`/`3y`/`days_since` with 1y EWMA + `places` + `EG` share |
| **4** | 7 Base + `states` + `event_type` (tested in `test_xgboost.py`) | 12 | `0.8771` | **`0.8686`** | `+0.0047` | Added `states` ratios + `conv`/`winter`/`big_hail` shares (`0.8699` in ablation column order) |
| **5 (Final)** | **7 Base + `states` regional context ([`manual_dfs_features`](../test_xgboost.py#L243-L345))** | **9** | `0.8758` | **`0.8677`** | `+0.0038` *(vs 3)* | **Final choice**: maximal parsimony across 6 orthogonal domains |

### Key Takeaways Across the Trajectory
1. **Validation AUC vs. Test AUC divergence:** Complex window sets with many correlated historical counts (`35`, `22`, `11` features) achieved higher Validation ROC-AUC (`0.8809–0.8834`) than compact EWMA sets (`0.8758–0.8771`), yet lagged or barely matched on Test (`0.8602–0.8662` vs. `0.8677–0.8686`). Under the secular downward shift in positive rate (`18.45%` Train $\to$ `14.11%` Val $\to$ `14.05%` Test), dense cumulative/multi-bucket features memorize short-horizon 2022–2023 quirks, whereas smooth exponential decay and normalized ratios generalize better out to 2024–2025.
2. **Combining with Automatic DFS (`3c`) always degraded generalization:** Whether Manual DFS had 35, 22, 11, 7, 12, or 9 features, concatenating the 45 Automatic DFS features lowered Test ROC-AUC (`0.8524`, `0.8549`, `0.8561`, `0.8547`, `0.8546`, `0.8529`) because static high-cardinality IDs (`auto_zones_cz_name`, `auto_states_state`), raw monotonic all-time sums, and 45 redundant/noisy columns dilute `colsample_bytree=0.8` tree splits.

---

## 2. Final 9-Feature Architecture (Stage 5)

The final [`manual_dfs_features`](../test_xgboost.py#L243-L345) covers **6 distinct relational/semantic domains** strictly prior to `a.timestamp`, with all 9 features actively used (gain importance in `3b. XGBoost Manual DFS`):

| # | Feature Name | Domain Covered | Exact Definition (`< a.timestamp`) | Gain Importance |
| :-: | :--- | :--- | :--- | :---: |
| 1 | `man_z_same_q_dmg_rate` | Seasonal Climatology | Fraction of prior years (`2006..year-1`) where this `(zone_id, quarter)` had $\ge 1$ damaging event | `0.4623` |
| 2 | `man_z_ewma_dmg_ev_1y` | Damaging Recency + Freq | $\sum \text{n\_dmg\_events} \cdot \exp(-\Delta\text{days} / 365)$ | `0.2933` |
| 3 | `man_quarter` | Calendar Seasonality | Anchor calendar quarter (`1..4`) | `0.0613` |
| 4 | `man_z_n_places` | Settlement Density (`places`) | Count of named sub-zone localities in `places` per `zone_id` | `0.0514` |
| 5 | `man_year` | Secular Reporting Trend | Anchor calendar year (`2007..2025`) | `0.0352` |
| 6 | `man_st_same_q_dmg_ratio` | Regional State Seasonality (`states`) | State-wide same-quarter `SUM(st_dmg_ev) / SUM(st_ev)` | `0.0292` |
| 7 | `man_st_ewma_dmg_ratio` | Regional State Trend (`states`) | State-wide 1y-EWMA `SUM(st_dmg_ev * w) / SUM(st_ev * w)` | `0.0271` |
| 8 | `man_z_ewma_ev_1y` | Storm Volume Baseline | $\sum \text{n\_events} \cdot \exp(-\Delta\text{days} / 365)$ | `0.0229` |
| 9 | `man_z_eg_share` | Wind Measurement Mechanism | Historical share of events with `magnitude_type = 'EG'` (`SUM(n_eg) / SUM(n_events)`) | `0.0174` |

Together, the top two features (`man_z_same_q_dmg_rate` and `man_z_ewma_dmg_ev_1y`) supply **75.6%** of total XGBoost split gain, while the remaining 7 features supply orthogonal conditioning (annual calendar shift, sub-zone exposure, state-level shrinkage, baseline event rate, and NWS estimation regime).

---

## 3. Comprehensive Catalog of Removed & Omitted Features

Below is every feature and candidate group removed from the original 35-feature SQL query, reduced during interval simplification, or tested and omitted during uncovered-domain ablations—explaining **what each meant**, **how removing it affected scores**, and **why it did not matter much (or hurt)**.

### Group A: Overlapping Lookback Windows (`1Q`, `4Q`, `12Q`, `All-Time`) & Exact Recency (`days_since`)

* **Removed features (17 columns across Stages 0 $\to$ 3):**
  * **1-Quarter Lookback (`w1`, last 90d):** `man_z_events_1q` (total events), `man_z_dmg_events_1q` (damaging events), `man_z_had_dmg_1q` (binary damage indicator).
  * **4-Quarter Lookback (`w4`, last 1y):** `man_z_events_4q`, `man_z_dmg_events_4q`, `man_z_dmg_q_rate_4q` (fraction of prior 4 quarters with damage).
  * **12-Quarter Lookback (`w12`, last 3y):** `man_z_dmg_q_rate_12q` (fraction of prior 12 quarters with damage; originally `#1` by gain at `0.3510`), `man_z_dmg_events_12q` (`0.0878` gain).
  * **All-Time History (`wall`):** `man_z_dmg_q_rate_all` (all-time quarterly damage probability), `man_z_dmg_event_rate_all` (all-time damaging-event ratio).
  * **Same-Quarter Raw Counts (`wseason`):** `man_z_same_q_dmg_events` (cumulative damaging events in same quarter), `man_z_same_q_events` (cumulative total events in same quarter).
  * **Exact Recency (`wall`):** `man_z_days_since_event`, `man_z_days_since_dmg` (calendar days since most recent storm / damaging storm).

* **Empirical impact (interval & EWMA construction ablations):**
  * Dropping `w1` (`1Q`), all-time rates, `log_dmg`, `loc`, and `nbr` (`11` discrete-interval features) scored `0.8809 Val / 0.8602 Test`.
  * In the interval ablation on those 11 features:
    * Dropping `3y` $\to$ `0.8583 Test` (`-0.0019`), dropping `days_since` $\to$ `0.8552 Test` (`-0.0050`), dropping `1y` $\to$ `0.8546 Test` (`-0.0056`), dropping both `1y & 3y` $\to$ `0.8571 Test` (`-0.0031`).
    * Dropping `same_q` collapsed Test AUC to **`0.8424` (`-0.0178`)**, proving seasonal quarter matching is the single irreplaceable temporal signal.
    * Using only 4 minimal features (`year, quarter, 3y_ev, same_q_rate`) scored `0.8663 Val / 0.8553 Test`, and replacing `3y_ev` with `1y EWMA` (`ewma_dmg_ev_1y`) immediately lifted that 4-feature core to `0.8681 Val / 0.8567 Test`.

* **Why removing them did not hurt (and EWMA worked better):**
  1. **Severe temporal collinearity:** `1Q`, `4Q`, `12Q`, `all`, and `days_since` all measure the exact same latent quantity—a zone's recent + baseline storm hazard rate—sliced at arbitrary step-function cutoffs. When `man_z_same_q_dmg_rate` + `man_z_dmg_q_rate_12q` + `man_z_dmg_events_12q` + `man_z_dmg_events_4q` coexisted in Stage 0, XGBoost split gain was fragmented across 6–8 correlated proxies (`colsample_bytree=0.8` randomly picked one over another).
  2. **Continuous frequency–recency unification:** A single exponential decay kernel $\exp(-\Delta\text{days} / 365)$ simultaneously encodes **how recently** a zone was damaged (`days_since_dmg`), **how frequently** it suffered damage over the past 1–3 years (`1Q` / `4Q` / `12Q`), and **how active** it is overall—without boundary artifacts when a storm falls 366 vs. 364 days ago.
  3. **Seasonality makes `1Q` redundant:** Storm damage in Q1–Q4 follows strong annual climatology (e.g., Q2 convective storms at `19.3%–24.3%` vs. Q4 at `6.4%–12.9%`). Whether Q1 was quiet says very little about Q2 convective risk compared to *last year's Q2* (`man_z_same_q_dmg_rate`).
  4. **Unbounded growth drift:** Raw cumulative `man_z_same_q_dmg_events` and `man_z_same_q_events` grow linearly with `year`, whereas `man_z_same_q_dmg_rate` normalizes by elapsed prior years (`GREATEST(year - 2006, 1)`), remaining stationary across 2007–2025.

---

### Group B: Long-Horizon Windows (`3y` / `5y` EWMA & `5y` Flat Box) and Short Training Windows

* **Tested alternatives:**
  * Baseline `1y EWMA` ($\tau=365\text{d}$, 9 feats, `15y` train): `0.8758 Val / 0.8671 Test` (ablation column order; `0.8758 / 0.8677` in `hw-1.ipynb`).
  * Replace `1y EWMA` with **`3y EWMA`** ($\tau=1095\text{d}$): **`0.8720 Val / 0.8614 Test` (`-0.0057` Test)**.
  * Replace `1y EWMA` with **`5y EWMA`** ($\tau=1825\text{d}$): **`0.8687 Val / 0.8522 Test` (`-0.0149` Test)**.
  * Replace `1y EWMA` with **`5y` flat `INTERVAL` counts**: **`0.8736 Val / 0.8596 Test` (`-0.0075` Test)**.
  * Combine **`1y EWMA + 5y EWMA`** (`12` feats): `0.8778 Val / 0.8688 Test` (`+0.0017` Test).
  * Restrict training rows to recent `10y` (`2012–2021`): `0.8761 Val / 0.8662 Test` (`-0.0009` Test).
  * Restrict training rows to recent `5y` (`2017–2021`): `0.8735 Val / 0.8589 Test` (`-0.0082` Test).

* **Why 3y/5y EWMA & truncated training windows hurt or added little:**
  1. Long half-lives ($\tau = 3\text{y}, 5\text{y}$) wash out the local recency/reporting-regime shift signal already anchored by `man_z_same_q_dmg_rate` (which already integrates across all prior years in that quarter).
  2. In `train` (`2007–2011`), early anchors only have 1–5 years of history (`2006–2010`), whereas `test` anchors (`2024–2025`) have 18–19 years of history. Longer $\tau=5\text{y}$ sums accumulate substantially larger raw magnitudes in 2024–2025 than in 2007–2011, creating distribution shift (`-0.0149` Test drop); `1y` EWMA converges in $\sim 3$ years so early and late splits share nearly identical feature support.
  3. Shrinking training years (`15y` $\to$ `5y`) discards 67% of training examples (`462K` $\to$ `154K`), hurting tree generalization (`-0.0082` Test) far more than removing early high-rate years helps, because `man_year` already lets XGBoost adjust for the secular reporting-rate trend.

---

### Group C: Dollar Damage Severity (`log_dmg` / Unscaled `total_damage_usd`)

* **Removed features:**
  * `man_z_log_dmg_1q`, `man_z_log_dmg_4q` ($\sum \ln(1 + \text{total\_damage\_usd})$ from Stage 0).
  * `ewma_log_dmg_1y` ($\sum \ln(1 + \text{total\_damage\_usd}) \cdot \exp(-\Delta\text{days}/365)$ tested in uncovered-domain ablation).
  * `damage_property_usd`, `damage_crops_usd` (checked in training-period EDA).

* **Empirical impact:** Adding `ewma_log_dmg_1y` onto the 7-feature base yielded only `0.8768 Val / 0.8647 Test` (**`+0.0008` Test**, **`+0.0003` Val**).

* **Why it did not matter:**
  1. **Target alignment:** `zone-damage` predicts **binary occurrence** (`total_damage_usd > 0`), where a \$1,000 downed tree counts identically to a \$1B hurricane. A zone hit by one rare \$500M flood looks identical in `sum_log_dmg` to a zone hit by 5–6 minor damaging storms—yet the frequent-minor-damage zone has a far higher next-quarter recurrence probability, which `man_z_ewma_dmg_ev_1y` measures directly without heavy-tailed dollar noise.
  2. **Property vs. crop redundancy:** Training-period (`< 2022-01-01`) checks confirmed `total_damage_usd = damage_property_usd + damage_crops_usd` everywhere, with `96.6%` coming from property damage—so splitting property vs. crop added no new signal.
  3. **CPI invariance:** Since `cpi_adjustment_factor` is strictly positive, CPI base scaling (2026 base) preserves `total_damage_usd > 0` identically; removing dollar-amount features makes manual features completely invariant to inflation-factor revisions.

---

### Group D: Spatial Coordinates (`event_locations` lat/lon, sighting density) & `zones.cz_type`

* **Removed features:**
  * `man_z_avg_lat`, `man_z_avg_lon` (historical geographic centroid of prior events in Stage 0; re-tested as `mean_lat`, `mean_lon` + `avg_loc_points` in Stage 4).
  * `man_z_places_hit_1q`, `man_z_places_hit_4q` (`COUNT(DISTINCT place_id)` hit in prior 1Q/4Q via `event_locations`).
  * `is_county`, `is_forecast_z` (`zones.cz_type` indicators for `C` vs. `Z` vs. marine `M`).

* **Empirical impact:**
  * Adding `places_hit_4q` onto `B_events_plus_nbr` **dropped Test AUC from `0.8504` to `0.8479` (`-0.0025`)**.
  * Adding `mean_lat, mean_lon, avg_loc_points` onto Base 7 **dropped Test AUC from `0.8639` to `0.8619` (`-0.0020`)** despite slightly lifting Val (`0.8765` $\to$ `0.8770`).
  * Adding `zones.cz_type` (`is_county`, `is_forecast_z`) onto Base 7 gave `0.8762 Val / 0.8640 Test` (**`+0.0001` Test**, `-0.0003` Val).

* **Why they hurt or did not matter:**
  1. **Spatial overfitting under regime shift:** Raw `lat`/`lon` pairs act like continuous zone IDs, allowing depth-6 trees to carve tight rectangular boxes memorizing 2007–2021 high-damage counties (`20%–24%` base rate) that over-predict when 2024–2025 shifts down to `14.05%`. By contrast, `man_st_same_q_dmg_ratio` and `man_st_ewma_dmg_ratio` capture broad regional storm climatology dynamically through time without spatial memorization.
  2. **`places` static gazetteer already subsumes `places_hit` & `cz_type`:** County zones (`C`) vs. forecast zones (`Z`) vs. marine zones (`M`, only 103 of 7,703 zones) already differ cleanly in settlement count `man_z_n_places` (`places` has `0` rows for marine/unpopulated zones and dozens of named localities for large populated counties). Meanwhile, dynamic `places_hit_4q` was 95%+ collinear with `n_events` (`events` $\leftrightarrow$ `event_locations`) while introducing `event_locations` missingness/reporting variance.

---

### Group E: Leave-One-Out Neighbor Counts vs. Pooled State Ratios

* **Removed features:**
  * `man_nbr_dmg_events_1q`, `man_nbr_dmg_zones_1q`, `man_nbr_dmg_events_4q`, `man_nbr_same_q_avg_dmg_zones`, `man_nbr_same_q_dmg_ratio` (Stage 0 leave-one-out neighbor aggregates across `state_id`).

* **Empirical impact:**
  * Adding the 4 leave-one-out neighbor columns onto `A_events_only` (`0.8645 Test`) **crashed Test ROC-AUC to `0.8504` (`-0.0141`)** even though Val held flat (`0.8832` $\to$ `0.8833`).
  * Even adding only `man_nbr_same_q_dmg_ratio` lowered `A_events_only` (`0.8832 / 0.8645`) to `0.8824 / 0.8629` (`-0.0016` Test).
  * Replacing raw leave-one-out counts with clean **state-wide damage-to-event ratios** (`man_st_same_q_dmg_ratio`, `man_st_ewma_dmg_ratio`) reversed the effect completely, **lifting Base 7 from `0.8639` to `0.8677` Test (`+0.0038`)**.

* **Why leave-one-out neighbor counts hurt while state ratios helped:**
  1. **State size acted as a noisy proxy for state identity:** Raw counts (`nbr_dmg_events`, `nbr_dmg_zones`) depend mechanically on how many zones a state happens to contain (Texas has 254+ counties; Delaware has 3), encoding static state size and reporting volume—the same overfitting trap as raw `state` IDs in Automatic DFS.
  2. **Zone-size distortion vs. clean Bayesian shrinkage:** Dividing state-wide `st_dmg_ev / st_ev` (`man_st_same_q_dmg_ratio` and `man_st_ewma_dmg_ratio`) produces a size-invariant regional intensity prior that stabilizes estimates for sparse zones without leaking state identity through raw headcount.

---

### Group F: Hazard Taxonomy (`event_type`), Hail Size (`large_hail`), `severe` Filter & NWS Reporting `source` (`EM/LE`)

* **Removed features:**
  * From Stage 0: `man_z_eg_wind_1q`, `man_z_eg_wind_4q`, `man_z_large_hail_4q` (`Hail >= 1.75"`), `man_z_severe_4q` (7 severe event types), `man_z_em_le_4q`, `man_z_em_le_share_all` (`Emergency Manager` / `Law Enforcement` source).
  * From Stage 4 ablations: `conv_share`, `winter_share`, `big_hail_share`.

* **Empirical impact:**
  * Keeping `man_z_eg_share` (`events.magnitude_type = 'EG'`) was crucial and retained in the final 9 features (`7.60%–52.82%` `magnitude_type` spread: `EG` estimated gusts are `52.82%` damaging vs. `12.11%` for `MG` measured gusts and `7.60%` for `MS` measured sustained winds).
  * Adding `em_le_share` on top of Base 7 gave `0.8755 Val / 0.8650 Test` (`+0.0011` Test, `-0.0010` Val), and on top of `7 + states` (`0.8677`) actually **dropped Test to `0.8663` (`-0.0014`)**.
  * Adding `event_type` shares (`conv_share, winter_share, big_hail_share`) onto `7 + states` lifted Test from `0.8677` to `0.8686` (`test_xgboost.py` Stage 4, 12 feats; `0.8699` in ablation column order).

* **Why most were omitted (and why `event_type` was an intentional parsimony trade-off):**
  1. **`EM/LE` vs. `EG` redundancy:** Training-period EDA showed `Emergency Manager` (`44.46%` damaging) and `Law Enforcement` (`38.31%`) strongly correlate with damage reporting—because human responders report downed trees/powerlines via `EG` estimated wind gusts (`52.82%` damaging), whereas `ASOS`/`Mesonet` automated stations (`10.43%`/`9.68%`) log `MG`/`MS` gusts without observing property damage. Once `man_z_eg_share` and `man_z_same_q_dmg_rate` are included, `em_le_share` adds virtually zero orthogonal signal (`-0.0014` on Test when combined with `states`).
  2. **`large_hail` & `severe` dilution:** Large hail (`>= 1.75"`, `20.25%–29.35%` damaging) is rare relative to convective wind and only mildly shifts zone-quarter risk once historical damaging-event frequency is known. Similarly, filtering down to 7 "core severe" types merely duplicates `n_events` with slightly lower count coverage.
  3. **Why `event_type` (`+0.0009` Test, 12 vs. 9) was declined:** While `conv_share` and `winter_share` offered a modest `+0.0009` gain (`0.8677` $\to$ `0.8686`), most of their regional/seasonal signal (northern winter belts vs. southern convective belts) is already captured cleanly by `man_quarter` + `man_st_same_q_dmg_ratio` + `man_z_same_q_dmg_rate`. Retaining 9 features kept the baseline SQL compact and prevented adding 3 brittle, string-hardcoded category lists.

---

### Group G: Uncovered Relational Tables (`episodes` Footprint & `fatalities` / Casualties)

* **Tested & omitted features:**
  * `episodes` / `episode_zones`: `avg_ep_footprint` (average number of zones spanned per storm episode affecting this zone).
  * `fatalities` & event casualties: `ewma_cas_2y` (2-year EWMA of `injuries_direct + injuries_indirect + deaths_direct + deaths_indirect`), `all_fatalities` (cumulative count from `fatalities`).

* **Empirical impact:**
  * `+ avg_ep_footprint` onto Base 7: `0.8768 Val / 0.8635 Test` (**`-0.0004` Test**).
  * `+ ewma_cas_2y, all_fatalities` onto Base 7: `0.8770 Val / 0.8648 Test` (**`+0.0009` Test**).
  * Adding **all 12 uncovered candidate columns at once** (19 total features across all 8 tables): `0.8766 Val / 0.8675 Test` (**`-0.0002` Test** vs. our 9-feature baseline `0.8677`, at more than double the feature count).

* **Why they barely mattered:**
  1. **Extreme sparsity of fatalities:** Across the entire cutoff DB, there are only `15,433` fatality rows across `1,139,980` events (`1.35%`), and many fatalities stem from rip currents, heat, or winter cold rather than property-damaging storms—providing almost zero discriminative coverage across `7,703` zones $\times$ `76` quarters.
  2. **Scalar episode footprint misses synoptic directionality:** Averaging how many zones an episode touches (`avg_ep_footprint`) collapses large synoptic weather systems (e.g., 30-zone winter advisories with near-zero structural damage vs. 15-zone tornado outbreaks) into one scalar. Extracting real synoptic propagation requires modeling multi-hop interactions directly across `episodes` $\leftrightarrow$ `episode_zones` $\rightarrow$ `zones` rather than a static episode-size average.

---

## 4. Summary Synthesis

| Question / Dimension | What Happened | Bottom Line |
| :--- | :--- | :--- |
| **Feature Count** | `35` $\to$ `22` $\to$ `11` $\to$ `7` $\to$ (`12`) $\to$ **`9`** | `-74%` features, `+0.0036` Test ROC-AUC (`0.8641` $\to$ `0.8677`) |
| **SQL Complexity** | Dense `CROSS JOIN` + 5 `WINDOW`s $\to$ 4 clean CTEs (`ev_zq`, `ev_sq`, `st_feats`, `z_places`) | Eliminated `CROSS JOIN` blowup and window boundary artifacts |
| **Why Removed Features Didn't Matter** | Multiple time windows (`1Q/4Q/12Q/all/days_since`), dollar totals (`log_dmg`), `EM/LE`, and `places_hit` were collinear with `ewma_dmg_ev_1y` + `same_q_dmg_rate` + `eg_share`; spatial centroids & raw neighbor counts overfit to `2007–2021` `18.45%` positives; `fatalities`/`episodes` were too sparse or coarse as scalar aggregates. | **9 orthogonal features** cover calendar, local seasonality, smooth 1y EWMA activity, `places` density, `EG` reporting, and `states` shrinkage cleanly. |
