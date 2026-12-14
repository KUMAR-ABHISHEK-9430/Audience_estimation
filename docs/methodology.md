# Methodology: cross-platform audience estimation

This note explains how the project estimates weekly reach per show and demographic group from
two imperfect sources, and how well each method does. All numbers come from the 1% sample
(`--scale 0.01`, seed 42) run in this repository on AWS: Glue and Fargate, orchestrated by Step
Functions. Where a number comes from a local run, the text says so.

## 1. The problem

An advertiser buying "women 25-34 in the South" wants to know how many of them saw a show
last week, whether they watched on a TV set, a laptop or a phone. Two sources are available,
and neither is enough on its own:

- **A panel**: a few hundred recruited people whose demographics are known and whose viewing is
  metered. Demographics are right, but the panel is small, not representative, and has missing
  days.
- **A digital feed**: every viewing session from every device, with a hashed IP address and no
  demographics. Counts are complete, but who is behind each device is unknown, and one person
  owns several devices.

The pipeline combines them: it repairs and weights the panel, learns demographics for digital
devices from the panel's own devices, merges devices into people, and estimates reach three
ways (panel, digital, hybrid). Because the data is synthetic, the true reach is known and
every method is scored against it.

## 2. Data generation

**Population.** 20,000 synthetic people (2,000,000 at full size), drawn with weights from
respondents to the American Time Use Survey (ATUS, 2003-2024 Activity Summary and ATUS-CPS
files). Each person keeps a respondent's age, gender, census region, metro status and daily TV
minutes, so the joint distribution of demographics and TV habit is real rather than invented.
Age is grouped into six bands (15-24 to 65+), giving 6 x 2 x 4 = 48 demographic cells.

**Devices.** Each person owns one to four devices (TV, tablet, laptop, phone): 46,103 devices
in the 1% sample.

**Shows and viewing.** 50 shows over 26 weeks from 2024-01-01. Each show has a target age,
an age width, a gender skew, an optional regional boost, a popularity level, a trend and a
seasonal cycle. A person's chance of watching a show in a week is a logistic function of these
plus the person's own TV minutes. Viewing becomes sessions on the person's devices, with
younger-skewing shows watched more on streaming devices. The sessions form the digital feed
(`viewing_events`, 3.0 million rows at 1%), and the true weekly reach per show and cell is
counted at the same time (`truth/truth_reach`).

**Network signal.** Every person has a home IP, and 3% share one with another person. A
session happens at home or on a pool of public IPs. The chance of being at home depends on the
device: 0.95 for a TV, 0.85 for a tablet, 0.75 for a laptop, 0.40 for a phone. IPs are hashed
before they reach the feed.

**Panel.** People join with probability proportional to `exp(0.03 * (age - 45))`, multiplied by
1.8 for metro residents. This over-recruits older and metro people, as real meter panels often
do. At 1% the panel has 207 people and 434 devices. The selection probabilities go to `truth/`
only: the analyst does not know them.

**Missing days.** For each panel person and day, 10% of days are dropped under three separate
mechanisms:
- **MCAR:** every day has the same chance of being dropped.
- **MAR:** younger people drop more days; age is observed.
- **MNAR:** heavy-viewing days drop more; the viewing itself is not observed.

**Census.** Margins for age group, gender and region are computed from the population.

**Truth isolation.** Everything under `truth/` is written once by the generator and then read
only by `audience.evaluate`. A unit test checks the source code for this. On AWS, IAM enforces
it: the Glue role and the estimate/forecast task role have an explicit deny on `truth/`.

## 3. Methods

### 3.1 Imputation of missing panel days

There are four methods: column mean, KNN (10 neighbours), MICE (scikit-learn
`IterativeImputer`, 5 draws averaged) and LightGBM. Each method fills the person x show x day
matrix. To score them, 10% of reported values are hidden and compared with the imputed values.

| Mechanism | Mean MAE | KNN MAE | MICE MAE | LightGBM MAE |
|---|---|---|---|---|
| MCAR | 0.885 | 0.880 | 1.348 | 0.880 |
| MAR | 0.877 | 0.869 | 1.340 | 0.871 |
| MNAR | 0.786 | 0.782 | 1.233 | 0.783 |

These are minutes per person-show-day, from the 1% run. Most person-show-days are zero, so
the MAE is small for every method. MICE is clearly the worst: it shows a positive bias of
about 0.5 minutes, while the other methods stay below 0.03.

An imputed value is an *expected* number of minutes, not an observation. For reach it is turned into
a probability of having watched: `p = expected minutes / typical minutes on a watched day`. The
week's reach probability is then `1 - prod(1 - p_day)`. Treating imputed minutes as real viewing
counted too many viewers. The first version did this, and its panel total error was 1.06 to 3.8
times the truth. With probabilities it is 0.27 to 0.48.

### 3.2 Weighting (raking)

Raking (iterative proportional fitting, written in NumPy in `weight/raking.py`) adjusts the
panel's weights until the weighted counts match the census on age group, gender and region.
Weights are then trimmed to between 0.2 and 5 times the mean, and the raking is repeated. On the
1% panel:
- raking converges in 8 iterations, with a largest margin error of 3e-7;
- weights range from 40 to 313, and the largest weight is 3.2 times the mean;
- the design effect is 1.32, so the 207 people are worth about 157 in effective sample size.

### 3.3 Fusion: demographics for digital devices

Only the panel's 434 devices have known owners. For every device, Spark builds behaviour
features from the feed:
- the share of its viewing on each of the 50 shows;
- its share of viewing by time of day (morning, afternoon, evening, night) and on weekends;
- streaming share, number of sessions, total and mean session minutes, active days;
- number of IPs and the share of sessions on its top IP;
- device type. Two models learn age group, gender and region from the panel devices:

- **Nearest neighbours.** Features are standardised and reduced with PCA (20 components,
  which explain 50% of the variance). Each device then takes a distance-weighted vote of its
  15 closest panel devices.

  The variance target is 90%, but the 20-component cap binds first. Tests at caps of 10, 20, 40 and no cap showed that more
  components do not help: age accuracy goes 0.426, 0.412, 0.385, 0.387. With 434 labelled
  devices, extra dimensions add noise to the distance.
- **LightGBM.** A grid search over leaves, learning rate, trees and minimum child size, with
  5-fold cross-validation. The folds are grouped by panel person, so one person's devices never
  fall on both sides of a split. The model trains with the raking weights and is explained with TreeSHAP.

**Device merge.** A device links to a hashed IP if it has at least 3 sessions there and at
least 20% of its sessions are there. IPs with more than 8 devices are treated as public and
dropped. Connected components of the device-IP graph become persons. Each merged person gets
a consensus of its devices' predictions: the sum of the log-probabilities, normalised.

Results on non-panel devices against the truth, from the AWS run:

| | Age group | Gender | Region |
|---|---|---|---|
| Majority class | 0.198 | 0.512 | 0.373 |
| Nearest neighbours, after merge | 0.443 | 0.754 | 0.418 |
| LightGBM, after merge | 0.431 | 0.826 | 0.485 |

Merging helps every target, because a person's TV and laptop together say more than either
device alone. The merge itself matches the true persons well:
- 19,912 merged persons against 20,000 true ones;
- pairwise precision 0.932 and recall 0.971;
- adjusted Rand index 0.951.

### 3.4 Reach estimation

Each estimator gives reach per show, week and cell (50 x 26 x 48 = 62,400 values), with 95%
intervals.

- **Panel** (12 combinations: 3 missing-data mechanisms x 4 imputations). The estimate is the
  weighted sum of reach probabilities. Intervals come from a percentile bootstrap with 100
  replicates, and each replicate re-rakes its resample, so weight uncertainty is included.
- **Digital** (4 combinations: 2 fusion methods x hard/soft). Spark counts the merged persons
  who watched and spreads them over cells:
  - *hard*: by the single predicted label;
  - *soft*: by the product of the predicted class probabilities.

  The soft variance is `sum p(1 - p)`. This interval only covers the counting noise of the
  assignment, not errors in the fused labels.
- **Hybrid** (12 combinations). It takes the digital total per show and week and splits it with
  the panel's demographic mix. When no panel member watched, it falls back to the digital
  soft mix. Intervals come from the panel bootstrap.

### 3.5 Forecasting

The forecast predicts next week's total reach per show from the hybrid MCAR/LightGBM series.
Three models are compared:
- naive: last week's value;
- seasonal naive: the value 13 weeks earlier;
- LightGBM on lag features.

The backtest uses an expanding window. Each origin week from 16 to 25 forecasts the following
week using only data up to the origin. Random splits are never used. A forecast for week 27 is
written as well.

## 4. Results

### 4.1 Reach estimators

These are from `reports/ablation.csv` in the AWS run. Each row is the best of its group or
the range across a group. *Relative RMSE* is the RMSE divided by the mean true reach.
*Coverage* is the share of 95% intervals that contain the truth.

| Combination | Cell bias | Cell relative RMSE | Coverage | Total relative RMSE |
|---|---|---|---|---|
| digital / nn / soft | -0.03 | **0.723** | 0.433 | 0.003 |
| digital / lightgbm / soft | -0.03 | 0.764 | 0.301 | 0.003 |
| digital / lightgbm / hard | -0.03 | 0.854 | 0.027 | 0.003 |
| digital / nn / hard | -0.03 | 1.248 | 0.018 | 0.003 |
| hybrid (12 combinations) | -0.03 | 1.53 to 1.86 | 0.33 to 0.52 | 0.003 |
| panel (12 combinations) | +1.2 to +10.9 | 1.95 to 2.13 | 0.31 to 0.54 | 0.27 to 0.48 |

What the table shows:

1. **The feed wins, with soft assignment.** The digital estimators are almost exact on the
   show-week total (0.3%): the feed sees every session, and the merge recovers persons well.
   Cell by cell, soft assignment beats hard. Spreading a person over the cells they
   probably belong to costs less than committing to one guess. Hard assignment pushes every
   error into one cell.
2. **The panel is unbiased in design but too small.** With 207 people, a single cell (one show,
   week, age group, gender and region) usually has zero or one panel viewer. Its cell error is
   about twice the mean reach, and its total error is 27% to 48%. It is also biased upward:
   - MNAR: +1.2 per cell;
   - MAR and MCAR, apart from MICE: +2.8 to +4.8;
   - MICE: +5.4 to +10.9.

   MICE's positive imputation bias becomes extra viewers.
3. **The hybrid sits between the two.** It takes the digital total, which is right. But the
   panel's mix within a show-week is too noisy to split it across 48 cells.
4. **Intervals are too narrow everywhere.** The best coverage is 0.54, against 0.95 nominal.
   - Panel: the bootstrap reflects sampling noise but not imputation error.
   - Digital: the interval covers only assignment noise, not model error in the fused labels.
     Coverage is the main weakness to fix (section 5).

### 4.2 Weighting

`results/weighting_effect` compares panel point estimates with equal weights (N/n) against raked
weights, for all 12 mechanism x imputation combinations. These are from the Step Functions run
on AWS, and they are identical to the local run:

- **Group mix improves a lot.** Unweighted, the panel's 65+ reach is 73% to 115% too high and
  15-24 is 17% to 60% too low, because older people are over-recruited. After raking, 65+ is
  within 2% to 26%, and the 45-64 bands are within 2% to 23%.
- **Totals improve.** Show-week total relative RMSE is lower after raking for 11 of the 12
  combinations, for example 0.303 to 0.272 for MNAR with LightGBM. The exception is MAR with
  MICE, which goes from 0.441 to 0.478, probably because raking gives more weight to the young panel members,
  and MICE over-imputes exactly their missing days.
- **Cell-level error rises slightly**, from 1.86-1.99 to 1.95-2.13. Raking moves weight onto
  the few young panel members, which reduces bias but adds variance in sparse cells. The design
  effect of 1.32 measures this cost.

Raking fixes *who* the panel represents. It cannot fix how *few* people the panel has.

### 4.3 Forecasting

The backtest covers 500 show-weeks, scored against the true reach:

| Model | MAE | RMSE | MAPE |
|---|---|---|---|
| naive | 71.8 | 101.5 | 6.1% |
| seasonal naive (13 weeks) | 184.8 | 248.2 | 15.2% |
| LightGBM on lags | 73.1 | 104.3 | 6.4% |

Reach changes slowly from week to week, so last week's value is hard to beat. With only 15 to
24 weeks of history per origin, LightGBM learns almost nothing beyond it. The seasonal naive
model is poor even though the simulated cycle really is 13 weeks long. The cycle is weak: its
amplitude is at most 0.3 on the log-odds scale. Meanwhile every show drifts from week to week,
so the value from 13 weeks ago carries 13 weeks of drift, against one week for the naive
forecast.

## 5. Limits

- **The digital feed is complete by construction.** Every viewing session lands in the feed,
  so the digital total is near perfect (0.3%). Real feeds miss linear TV without a smart set,
  ad-blocked players and walled gardens. With a feed that covers 70% of viewing, the hybrid,
  which uses the panel to scale, would matter more.
- **The scale is small.** At 1% the panel has 207 people. The full-size panel (about 20,000)
  would shrink panel variance roughly tenfold. Full-size runs were not part of this project
  (cost rule: develop at 1%).
- **Coverage is far below 95%.** Possible fixes, all untested here:
  - multiple imputation with Rubin's rules, to add imputation variance;
  - a bootstrap over the fusion model, to add label uncertainty;
  - calibrating the soft probabilities.
- **The simulation is simple.** Demographics and TV minutes are real, from ATUS. But viewing
  choices follow a parametric logistic model with independent shows, and devices are shared
  only through the home IP.
- **Library versions change results slightly.** Glue 5.0 pins scikit-learn 1.5.2. Its
  `StratifiedGroupKFold` assigns folds differently from newer versions, so the LightGBM fusion
  numbers differ by about 0.01 to 0.03 between Glue and a local run. Nearest neighbours, panel,
  hybrid and the forecasts match exactly.
- **One seed.** All results come from seed 42. A spread over seeds would show which differences
  between methods are real. For example, LightGBM against nearest neighbours on age (0.431 vs
  0.443) is probably within noise.

## 6. Reproducing

Run the steps locally, or on AWS with the Step Functions state machine. See the README. The ablation
table and figures are written to `reports/`, and the dashboard data to `reports/dashboard/`.
