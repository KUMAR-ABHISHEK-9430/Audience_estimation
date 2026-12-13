-- Views behind the Tableau dashboard (Week 6). Each statement creates one view in
-- audience_results; `python -m audience.evaluate.dashboard` runs this file in the audience
-- workgroup and exports every view to reports/dashboard/<view>.csv for Tableau Public,
-- which cannot connect to Athena directly.
--
-- The truth is joined in here because the dashboard is part of the evaluation: it shows how
-- far each estimate is from the true reach. The pipeline steps themselves never read truth/.

-- 1. Reach by demographic group: the best combination of each estimator (lowest cell RMSE),
--    one row per show, week and cell, with its interval and the true reach.
CREATE OR REPLACE VIEW audience_results.dashboard_reach_by_group AS
WITH best AS (
  SELECT combo, estimator, mechanism, imputation, fusion, assignment
  FROM (
    SELECT e.*, ROW_NUMBER() OVER (PARTITION BY estimator ORDER BY cell_rmse) AS rn
    FROM audience_results.estimate_evaluation e
  )
  WHERE rn = 1
)
SELECT b.estimator, b.combo, r.show_id, s.show_name, r.week,
       r.age_group, r.gender, r.region,
       r.estimate, r.lower, r.upper,
       CAST(COALESCE(t.reach, 0) AS double) AS true_reach
FROM audience_results.reach_estimates r
JOIN best b
  ON r.estimator = b.estimator AND r.mechanism = b.mechanism AND r.imputation = b.imputation
 AND r.fusion = b.fusion AND r.assignment = b.assignment
JOIN audience_curated.shows s ON r.show_id = s.show_id
LEFT JOIN audience_truth.truth_reach t
  ON r.show_id = t.show_id AND r.week = t.week AND r.age_group = t.age_group
 AND r.gender = t.gender AND r.region = t.region;

-- 2. Estimate against truth: show-week totals for every combination (28 x shows x weeks).
CREATE OR REPLACE VIEW audience_results.dashboard_estimate_vs_truth AS
WITH est AS (
  SELECT estimator, mechanism, imputation, fusion, assignment, show_id, week,
         SUM(estimate) AS estimate, SUM(lower) AS lower_sum, SUM(upper) AS upper_sum
  FROM audience_results.reach_estimates
  GROUP BY estimator, mechanism, imputation, fusion, assignment, show_id, week
),
tru AS (
  SELECT show_id, week, CAST(SUM(reach) AS double) AS true_reach
  FROM audience_truth.truth_reach
  GROUP BY show_id, week
)
SELECT ev.combo, est.estimator, est.show_id, s.show_name, est.week,
       est.estimate, tru.true_reach,
       est.estimate - tru.true_reach AS error,
       (est.estimate - tru.true_reach) / NULLIF(tru.true_reach, 0) AS rel_error
FROM est
JOIN audience_results.estimate_evaluation ev
  ON est.estimator = ev.estimator AND est.mechanism = ev.mechanism
 AND est.imputation = ev.imputation AND est.fusion = ev.fusion
 AND est.assignment = ev.assignment
JOIN tru ON est.show_id = tru.show_id AND est.week = tru.week
JOIN audience_curated.shows s ON est.show_id = s.show_id;

-- 3. The ablation table: one row per combination, best cell RMSE first.
CREATE OR REPLACE VIEW audience_results.dashboard_ablation AS
SELECT combo, estimator, mechanism, imputation, fusion, assignment,
       cell_bias, cell_rmse, cell_rel_rmse, coverage, rel_width, total_bias, total_rel_rmse
FROM audience_results.estimate_evaluation;

-- 4. Error before and after weighting, overall: panel reach with equal weights against
--    raked weights, for every missing-data mechanism and imputation method.
CREATE OR REPLACE VIEW audience_results.dashboard_weighting_effect AS
SELECT mechanism, imputation, weighting,
       cell_bias, cell_rel_rmse, total_bias, total_rel_rmse
FROM audience_results.weighting_effect;

-- 5. Error before and after weighting, by group: estimated against true reach summed over
--    shows and weeks, per age group, gender and region.
CREATE OR REPLACE VIEW audience_results.dashboard_weighting_by_group AS
SELECT mechanism, imputation, weighting, variable, "level",
       estimate, true_reach, rel_error
FROM audience_results.weighting_by_group;

-- 6. Forecast backtest: each model's one-week-ahead forecast against the true total reach.
CREATE OR REPLACE VIEW audience_results.dashboard_forecast AS
WITH tru AS (
  SELECT show_id, week, CAST(SUM(reach) AS double) AS true_reach
  FROM audience_truth.truth_reach
  GROUP BY show_id, week
)
SELECT f.model, f.show_id, s.show_name, f.origin_week, f.target_week,
       f.forecast, tru.true_reach, f.forecast - tru.true_reach AS error
FROM audience_results.forecast_backtest f
JOIN tru ON f.show_id = tru.show_id AND f.target_week = tru.week
JOIN audience_curated.shows s ON f.show_id = s.show_id;
