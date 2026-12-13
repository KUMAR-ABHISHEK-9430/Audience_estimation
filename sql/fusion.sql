-- Athena checks for the fusion step (Week 4). Run them in the audience workgroup.

-- 1. How many devices each method labelled, and how many labels came from the panel.
SELECT method, label_source, COUNT(*) AS devices
FROM audience_results.device_demographics
GROUP BY method, label_source
ORDER BY method, label_source;

-- 2. Predicted age mix per method, after merging devices into persons.
SELECT method, age_group, COUNT(*) AS devices,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY method), 1) AS pct
FROM audience_results.device_demographics
GROUP BY method, age_group
ORDER BY method, age_group;

-- 3. Cross-validated accuracy on the panel against the majority-class baseline.
SELECT method, target, ROUND(cv_accuracy, 3) AS cv_accuracy,
       ROUND(majority_accuracy, 3) AS majority_accuracy, params
FROM audience_results.fusion_cv_scores
ORDER BY target, method;

-- 4. Which behaviours drive the LightGBM predictions (top 5 per target by mean |SHAP|).
SELECT target, rank, feature, ROUND(mean_abs_shap, 3) AS mean_abs_shap
FROM audience_results.fusion_shap
WHERE rank <= 5
ORDER BY target, rank;

-- 5. Size of merged persons: most should have 1 to 4 devices.
SELECT n_devices, COUNT(*) AS persons
FROM (
  SELECT merged_person_id, COUNT(*) AS n_devices
  FROM audience_results.device_persons
  GROUP BY merged_person_id
)
GROUP BY n_devices
ORDER BY n_devices;
