-- Smoke checks that Athena can read every generated table.
-- Run in the "audience-estimation" workgroup. "date" is a reserved word in Athena, so it is quoted.

-- 1. Row counts per curated table (compare with data/curated/_manifest.json).
SELECT 'shows' AS tbl, COUNT(*) AS n FROM audience_curated.shows
UNION ALL SELECT 'device_registry', COUNT(*) FROM audience_curated.device_registry
UNION ALL SELECT 'viewing_events', COUNT(*) FROM audience_curated.viewing_events
UNION ALL SELECT 'panel_members', COUNT(*) FROM audience_curated.panel_members
UNION ALL SELECT 'panel_devices', COUNT(*) FROM audience_curated.panel_devices
UNION ALL SELECT 'panel_viewing', COUNT(*) FROM audience_curated.panel_viewing
UNION ALL SELECT 'panel_reporting', COUNT(*) FROM audience_curated.panel_reporting
UNION ALL SELECT 'census_totals', COUNT(*) FROM audience_curated.census_totals;

-- 2. Partition pruning: one week of the feed. Check "Data scanned" is a small share of the table.
SELECT "date", platform, COUNT(*) AS sessions, SUM(minutes) AS minutes
FROM audience_curated.viewing_events
WHERE "date" BETWEEN '2024-01-01' AND '2024-01-07'
GROUP BY "date", platform
ORDER BY "date", platform;

-- 3. Missing-day rates per mechanism (should each be about 10%).
SELECT mechanism, 1 - AVG(CAST(reported AS double)) AS drop_rate
FROM audience_curated.panel_reporting
GROUP BY mechanism;

-- 4. Truth tables are readable (evaluation only).
SELECT week, SUM(reach) AS total_reach
FROM audience_truth.truth_reach
GROUP BY week
ORDER BY week
LIMIT 5;
