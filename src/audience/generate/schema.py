"""Category labels and table schemas shared by the generators and their checks."""

from __future__ import annotations

AGE_BINS = [15, 25, 35, 45, 55, 65, 200]
AGE_GROUPS = ["15-24", "25-34", "35-44", "45-54", "55-64", "65+"]
GENDERS = ["male", "female"]
REGIONS = ["northeast", "midwest", "south", "west"]
METRO = ["metro", "nonmetro", "unknown"]
DEVICE_TYPES = ["tv", "phone", "laptop", "tablet"]
PLATFORMS = ["linear_tv", "streaming"]
MECHANISMS = ["mcar", "mar", "mnar"]

# Column -> dtype kind, used by audience.common.checks.check_schema
POPULATION_SCHEMA = {
    "person_id": "i",
    "age": "i",
    "age_group": "O",
    "gender": "O",
    "region": "O",
    "metro": "O",
    "tv_minutes_day": "f",
    "source_tucaseid": "i",
}
DEVICES_SCHEMA = {"device_id": "i", "person_id": "i", "device_type": "O"}
SHOWS_SCHEMA = {
    "show_id": "i",
    "show_name": "O",
    "duration_min": "i",
    "streaming_share": "f",
    "age_center": "f",
}
VIEWING_EVENTS_SCHEMA = {
    "device_id": "i",
    "show_id": "i",
    "date": "O",
    "start_ts": "M",
    "minutes": "i",
    "platform": "O",
    "ip_hash": "i",
}
PANEL_MEMBERS_SCHEMA = {"person_id": "i"}
PANEL_VIEWING_SCHEMA = {"person_id": "i", "show_id": "i", "date": "O", "minutes": "f"}
CENSUS_SCHEMA = {"variable": "O", "level": "O", "count": "i"}
TRUTH_REACH_SCHEMA = {
    "show_id": "i",
    "week": "i",
    "age_group": "O",
    "gender": "O",
    "region": "O",
    "reach": "i",
}
