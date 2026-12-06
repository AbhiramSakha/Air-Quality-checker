"""Indian CPCB National AQI calculation.

Breakpoints: (conc_low, conc_high, index_low, index_high).
OpenWeatherMap gives ug/m3; CO is converted to mg/m3 for CPCB.
Note: official NAQI uses 24h averages (8h for CO/O3). Live readings give
an *instantaneous* estimate, so label it as such in the UI.
"""

BREAKPOINTS = {
    "pm2_5": [(0, 30, 0, 50), (30, 60, 51, 100), (60, 90, 101, 200),
              (90, 120, 201, 300), (120, 250, 301, 400), (250, 380, 401, 500)],
    "pm10":  [(0, 50, 0, 50), (50, 100, 51, 100), (100, 250, 101, 200),
              (250, 350, 201, 300), (350, 430, 301, 400), (430, 510, 401, 500)],
    "no2":   [(0, 40, 0, 50), (40, 80, 51, 100), (80, 180, 101, 200),
              (180, 280, 201, 300), (280, 400, 301, 400), (400, 520, 401, 500)],
    "o3":    [(0, 50, 0, 50), (50, 100, 51, 100), (100, 168, 101, 200),
              (168, 208, 201, 300), (208, 748, 301, 400), (748, 1000, 401, 500)],
    "so2":   [(0, 40, 0, 50), (40, 80, 51, 100), (80, 380, 101, 200),
              (380, 800, 201, 300), (800, 1600, 301, 400), (1600, 2100, 401, 500)],
    "co":    [(0, 1, 0, 50), (1, 2, 51, 100), (2, 10, 101, 200),
              (10, 17, 201, 300), (17, 34, 301, 400), (34, 46, 401, 500)],
}

CATEGORIES = [
    (50, "Good", "#00b050", "Minimal impact."),
    (100, "Satisfactory", "#92d050", "Minor breathing discomfort to sensitive people."),
    (200, "Moderate", "#ffc000", "Breathing discomfort for people with lung or heart disease."),
    (300, "Poor", "#ff7f27", "Breathing discomfort on prolonged exposure. Limit outdoor activity."),
    (400, "Very Poor", "#e03131", "Respiratory illness on prolonged exposure. Avoid outdoor exertion."),
    (500, "Severe", "#7e0023", "Serious health impact. Stay indoors and use a mask outdoors."),
]


def sub_index(pollutant, conc):
    """AQI sub-index for one pollutant, or None if unknown/invalid."""
    if conc is None or conc < 0 or pollutant not in BREAKPOINTS:
        return None
    for c_lo, c_hi, i_lo, i_hi in BREAKPOINTS[pollutant]:
        if conc <= c_hi:
            return round((i_hi - i_lo) / (c_hi - c_lo) * (conc - c_lo) + i_lo)
    return 500


def category(aqi):
    for upper, name, color, advice in CATEGORIES:
        if aqi <= upper:
            return name, color, advice
    return CATEGORIES[-1][1:]


def compute(components):
    """components: dict from OpenWeatherMap (ug/m3). Returns AQI summary."""
    values = dict(components)
    if values.get("co") is not None:
        values["co"] = values["co"] / 1000.0  # ug/m3 -> mg/m3
    subs = {p: sub_index(p, values.get(p)) for p in BREAKPOINTS}
    subs = {p: v for p, v in subs.items() if v is not None}
    if not subs:
        raise ValueError("No usable pollutant values")
    dominant = max(subs, key=subs.get)
    aqi = subs[dominant]
    name, color, advice = category(aqi)
    return {"aqi": aqi, "category": name, "color": color, "advice": advice,
            "dominant": dominant, "sub_indices": subs}