import pytest
from services import aqi_calc


def test_pm25_mid_band():
    assert aqi_calc.sub_index("pm2_5", 45) == pytest.approx(75.5, abs=1)


def test_pm25_good_boundary():
    assert aqi_calc.sub_index("pm2_5", 30) == 50


def test_co_converted_to_mg():
    r = aqi_calc.compute({"co": 3000, "pm2_5": 5})  # 3 mg/m3 CO
    assert r["dominant"] == "co" and r["category"] == "Moderate"


def test_dominant_pollutant_and_category():
    r = aqi_calc.compute({"pm2_5": 100, "pm10": 60, "no2": 20})
    assert r["dominant"] == "pm2_5" and r["category"] == "Poor"


def test_invalid_input():
    assert aqi_calc.sub_index("pm2_5", -1) is None
    with pytest.raises(ValueError):
        aqi_calc.compute({})