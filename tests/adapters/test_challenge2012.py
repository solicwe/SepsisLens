"""PhysioNet/CinC 2012 record reader (synthetic record; no download needed)."""
import numpy as np

from sepsislens.adapters.datasets.challenge2012 import read_record

RECORD = """Time,Parameter,Value
00:00,RecordID,999
00:00,Age,70
00:00,Gender,-1
00:00,Height,-1
00:00,ICUType,3
00:00,Weight,80
00:10,NISysABP,150
00:10,SysABP,110
00:10,HR,95
00:40,GCS,12
01:05,Temp,38.4
02:05,Temp,-17.8
47:30,HR,88
"""


def test_record_becomes_canonical_hours_with_invasive_pressure_and_units(tmp_path):
    path = tmp_path / "999.txt"
    path.write_text(RECORD, encoding="utf-8")
    record, frame = read_record(path)
    assert record == "999"
    assert frame["ICULOS"].tolist() == list(range(1, 49))
    first, second = frame.iloc[0], frame.iloc[1]
    assert first["SBP"] == 110                         # invasive kept over non-invasive at the same minute
    assert first["HR"] == 95 and first["GCS"] == 12
    assert second["Temp"] == 38.4
    assert np.isnan(frame.iloc[2]["Temp"])             # -17.8 °C (0 °F artefact) is impossible and blanked
    assert first["Unit1"] == 1 and first["Unit2"] == 0  # ICUType 3 = medical ICU
    assert np.isnan(first["Gender"]) and first["Age"] == 70 and np.isnan(first["HospAdmTime"])
    assert frame.iloc[47]["HR"] == 88
