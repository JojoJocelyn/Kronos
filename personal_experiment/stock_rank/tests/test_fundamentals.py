import numpy as np
import pandas as pd

from fundamentals.features import Fundamentals, snapshots


def fact(start, end, val, filed, form="10-Q"):
    return {**({"start": start} if start else {}), "end": end, "val": val, "filed": filed, "form": form}


def company(extra=()):
    ni = [fact("2021-01-01", "2021-03-31", 10, "2021-05-01"), fact("2021-01-01", "2021-12-31", 100, "2022-02-15", "10-K"),
          fact("2021-01-01", "2021-09-30", 60, "2021-11-01"),
          fact("2022-01-01", "2022-03-31", 30, "2022-05-02"), *extra]
    return {"facts": {"us-gaap": {"NetIncomeLoss": {"units": {"USD": ni}}}}}


def test_trailing_year_and_fourth_quarter():
    s = snapshots(company()).set_index("filed")
    assert s.loc["2022-02-15", "ni_ttm"] == 100
    assert s.loc["2022-02-15", "ni_q"] == 40  # full year minus nine months
    assert s.loc["2022-05-02", "ni_ttm"] == 100 + 30 - 10
    assert s.loc["2022-05-02", "ni_q_py"] == 10


def test_later_restatement_does_not_change_earlier_snapshot():
    a = snapshots(company())
    b = snapshots(company([fact("2022-01-01", "2022-03-31", 999, "2023-05-01")]))
    pd.testing.assert_frame_equal(a, b.iloc[:len(a)])


def test_filing_is_used_only_after_its_filing_date():
    f = Fundamentals.__new__(Fundamentals)
    dates = pd.DatetimeIndex(["2022-02-15", "2022-02-16"])
    f.p = type("P", (), {"dates": dates, "tickers": np.array(["X"]), "close": np.array([[10.0], [10.0]])})
    f.map = {"X": pd.DataFrame({"asof": [pd.Timestamp("2020-01-01")], "cik": [1]})}
    f.splits, f.snap = {}, {1: snapshots(company())}
    assert f.raw(0, [0])["ni_ttm"].iloc[0] != 100  # same day: could be after the close
    assert f.raw(1, [0])["ni_ttm"].iloc[0] == 100
