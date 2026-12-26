# test_project.py
# Automatic checks. Run them with:  pytest

import pandas as pd
import pytest

import database as db
from reports import make_csv, make_pdf
from shelf_counter import smooth
from stock_rules import compare_counts, expected_remaining, refill_needed, stock_status


# The example table of the proposal:
# opening, refill, sold, damaged, target, expected, actual, result, refill needed
@pytest.mark.parametrize("opening,refill,sold,damaged,target,expected,actual,result,to_refill", [
    (40, 10, 32, 1, 40, 17, 14, "Unexplained shortage", 26),    # Coke 500ml
    (30, 0, 18, 0, 30, 12, 12, "Matched", 18),                  # Chips
    (25, 0, 17, 0, 25, 8, 10, "Extra stock", 15),               # Biscuits
])
def test_proposal_example(opening, refill, sold, damaged, target, expected, actual, result, to_refill):
    assert expected_remaining(opening, refill, sold, damaged, 0) == expected
    assert compare_counts(expected, actual) == result
    assert refill_needed(target, actual) == to_refill


def test_small_rules():
    assert expected_remaining(10, 0, 4, 0, 2) == 8              # returned items go back to the shelf
    assert compare_counts(10, 9) == "Matched"                   # 1 item is inside the tolerance
    assert [stock_status(n, 3) for n in (0, 3, 4)] == ["Sold out", "Low stock", "Healthy"]
    assert refill_needed(10, 12) == 0                           # never negative
    assert smooth([{"milk": 3}, {"milk": 3}, {"milk": 9}]) == {"milk": 3}


def test_full_day_in_database(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "test.db"))   # use a temporary database
    db.create_tables()
    db.save_product("coke", 40, 5)
    audit_id = int(db.get_audit("2026-01-01")["audit_id"])
    db.save_snapshot(audit_id, "opening", "a.mp4", {"coke": 40})
    db.save_snapshot(audit_id, "closing", "b.mp4", {"coke": 14})
    db.add_movement(audit_id, 1, "refill", 10)
    db.add_movement(audit_id, 1, "damage", 1)
    db.save_sales(audit_id, {1: 32}, "manual")
    db.reconcile(audit_id)
    row = db.get_report(audit_id).iloc[0]
    assert (row.expected, row.actual, row.difference, row.refill_needed) == (17, 14, -3, 26)

    # The owner writes a note and recounts. The note must stay, the result must change
    db.run("UPDATE reconciliation SET owner_note = 'checked'")
    db.save_recount(audit_id, "closing", 1, 17)
    db.reconcile(audit_id)
    report = db.get_report(audit_id)
    assert report.result[0] == "Matched" and report.owner_note[0] == "checked"
    assert db.get_counts(audit_id, "closing").ai_count[0] == 14     # the AI number is not lost

    report["stock_status"] = "Healthy"
    assert len(pd.read_csv(pd.io.common.BytesIO(make_csv(report)))) == 1
    assert make_pdf(report, "2026-01-01", "Shelf-1").startswith(b"%PDF")
