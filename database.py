# database.py
# Creates the SQLite database (the 8 tables of the ERD) and reads/writes it.

import sqlite3
from contextlib import closing

import pandas as pd

from stock_rules import expected_remaining, compare_counts, refill_needed

DB_PATH = "inventory.db"

TABLES = """
CREATE TABLE IF NOT EXISTS product (
    product_id INTEGER PRIMARY KEY, name TEXT UNIQUE,
    target_qty INTEGER, low_threshold INTEGER);
CREATE TABLE IF NOT EXISTS daily_audit (
    audit_id INTEGER PRIMARY KEY, date TEXT, shelf_id TEXT,
    status TEXT DEFAULT 'open', UNIQUE(date, shelf_id));
CREATE TABLE IF NOT EXISTS shelf_snapshot (
    snapshot_id INTEGER PRIMARY KEY, audit_id INTEGER REFERENCES daily_audit,
    type TEXT, media_path TEXT, UNIQUE(audit_id, type));
CREATE TABLE IF NOT EXISTS detection_count (
    count_id INTEGER PRIMARY KEY, snapshot_id INTEGER REFERENCES shelf_snapshot,
    product_id INTEGER REFERENCES product, stable_count INTEGER, manual_count INTEGER);
CREATE TABLE IF NOT EXISTS sales_record (
    sale_id INTEGER PRIMARY KEY, audit_id INTEGER REFERENCES daily_audit,
    product_id INTEGER REFERENCES product, sold_qty INTEGER, source TEXT);
CREATE TABLE IF NOT EXISTS stock_movement (
    movement_id INTEGER PRIMARY KEY, audit_id INTEGER REFERENCES daily_audit,
    product_id INTEGER REFERENCES product, type TEXT, quantity INTEGER);
CREATE TABLE IF NOT EXISTS reconciliation (
    result_id INTEGER PRIMARY KEY, audit_id INTEGER REFERENCES daily_audit,
    product_id INTEGER REFERENCES product, expected INTEGER, actual INTEGER,
    diff INTEGER, status TEXT, owner_note TEXT DEFAULT '', UNIQUE(audit_id, product_id));
CREATE TABLE IF NOT EXISTS refill_item (
    item_id INTEGER PRIMARY KEY, audit_id INTEGER REFERENCES daily_audit,
    product_id INTEGER REFERENCES product, refill_qty INTEGER,
    approved INTEGER DEFAULT 0, UNIQUE(audit_id, product_id));
"""


def create_tables():
    # Make all 8 tables. "IF NOT EXISTS" makes it safe to run many times
    with closing(sqlite3.connect(DB_PATH)) as connection:
        connection.executescript(TABLES)


def run(sql, values=()):
    # Run one command that CHANGES data, save it, and return the new row id
    with closing(sqlite3.connect(DB_PATH)) as connection:
        cursor = connection.execute(sql, values)
        connection.commit()
        return cursor.lastrowid


def read(sql, values=()):
    # Run one SELECT question and return the answer as a pandas table
    with closing(sqlite3.connect(DB_PATH)) as connection:
        return pd.read_sql_query(sql, connection, params=values)


# ---------- Products ----------
def save_product(name, target, low):
    # Add a new product, or update it when the name already exists
    run("""INSERT INTO product (name, target_qty, low_threshold) VALUES (?, ?, ?)
           ON CONFLICT(name) DO UPDATE SET target_qty = excluded.target_qty,
           low_threshold = excluded.low_threshold""", (name, int(target), int(low)))


def get_products():
    return read("SELECT * FROM product ORDER BY product_id")


# ---------- Daily audit ----------
def get_audit(date, shelf_id="Shelf-1"):
    # One audit = one shelf on one day. Create it the first time it is asked for
    run("INSERT OR IGNORE INTO daily_audit (date, shelf_id) VALUES (?, ?)", (date, shelf_id))
    return read("SELECT * FROM daily_audit WHERE date = ? AND shelf_id = ?",
                (date, shelf_id)).iloc[0].to_dict()


# ---------- Shelf counts ----------
def save_snapshot(audit_id, kind, media_path, counts):
    # kind is "opening" or "closing". A new recording replaces the old one
    run("""DELETE FROM detection_count WHERE snapshot_id IN
           (SELECT snapshot_id FROM shelf_snapshot WHERE audit_id = ? AND type = ?)""",
        (audit_id, kind))
    run("DELETE FROM shelf_snapshot WHERE audit_id = ? AND type = ?", (audit_id, kind))
    snapshot_id = run("INSERT INTO shelf_snapshot (audit_id, type, media_path) VALUES (?, ?, ?)",
                      (audit_id, kind, media_path))
    for product in get_products().itertuples():
        run("INSERT INTO detection_count (snapshot_id, product_id, stable_count) VALUES (?, ?, ?)",
            (snapshot_id, product.product_id, counts.get(product.name, 0)))


def get_counts(audit_id, kind):
    # final_count uses the owner's recount if there is one, otherwise the AI count
    return read("""SELECT p.product_id, p.name AS product, d.stable_count AS ai_count,
                          d.manual_count, COALESCE(d.manual_count, d.stable_count) AS final_count
                   FROM detection_count d
                   JOIN shelf_snapshot s ON s.snapshot_id = d.snapshot_id
                   JOIN product p ON p.product_id = d.product_id
                   WHERE s.audit_id = ? AND s.type = ? ORDER BY p.product_id""", (audit_id, kind))


def save_recount(audit_id, kind, product_id, manual_count):
    # Keep the owner's number next to the AI number (the AI number is not lost)
    run("""UPDATE detection_count SET manual_count = ? WHERE product_id = ? AND snapshot_id =
           (SELECT snapshot_id FROM shelf_snapshot WHERE audit_id = ? AND type = ?)""",
        (manual_count, product_id, audit_id, kind))


# ---------- Sales and stock movements ----------
def save_sales(audit_id, sales, source):
    # sales is a dictionary {product_id: sold_qty}. Old sales of the day are replaced
    run("DELETE FROM sales_record WHERE audit_id = ?", (audit_id,))
    for product_id, sold_qty in sales.items():
        run("INSERT INTO sales_record (audit_id, product_id, sold_qty, source) VALUES (?, ?, ?, ?)",
            (audit_id, int(product_id), int(sold_qty), source))


def add_movement(audit_id, product_id, kind, quantity):
    # kind is "refill", "damage" or "return"
    run("INSERT INTO stock_movement (audit_id, product_id, type, quantity) VALUES (?, ?, ?, ?)",
        (audit_id, int(product_id), kind, int(quantity)))


def total_moved(audit_id, product_id, kind):
    # Add up every movement of one kind for one product on this day
    table = read("""SELECT COALESCE(SUM(quantity), 0) AS total FROM stock_movement
                    WHERE audit_id = ? AND product_id = ? AND type = ?""",
                 (audit_id, product_id, kind))
    return int(table["total"][0])


# ---------- Compare expected with actual ----------
def reconcile(audit_id, tolerance=1):
    opening = get_counts(audit_id, "opening").set_index("product_id")["final_count"]
    closing_counts = get_counts(audit_id, "closing").set_index("product_id")["final_count"]
    sales = read("SELECT product_id, SUM(sold_qty) AS sold FROM sales_record WHERE audit_id = ? "
                 "GROUP BY product_id", (audit_id,)).set_index("product_id")["sold"]

    for product in get_products().itertuples():
        pid = product.product_id
        if pid not in opening or pid not in closing_counts:
            continue  # this product was added after the shelf was recorded
        expected = expected_remaining(int(opening[pid]), total_moved(audit_id, pid, "refill"),
                                      int(sales.get(pid, 0)), total_moved(audit_id, pid, "damage"),
                                      total_moved(audit_id, pid, "return"))
        actual = int(closing_counts[pid])
        result = compare_counts(expected, actual, tolerance)
        refill = refill_needed(product.target_qty, actual)

        # Save the result. If it already exists, update it but keep the owner's note
        run("""INSERT INTO reconciliation (audit_id, product_id, expected, actual, diff, status)
               VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(audit_id, product_id) DO UPDATE SET
               expected = excluded.expected, actual = excluded.actual,
               diff = excluded.diff, status = excluded.status""",
            (audit_id, pid, expected, actual, actual - expected, result))
        # If the refill quantity changed, the owner must approve it again
        run("""INSERT INTO refill_item (audit_id, product_id, refill_qty) VALUES (?, ?, ?)
               ON CONFLICT(audit_id, product_id) DO UPDATE SET
               approved = CASE WHEN refill_qty = excluded.refill_qty THEN approved ELSE 0 END,
               refill_qty = excluded.refill_qty""", (audit_id, pid, refill))


def get_report(audit_id):
    # Join the tables into the daily sheet that the owner reads
    return read("""
        SELECT p.product_id, p.name AS product, COALESCE(o.manual_count, o.stable_count) AS opening,
               (SELECT COALESCE(SUM(quantity), 0) FROM stock_movement m WHERE m.audit_id = r.audit_id
                AND m.product_id = p.product_id AND m.type = 'refill') AS refill,
               (SELECT COALESCE(SUM(sold_qty), 0) FROM sales_record s WHERE s.audit_id = r.audit_id
                AND s.product_id = p.product_id) AS sold,
               (SELECT COALESCE(SUM(quantity), 0) FROM stock_movement m WHERE m.audit_id = r.audit_id
                AND m.product_id = p.product_id AND m.type = 'damage') AS damaged,
               (SELECT COALESCE(SUM(quantity), 0) FROM stock_movement m WHERE m.audit_id = r.audit_id
                AND m.product_id = p.product_id AND m.type = 'return') AS returned,
               r.expected, r.actual, r.diff AS difference, r.status AS result,
               p.low_threshold, f.refill_qty AS refill_needed, f.approved, r.owner_note
        FROM reconciliation r
        JOIN product p ON p.product_id = r.product_id
        JOIN refill_item f ON f.audit_id = r.audit_id AND f.product_id = r.product_id
        JOIN shelf_snapshot sn ON sn.audit_id = r.audit_id AND sn.type = 'opening'
        JOIN detection_count o ON o.snapshot_id = sn.snapshot_id AND o.product_id = p.product_id
        WHERE r.audit_id = ? ORDER BY p.product_id""", (audit_id,))
