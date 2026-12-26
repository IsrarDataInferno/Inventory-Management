# app.py
# The Streamlit dashboard. Start it with:  streamlit run app.py

import json
from datetime import date
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
from ultralytics import YOLO

import database as db
from reports import COLUMNS, make_csv, make_pdf
from shelf_counter import VIEWS, count_frame, count_video
from stock_rules import stock_status

st.set_page_config(page_title="Inventory Monitoring", page_icon="🛒", layout="wide")
db.create_tables()
Path("snapshots").mkdir(exist_ok=True)      # the annotated videos are saved here


@st.cache_resource      # load the model one time only, not on every click
def load_model():
    return YOLO("models/best.pt")


# Numbers from the notebook: best confidence limit and the test results
metrics = json.loads(Path("results/metrics.json").read_text())

# First start: add the products that the model knows
if db.get_products().empty:
    for product_name in load_model().names.values():
        db.save_product(product_name, target=10, low=3)

# ---------- Sidebar: choose the page and the day ----------
st.sidebar.title("🛒 Inventory Monitoring")
page = st.sidebar.radio("Menu", ["Daily summary", "1. Products", "2. Record shelf", "3. Stock movements",
                                 "4. Sales", "5. Result and report", "History", "Model results"])
audit_date = str(st.sidebar.date_input("Audit date", date.today()))
audit = db.get_audit(audit_date)
audit_id = int(audit["audit_id"])
is_closed = audit["status"] == "closed"     # a closed day cannot be changed
st.sidebar.write("Shelf-1 | Day is", "🔒 closed" if is_closed else "🟢 open")

products = db.get_products()
opening = db.get_counts(audit_id, "opening")
closing = db.get_counts(audit_id, "closing")
both_recorded = not opening.empty and not closing.empty


# ---------- Small helper functions ----------
def get_report_table():
    # Compare again with the newest numbers, then add the stock status
    if not is_closed:
        db.reconcile(audit_id, tolerance=1)
    report = db.get_report(audit_id)
    report["stock_status"] = [stock_status(actual, low)
                              for actual, low in zip(report["actual"], report["low_threshold"])]
    return report


def colour_cells(value):
    # Background colour of the status cells in the tables
    colours = {"Healthy": "#C8E6C9", "Low stock": "#FFE0B2", "Sold out": "#FFCDD2",
               "Unexplained shortage": "#FFCDD2", "Extra stock": "#FFF9C4", "Matched": "#C8E6C9"}
    return f"background-color: {colours[value]}; color: #1B2430" if value in colours else ""


# ---------- Page: Daily summary ----------
if page == "Daily summary":
    st.title("Daily summary")
    st.caption(f"Shelf-1 on {audit_date}")

    if not both_recorded:
        st.info("Record the opening and the closing shelf to see the result of this day.")
        st.markdown("**Steps:** 1. Products → 2. Record shelf (opening) → 3. Stock movements → "
                    "4. Sales → 2. Record shelf (closing) → 5. Result and report")
        # The demo fills products, movements and sales. The shelf is counted by the real model
        if not is_closed and st.button("▶ Load the demo day", type="primary"):
            demo = pd.read_csv("demo/demo_day.csv")
            for row in demo.itertuples():
                db.save_product(row.product, row.target_qty, row.low_threshold)
            ids = db.get_products().set_index("name")["product_id"]
            db.run("DELETE FROM stock_movement WHERE audit_id = ?", (audit_id,))
            for row in demo.itertuples():
                for kind, quantity in [("refill", row.refill), ("damage", row.damaged)]:
                    if quantity > 0:
                        db.add_movement(audit_id, ids[row.product], kind, quantity)
            db.save_sales(audit_id, {ids[row.product]: row.sold_qty for row in demo.itertuples()}, "demo")
            with st.spinner("YOLOv8 is counting both demo recordings. Please wait..."):
                for kind in ["opening", "closing"]:
                    save_path = f"snapshots/{audit_date}_{kind}.mp4"
                    counts, fps = count_video(load_model(), f"demo/{kind}.mp4",
                                              metrics["best_confidence"], save_path)
                    db.save_snapshot(audit_id, kind, save_path, counts)
            st.rerun()
    else:
        report = get_report_table()
        # Four big numbers at the top
        boxes = st.columns(4)
        boxes[0].metric("Items sold", int(report["sold"].sum()))
        boxes[1].metric("Products to check", int((report["result"] != "Matched").sum()))
        boxes[2].metric("Low or sold out", int((report["stock_status"] != "Healthy").sum()))
        boxes[3].metric("Items to refill", int(report["refill_needed"].sum()))

        left, right = st.columns(2)
        left.subheader("Expected and actual stock")
        left.bar_chart(report.set_index("product")[["expected", "actual"]], stack=False,
                       color=["#9DB4CE", "#14365D"])
        right.subheader("Stock status")
        right.dataframe(report[["product", "actual", "stock_status", "result"]].style.map(colour_cells),
                        hide_index=True, width="stretch")

        # One message for each product that does not match the record
        for row in report[report["result"] == "Unexplained shortage"].itertuples():
            st.error(f"**{row.product}**: {-row.difference} items missing. Possible reasons: unrecorded sale "
                     "or damage, misplaced item, theft or counting error. Please recount first.")
        for row in report[report["result"] == "Extra stock"].itertuples():
            st.warning(f"**{row.product}**: {row.difference} extra items. Please check the sales and refill record.")

# ---------- Page: Products ----------
elif page == "1. Products":
    st.title("Products and targets")
    st.write("**Target** is the full shelf quantity. At or below the **low limit**, the product turns orange.")
    st.dataframe(products[["name", "target_qty", "low_threshold"]], hide_index=True)

    with st.form("product_form"):
        name = st.selectbox("Product (names that the model can detect)", list(load_model().names.values()))
        target = st.number_input("Target quantity", min_value=1, value=10)
        low = st.number_input("Low stock limit", min_value=0, value=3)
        if st.form_submit_button("Save product", type="primary"):
            db.save_product(name, target, low)
            st.rerun()

# ---------- Page: Record shelf ----------
elif page == "2. Record shelf":
    st.title("Record the shelf")
    st.write("Keep the phone still and show the **whole shelf** in the picture. Only visible items can be counted.")
    kind = st.radio("When is this recording?", ["opening", "closing"], horizontal=True)
    source = st.radio("Source", ["Upload a video or photo", "Use the demo recording"], horizontal=True)
    view = st.radio("What does the camera show?", list(VIEWS), horizontal=True)
    confidence = st.slider("Confidence limit", 0.10, 0.90, metrics["best_confidence"], 0.05,
                           help="Lower finds more items, higher makes fewer mistakes.")

    file_path = f"demo/{kind}.mp4"
    if source == "Upload a video or photo":
        upload = st.file_uploader("Shelf video or photo", type=["mp4", "mov", "avi", "jpg", "jpeg", "png"])
        file_path = None
        if upload:
            # OpenCV needs a real file on the disk, so save the upload first
            file_path = "snapshots/upload" + Path(upload.name).suffix.lower()
            Path(file_path).write_bytes(upload.getvalue())

    if st.button("Count products", type="primary", disabled=is_closed or file_path is None):
        screen, live_table = st.empty(), st.empty()
        is_photo = file_path.endswith((".jpg", ".jpeg", ".png"))
        save_path = f"snapshots/{audit_date}_{kind}" + (".jpg" if is_photo else ".mp4")

        def show_live(picture, counts):
            # Called for every counted frame: show the picture and the counts so far
            screen.image(picture, width="stretch")
            live_table.dataframe(pd.DataFrame([counts]), hide_index=True)

        try:
            if is_photo:
                counts, picture = count_frame(load_model(), cv2.imread(file_path), confidence, VIEWS[view])
                cv2.imwrite(save_path, picture)
            else:
                counts, fps = count_video(load_model(), file_path, confidence, save_path, show_live, VIEWS[view])
            db.save_snapshot(audit_id, kind, save_path, counts)
            st.rerun()
        except Exception as error:
            st.error(f"This file could not be counted: {error}")

    # Show the saved recording and its counts
    saved = db.read("SELECT media_path FROM shelf_snapshot WHERE audit_id = ? AND type = ?", (audit_id, kind))
    if not saved.empty:
        st.subheader(f"Saved {kind} shelf")
        media_path = saved["media_path"][0]
        if media_path.endswith(".jpg"):
            st.image(media_path)
        else:
            st.video(media_path)
        st.dataframe(db.get_counts(audit_id, kind)[["product", "ai_count", "manual_count", "final_count"]],
                     hide_index=True)

# ---------- Page: Stock movements ----------
elif page == "3. Stock movements":
    st.title("Refill, damage and returns")
    with st.form("movement_form", clear_on_submit=True):
        name = st.selectbox("Product", products["name"])
        kind = st.selectbox("What happened?", ["refill", "damage", "return"])
        quantity = st.number_input("Quantity", min_value=1, value=1)
        if st.form_submit_button("Add", type="primary", disabled=is_closed):
            product_id = products.set_index("name")["product_id"][name]
            db.add_movement(audit_id, product_id, kind, quantity)

    movements = db.read("""SELECT m.movement_id, p.name AS product, m.type, m.quantity FROM stock_movement m
                           JOIN product p ON p.product_id = m.product_id WHERE m.audit_id = ?""", (audit_id,))
    st.dataframe(movements, hide_index=True)
    if not movements.empty:
        wrong_id = st.selectbox("Remove a wrong entry (movement_id)", movements["movement_id"])
        if st.button("Remove", disabled=is_closed):
            db.run("DELETE FROM stock_movement WHERE movement_id = ?", (int(wrong_id),))
            st.rerun()

# ---------- Page: Sales ----------
elif page == "4. Sales":
    st.title("Sales of the day")
    st.write("Upload the POS export **or** type the numbers. Saving again replaces the sales of this day.")
    ids = products.set_index("name")["product_id"]

    upload = st.file_uploader("CSV file with the columns: product, sold_qty", type="csv")
    if upload:
        sales = pd.read_csv(upload)
        if not {"product", "sold_qty"}.issubset(sales.columns):
            st.error("The CSV must have the columns: product, sold_qty")
        else:
            sales["product"] = sales["product"].astype(str).str.strip().str.lower()
            sales["sold_qty"] = pd.to_numeric(sales["sold_qty"], errors="coerce")
            unknown = sorted(set(sales["product"]) - set(ids.index))
            if unknown:
                st.warning("These products are not in the list and will be skipped: " + ", ".join(unknown))
            sales = sales[sales["product"].isin(ids.index)]
            st.dataframe(sales[["product", "sold_qty"]], hide_index=True)
            if sales["sold_qty"].isna().any() or (sales["sold_qty"] < 0).any() or (sales["sold_qty"] % 1 != 0).any():
                st.error("Every sold_qty must be a whole number, 0 or more. Please correct the file.")
            elif st.button("Save the CSV sales", type="primary", disabled=is_closed):
                totals = sales.groupby("product")["sold_qty"].sum()    # add repeated products together
                db.save_sales(audit_id, {ids[name]: qty for name, qty in totals.items()}, "csv")
                st.success("Sales saved.")

    st.subheader("Type the sales")
    saved = db.read("""SELECT p.name AS product, COALESCE(SUM(s.sold_qty), 0) AS sold_qty FROM product p
                       LEFT JOIN sales_record s ON s.product_id = p.product_id AND s.audit_id = ?
                       GROUP BY p.product_id ORDER BY p.product_id""", (audit_id,))
    typed = st.data_editor(saved, hide_index=True, disabled=["product"], column_config={
        "sold_qty": st.column_config.NumberColumn("sold_qty", min_value=0, step=1, required=True)})
    if st.button("Save the typed sales", disabled=is_closed):
        db.save_sales(audit_id, {ids[row.product]: row.sold_qty for row in typed.itertuples()}, "manual")
        st.success("Sales saved.")

# ---------- Page: Result and report ----------
elif page == "5. Result and report":
    st.title("Result and report")
    if not both_recorded:
        st.info("Please record the opening and the closing shelf first.")
        st.stop()

    report = get_report_table()
    st.caption("Expected = opening + refill − sold − damaged + returned. A difference of 1 item is accepted.")
    # Show the answer first, then the numbers behind it
    screen_columns = ["product", "stock_status", "result", "refill_needed"] + COLUMNS[1:9]
    st.dataframe(report[screen_columns].style.map(colour_cells), hide_index=True, width="stretch")

    st.subheader("Recount flagged products")
    st.write("Count by hand and type the correct number. Leave a cell empty to use the AI count.")
    recount = pd.DataFrame({"product": closing["product"], "opening_ai": opening["ai_count"],
                            "opening_recount": opening["manual_count"].astype("Int64"),
                            "closing_ai": closing["ai_count"],
                            "closing_recount": closing["manual_count"].astype("Int64")})
    number = st.column_config.NumberColumn(min_value=0, step=1)
    edited = st.data_editor(recount, hide_index=True, disabled=["product", "opening_ai", "closing_ai"],
                            column_config={"opening_recount": number, "closing_recount": number})
    if st.button("Save recount", disabled=is_closed):
        for position, product_id in enumerate(closing["product_id"]):
            for kind in ["opening", "closing"]:
                value = edited[f"{kind}_recount"].iloc[position]
                db.save_recount(audit_id, kind, int(product_id), None if pd.isna(value) else int(value))
        st.rerun()

    st.subheader("Refill list and notes")
    refill = st.data_editor(report[["product", "refill_needed", "approved", "owner_note"]].astype({"approved": bool}),
                            hide_index=True, disabled=["product", "refill_needed"])
    if st.button("Save approvals and notes", disabled=is_closed):
        for product_id, row in zip(report["product_id"], refill.itertuples()):
            db.run("UPDATE refill_item SET approved = ? WHERE audit_id = ? AND product_id = ?",
                   (int(row.approved), audit_id, int(product_id)))
            db.run("UPDATE reconciliation SET owner_note = ? WHERE audit_id = ? AND product_id = ?",
                   (row.owner_note or "", audit_id, int(product_id)))
        st.rerun()

    st.subheader("Download")
    left, middle, right = st.columns(3)
    left.download_button("CSV report", make_csv(report), f"shelf_report_{audit_date}.csv")
    middle.download_button("PDF report", make_pdf(report, audit_date, "Shelf-1"), f"shelf_report_{audit_date}.pdf")
    if right.button("🔒 Close the day", disabled=is_closed, help="After closing, this day cannot be changed."):
        db.run("UPDATE daily_audit SET status = 'closed' WHERE audit_id = ?", (audit_id,))
        st.rerun()

# ---------- Page: History ----------
elif page == "History":
    st.title("History")
    history = db.read("""SELECT a.date, p.name AS product, r.expected, r.actual, r.diff AS difference,
                                r.status AS result, r.owner_note FROM reconciliation r
                         JOIN daily_audit a ON a.audit_id = r.audit_id
                         JOIN product p ON p.product_id = r.product_id ORDER BY a.date, p.product_id""")
    if history.empty:
        st.info("No finished audits yet.")
    else:
        st.subheader("Closing stock for each day")
        st.bar_chart(history.pivot(index="date", columns="product", values="actual"), stack=False)
        st.dataframe(history.style.map(colour_cells), hide_index=True, width="stretch")

# ---------- Page: Model results ----------
elif page == "Model results":
    st.title("Model results")
    st.write("These numbers come from the notebook. The test photos were never used for training.")
    st.subheader("Pretrained and fine-tuned YOLOv8")
    st.dataframe(pd.read_csv("results/model_comparison.csv", index_col=0).round(3))
    st.subheader("Counting test on 20 simulated days")
    boxes = st.columns(4)
    boxes[0].metric("Average count error", f"{metrics['count_error_items']} items")
    boxes[1].metric("Stock status accuracy", f"{metrics['stock_status_accuracy']:.0%}")
    boxes[2].metric("Shortages found", f"{metrics['real_shortages_found']} of {metrics['real_shortages']}")
    boxes[3].metric(f"Speed on {metrics['speed_device']}", f"{metrics['speed_fps']} FPS")
    st.warning("The recordings were built from real, unseen shelf photos. They are not real mart videos, "
               "so test again in your own mart.")
    for picture in ["before_after.png", "training_curves.png", "demo_shelf.png", "eda.png"]:
        st.image(f"results/{picture}")
