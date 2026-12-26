# reports.py
# Turns the daily result table into a CSV file and a PDF file.

import io

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

COLUMNS = ["product", "opening", "refill", "sold", "damaged", "returned", "expected",
           "actual", "difference", "result", "stock_status", "refill_needed"]


def make_csv(report):
    return report[COLUMNS + ["owner_note"]].to_csv(index=False).encode("utf-8")


def make_pdf(report, date, shelf_id):
    memory_file = io.BytesIO()      # build the PDF in memory, not on the disk
    page = SimpleDocTemplate(memory_file, pagesize=landscape(A4), title="Daily shelf report")
    styles = getSampleStyleSheet()

    # First row = headings, the other rows = the data
    rows = [[name.replace("_", " ").title() for name in COLUMNS]]
    rows += report[COLUMNS].astype(str).values.tolist()
    table = Table(rows, repeatRows=1)
    style = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#14365D")),
             ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
             ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
             ("FONTSIZE", (0, 0), (-1, -1), 8),
             ("GRID", (0, 0), (-1, -1), 0.5, colors.grey)]

    # Colour the stock status cell: green, orange or red
    shades = {"Healthy": "#C8E6C9", "Low stock": "#FFE0B2", "Sold out": "#FFCDD2"}
    column = COLUMNS.index("stock_status")
    for row_number, status in enumerate(report["stock_status"], start=1):
        style.append(("BACKGROUND", (column, row_number), (column, row_number),
                      colors.HexColor(shades[status])))
    table.setStyle(TableStyle(style))

    note = ("A shortage is not proof of theft. It can also be an unrecorded sale, damage, "
            "a misplaced item or a counting error. Please recount first.")
    page.build([Paragraph("Daily Shelf Report", styles["Title"]),
                Paragraph(f"Date: {date} | Shelf: {shelf_id}", styles["Normal"]),
                Spacer(1, 12), table, Spacer(1, 12), Paragraph(note, styles["Normal"])])
    return memory_file.getvalue()
