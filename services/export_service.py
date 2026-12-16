"""Report export utilities supporting CSV, Excel (.xlsx), and PDF."""

import io
from typing import Dict, List
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


def dataframe_to_excel_bytes(df: pd.DataFrame, sheet_name: str = "Report") -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name[:31])
    buf.seek(0)
    return buf.getvalue()


def multi_sheet_excel_bytes(sheets: Dict[str, pd.DataFrame]) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, df in sheets.items():
            if df is not None and not df.empty:
                df.to_excel(writer, index=False, sheet_name=name[:31])
    buf.seek(0)
    return buf.getvalue()


def text_report_to_pdf_bytes(title: str, sections: List[Dict[str, str]]) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, leftMargin=45, rightMargin=45, topMargin=45, bottomMargin=45)
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontSize=16,
        spaceAfter=14,
        textColor=colors.HexColor("#1E3A8A"),
    )
    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=12,
        spaceBefore=10,
        spaceAfter=6,
        textColor=colors.HexColor("#0F172A"),
    )
    body_style = ParagraphStyle(
        "ReportBody",
        parent=styles["BodyText"],
        fontSize=9.5,
        leading=13,
        spaceAfter=6,
    )

    story = [Paragraph(escape(title), title_style), Spacer(1, 6)]
    for sec in sections:
        sec_heading = sec.get("heading", "")
        sec_body = sec.get("body", "")
        if sec_heading:
            story.append(Paragraph(escape(sec_heading), heading_style))
        for para in str(sec_body).split("\n"):
            clean_para = para.strip()
            if clean_para:
                story.append(Paragraph(escape(clean_para), body_style))
        story.append(Spacer(1, 4))

    doc.build(story)
    buf.seek(0)
    return buf.getvalue()


def dataframe_to_pdf_bytes(title: str, df: pd.DataFrame, max_rows: int = 40) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, leftMargin=32, rightMargin=32, topMargin=40, bottomMargin=40)
    styles = getSampleStyleSheet()
    cell_style = ParagraphStyle("CellText", parent=styles["BodyText"], fontSize=7.5, leading=9.5)

    story = [Paragraph(escape(title), styles["Heading1"]), Spacer(1, 10)]
    if df is None or df.empty:
        story.append(Paragraph("No data available.", styles["BodyText"]))
    else:
        subset = df.head(max_rows)
        table_data = [[Paragraph(f"<b>{escape(str(c))}</b>", cell_style) for c in subset.columns]]
        for _, row in subset.iterrows():
            table_data.append([Paragraph(escape(str(row[c])[:220]), cell_style) for c in subset.columns])

        col_width = max(55, int(540 / max(1, len(subset.columns))))
        tbl = Table(table_data, colWidths=[col_width] * len(subset.columns), repeatRows=1)
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ]))
        story.append(tbl)

    doc.build(story)
    buf.seek(0)
    return buf.getvalue()
