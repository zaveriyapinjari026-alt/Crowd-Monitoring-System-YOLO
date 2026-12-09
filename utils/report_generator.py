from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet

def generate_pdf_report(row, folder):
    folder = Path(folder)
    path = folder / f"crowd_report_{row['id']}.pdf"
    doc = SimpleDocTemplate(str(path), pagesize=A4,
                            rightMargin=45, leftMargin=45, topMargin=45, bottomMargin=45)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("Image and Video Based Crowd Monitoring System", styles["Title"]),
        Spacer(1, 18),
        Paragraph("Analysis Report", styles["Heading2"]),
        Spacer(1, 12)
    ]
    data = [
        ["Field", "Value"],
        ["Analysis ID", str(row["id"])],
        ["Input File", row["filename"]],
        ["Analysis Type", row["analysis_type"]],
        ["People Count", str(row["people_count"])],
        ["Threshold", str(row["threshold"])],
        ["Crowd Status", row["status"]],
        ["Date & Time", row["created_at"]],
    ]
    table = Table(data, colWidths=[150, 300])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#172554")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("GRID", (0,0), (-1,-1), 0.5, colors.grey),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("VALIGN", (0,0), (-1,-1), "TOP"),
        ("PADDING", (0,0), (-1,-1), 8),
    ]))
    story += [table, Spacer(1, 20),
              Paragraph("This report records the output of the project prototype. "
                        "Detection results should be interpreted as experimental results "
                        "of the implemented system.", styles["BodyText"])]
    doc.build(story)
    return str(path)
