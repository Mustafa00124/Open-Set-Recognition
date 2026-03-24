"""
Build PDF report from analytics sections and send via email.
Sections: filter summary, tables (DataFrames), images (PNG bytes), statistics table.
"""
import io
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email.mime.text import MIMEText
from email import encoders
from datetime import datetime

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
    from reportlab.lib.enums import TA_CENTER
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False


# Default recipient for email report
REPORT_EMAIL_TO = "sidd.mustafa4@gmail.com"


def build_pdf(filter_summary, table_sections, image_sections, stats_df=None):
    """
    Build a PDF from the given sections.

    Args:
        filter_summary: str describing current filters
        table_sections: list of dicts {"title": str, "df": pandas.DataFrame}
        image_sections: list of dicts {"title": str, "image_bytes": bytes} (PNG)
        stats_df: optional pandas.DataFrame for statistics table

    Returns:
        bytes: PDF file content, or None if reportlab not available
    """
    if not REPORTLAB_AVAILABLE:
        return None

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        rightMargin=0.75 * inch,
        leftMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        name="ReportTitle",
        parent=styles["Heading1"],
        fontSize=16,
        spaceAfter=12,
        alignment=TA_CENTER,
    )
    heading_style = styles["Heading2"]
    body_style = styles["Normal"]
    story = []

    # Title
    story.append(Paragraph("OSR Analytics Report", title_style))
    story.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", body_style))
    story.append(Spacer(1, 12))

    # Filter summary
    story.append(Paragraph("Filter summary", heading_style))
    story.append(Paragraph(filter_summary.replace("\n", "<br/>"), body_style))
    story.append(Spacer(1, 16))

    # Table sections
    for sec in table_sections:
        title = sec.get("title", "Table")
        df = sec.get("df")
        if df is None or df.empty:
            continue
        story.append(Paragraph(title, heading_style))
        # Convert DataFrame to list of lists (header + rows)
        data = [df.columns.tolist()] + df.fillna("").astype(str).values.tolist()
        t = Table(data)
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.grey),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 9),
                    ("FONTSIZE", (0, 1), (-1, -1), 8),
                    ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
                    ("TOPPADDING", (0, 0), (-1, 0), 8),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0f0f0")]),
                ]
            )
        )
        story.append(t)
        story.append(Spacer(1, 16))

    # Statistics table
    if stats_df is not None and not stats_df.empty:
        story.append(Paragraph("Statistics (win counts)", heading_style))
        data = [stats_df.columns.tolist()] + stats_df.fillna("").astype(str).values.tolist()
        t = Table(data)
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.grey),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 9),
                    ("FONTSIZE", (0, 1), (-1, -1), 8),
                    ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
                    ("TOPPADDING", (0, 0), (-1, 0), 8),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0f0f0")]),
                ]
            )
        )
        story.append(t)
        story.append(Spacer(1, 16))

    # Image sections (charts)
    for sec in image_sections:
        title = sec.get("title", "Chart")
        img_bytes = sec.get("image_bytes")
        if not img_bytes:
            continue
        story.append(Paragraph(title, heading_style))
        try:
            img = Image(io.BytesIO(img_bytes), width=5.5 * inch, height=3 * inch)
            story.append(img)
        except Exception:
            story.append(Paragraph("(Image could not be embedded)", body_style))
        story.append(Spacer(1, 12))

    doc.build(story)
    return buf.getvalue()


def send_report_email(pdf_bytes, to_email=REPORT_EMAIL_TO, subject=None):
    """
    Send the PDF report as an email attachment.

    Credentials: use Streamlit secrets (smtp_user, smtp_password, optional smtp_host, smtp_port)
    or environment variables SMTP_USER, SMTP_PASSWORD, SMTP_HOST (default smtp.gmail.com), SMTP_PORT (default 587).

    Returns:
        (success: bool, message: str)
    """
    try:
        import streamlit as st
        secrets = getattr(st, "secrets", None) or {}
        smtp_user = secrets.get("smtp_user") or __import__("os").environ.get("SMTP_USER")
        smtp_password = secrets.get("smtp_password") or __import__("os").environ.get("SMTP_PASSWORD")
        smtp_host = secrets.get("smtp_host") or __import__("os").environ.get("SMTP_HOST", "smtp.gmail.com")
        smtp_port = int(secrets.get("smtp_port") or __import__("os").environ.get("SMTP_PORT", "587"))
    except Exception:
        import os
        smtp_user = os.environ.get("SMTP_USER")
        smtp_password = os.environ.get("SMTP_PASSWORD")
        smtp_host = os.environ.get("SMTP_HOST", "smtp.gmail.com")
        smtp_port = int(os.environ.get("SMTP_PORT", "587"))

    if not smtp_user or not smtp_password:
        return False, "SMTP credentials not set. Add smtp_user and smtp_password to .streamlit/secrets.toml or set SMTP_USER and SMTP_PASSWORD environment variables."

    msg = MIMEMultipart()
    msg["From"] = smtp_user
    msg["To"] = to_email
    msg["Subject"] = subject or f"OSR Analytics Report — {datetime.now().strftime('%Y-%m-%d %H:%M')}"

    msg.attach(MIMEText(f"OSR Analytics report attached (generated {datetime.now().strftime('%Y-%m-%d %H:%M')}).", "plain"))

    part = MIMEBase("application", "pdf")
    part.set_payload(pdf_bytes)
    encoders.encode_base64(part)
    part.add_header("Content-Disposition", "attachment", filename=f"osr_analytics_report_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf")
    msg.attach(part)

    try:
        with smtplib.SMTP(smtp_host, smtp_port) as server:
            server.starttls()
            server.login(smtp_user, smtp_password)
            server.sendmail(smtp_user, to_email, msg.as_string())
        return True, f"Report sent to {to_email}"
    except smtplib.SMTPAuthenticationError as e:
        return False, f"SMTP login failed. For Gmail, use an App Password if 2FA is enabled: {e}"
    except Exception as e:
        return False, str(e)
