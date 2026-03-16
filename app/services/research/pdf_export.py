import os
import uuid
from datetime import datetime

import structlog
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

from app.core.config import Settings
from app.schemas.research import LongFormReport

logger = structlog.get_logger()

class PDFExportService:
    """
    Generates an academic-grade PDF artifact from the localized LongFormReport schema.
    Utilizes system-independent reportlab to map purely offline without external dependencies.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.export_dir = settings.PDF_EXPORT_DIR
        # Ensure dir exists safely
        os.makedirs(self.export_dir, exist_ok=True)

    def generate(self, report: LongFormReport, query_id: str | uuid.UUID) -> str | None:
        """
        Synchronously builds the entire PDF structure and returns the absolute local path.
        Returns None if generation fails completely.
        """
        try:
            filename = f"DQ_Research_{query_id}_{datetime.now().strftime('%Y%m%d%H%M')}.pdf"
            filepath = os.path.abspath(os.path.join(self.export_dir, filename))

            doc = SimpleDocTemplate(filepath, pagesize=letter,
                                  rightMargin=72, leftMargin=72,
                                  topMargin=72, bottomMargin=18)

            styles = getSampleStyleSheet()
            styles.add(ParagraphStyle(name='TitleStyle', fontSize=24, alignment=TA_CENTER, spaceAfter=20))
            styles.add(ParagraphStyle(name='HeaderStyle', fontSize=14, spaceAfter=10, spaceBefore=15))
            styles.add(ParagraphStyle(name='Justify', alignment=TA_JUSTIFY, spaceAfter=8))
            styles.add(ParagraphStyle(name='CitationItem', fontSize=10, leftIndent=20, spaceAfter=5))

            Story = []

            # 1. Title Page elements
            Story.append(Spacer(1, 100))
            Story.append(Paragraph(report.title, styles['TitleStyle']))
            Story.append(Spacer(1, 30))
            Story.append(Paragraph("Deep Query (DQ) Intelligence Report", styles['Normal']))
            Story.append(Paragraph(f"Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}", styles['Normal']))
            Story.append(PageBreak())

            # 2. Abstract
            Story.append(Paragraph("Abstract", styles['HeaderStyle']))
            Story.append(Paragraph(report.abstract, styles['Justify']))

            # 3. Research Summary
            Story.append(Paragraph("Research Summary", styles['HeaderStyle']))
            Story.append(Paragraph(report.research_summary, styles['Justify']))

            # 4. Key Findings
            Story.append(Paragraph("Key Findings", styles['HeaderStyle']))
            for finding in report.key_findings:
                Story.append(Paragraph(f"• {finding}", styles['Justify']))

            # 5. Comparative Analysis
            Story.append(Paragraph("Comparative Analysis", styles['HeaderStyle']))
            Story.append(Paragraph(report.comparative_analysis, styles['Justify']))

            # 6. Limitations & Future Directions
            Story.append(Paragraph("Methodological Limitations", styles['HeaderStyle']))
            for limit in report.limitations:
                Story.append(Paragraph(f"• {limit}", styles['Justify']))

            Story.append(Paragraph("Future Directions", styles['HeaderStyle']))
            for direction in report.future_directions:
                Story.append(Paragraph(f"• {direction}", styles['Justify']))

            Story.append(PageBreak())

            # 7. References
            Story.append(Paragraph("References", styles['HeaderStyle']))
            for ref in report.references:
                Story.append(Paragraph(ref.formatted_citation, styles['CitationItem']))

            # Build and wrap the buffer
            doc.build(Story)
            logger.info("pdf_generated_successfully", path=filepath)

            return filepath

        except Exception as e:
            logger.error("pdf_generation_failed", error=str(e), query_id=str(query_id))
            return None
