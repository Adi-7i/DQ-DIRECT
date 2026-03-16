import os
import uuid

from app.core.config import get_settings
from app.schemas.research import LongFormReport
from app.services.research.pdf_export import PDFExportService


def test_pdf_export_generation() -> None:
    """Verify offline PDF document assembly yields a safely formatted filepath."""
    settings = get_settings()
    # Replace default exports with testing /tmp dir to avoid polluting local artifacts
    settings.PDF_EXPORT_DIR = "/tmp/dq_test_exports"

    exporter = PDFExportService(settings)

    report = LongFormReport(
        title="Test Title",
        abstract="Test Abstract",
        research_summary="Test Summary",
        key_findings=["Finding A"],
        comparative_analysis="Analysis",
        limitations=[],
        future_directions=[],
        references=[]
    )

    query_id = str(uuid.uuid4())
    pdf_path = exporter.generate(report, query_id)

    assert pdf_path is not None
    assert pdf_path.startswith(os.path.abspath(settings.PDF_EXPORT_DIR))
    assert pdf_path.endswith(".pdf")

    # Cleanup memory dir constraint
    if os.path.exists(pdf_path):
        os.remove(pdf_path)
