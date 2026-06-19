"""PDF report generation service."""

from datetime import datetime, timezone
from pathlib import Path

from fpdf import FPDF

from ..config import CLASS_NAMES


def generate_report(
    scan_id: str,
    prediction: str,
    confidence: float,
    class_probabilities: dict[str, float],
    heatmap_path: str | None = None,
    output_path: str = "",
) -> str:
    """Generate a PDF report for a scan prediction."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    # Header
    pdf.set_font("Helvetica", "B", 20)
    pdf.cell(0, 15, "Lung Fibrosis Detection Report", new_x="LMARGIN", new_y="NEXT", align="C")

    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(128, 128, 128)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    pdf.cell(0, 8, f"Generated: {timestamp}", new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.cell(0, 6, f"Scan ID: {scan_id}", new_x="LMARGIN", new_y="NEXT", align="C")

    # Disclaimer
    pdf.ln(5)
    pdf.set_fill_color(255, 243, 205)
    pdf.set_text_color(133, 100, 4)
    pdf.set_font("Helvetica", "B", 9)
    pdf.cell(
        0, 10,
        "DISCLAIMER: This tool is for research and educational purposes only."
        " It is NOT a substitute for professional medical diagnosis.",
        new_x="LMARGIN", new_y="NEXT", align="C", fill=True,
    )

    # Results
    pdf.ln(10)
    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 12, "Results", new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "", 13)
    color = (220, 53, 69) if prediction == "Fibrosis" else (40, 167, 69)
    pdf.set_text_color(*color)
    pdf.cell(0, 10, f"Prediction: {prediction}", new_x="LMARGIN", new_y="NEXT")

    pdf.set_text_color(0, 0, 0)
    pdf.cell(0, 10, f"Confidence: {confidence:.1%}", new_x="LMARGIN", new_y="NEXT")

    # Class probabilities
    pdf.ln(5)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, "Class Probabilities", new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "", 11)
    for name in CLASS_NAMES:
        prob = class_probabilities.get(name, 0.0)
        pdf.cell(60, 8, f"  {name}:", new_x="RIGHT")
        pdf.cell(0, 8, f"{prob:.1%}", new_x="LMARGIN", new_y="NEXT")

    # Heatmap image
    if heatmap_path and Path(heatmap_path).exists():
        pdf.ln(10)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 10, "Grad-CAM Heatmap", new_x="LMARGIN", new_y="NEXT")
        pdf.image(heatmap_path, x=30, w=150)

    # Footer
    pdf.ln(15)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(128, 128, 128)
    pdf.cell(
        0, 6,
        "Powered by EfficientNet-B3 | Not for clinical diagnosis",
        new_x="LMARGIN", new_y="NEXT", align="C",
    )

    pdf.output(output_path)
    return output_path
