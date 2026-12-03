from datetime import datetime, timezone

from fpdf import FPDF

SIMULATION_NOTICE = (
    "Use fictional inputs only. Default values are scenario examples. "
    "The exercise adds points using demonstration rules. "
    "These points cannot estimate disease risk, assess symptoms, or guide care."
)


def simulation_pdf(module, inputs, score):
    pdf = FPDF()
    pdf.set_title(f"{module} educational worksheet")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_fill_color(13, 33, 53)
    pdf.rect(0, 0, 210, 48, style="F")
    pdf.set_text_color(185, 230, 236)
    pdf.set_font("Helvetica", size=11)
    pdf.cell(0, 8, "FUTURE HEALTH PREDICTOR", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(244, 249, 251)
    pdf.set_font("Helvetica", "B", 20)
    pdf.multi_cell(0, 9, f"{module} educational worksheet", new_x="LMARGIN", new_y="NEXT")
    pdf.set_y(54)
    pdf.set_text_color(22, 43, 57)
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 7, SIMULATION_NOTICE, new_x="LMARGIN", new_y="NEXT")
    pdf.multi_cell(
        0, 7, f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}",
        new_x="LMARGIN", new_y="NEXT",
    )
    pdf.ln(4)
    for label, value in inputs.items():
        if isinstance(value, bool):
            value = "Yes" if value else "No"
        line = f"{label}: {value}".encode("latin-1", "replace").decode("latin-1")
        pdf.multi_cell(0, 7, line, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    pdf.multi_cell(0, 7, f"Simulation points: {score}")
    return bytes(pdf.output())
