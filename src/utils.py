from fpdf import FPDF

def load_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def generate_summary_pdf(df, output_path: str):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    pdf.cell(200, 10, txt="Recruiter Summary", ln=True, align="C")

    for _, row in df.iterrows():
        pdf.cell(200, 10, txt=f"Candidate: {row['name']} | Score: {row['final_score']:.2f}", ln=True)

    pdf.output(output_path)
