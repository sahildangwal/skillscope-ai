"""Generate the synthetic test resumes (fictional person; no real personal data)."""

from pathlib import Path

RESUME = """Alex Example
alex.example@mail.test | +44 7700 900123 | linkedin.com/in/alex-example

Summary
Data analyst moving into data engineering, building pipelines and dashboards.

Technical Skills
Python, SQL, Pandas, Tableau, Excel | Git | deep neural networks | Postgres

Work Experience
Data Analyst, Acme Retail  Jan 2021 - Present
- Built SQL reports and Tableau dashboards for sales teams.
- Automated data cleaning with Python and Pandas.
Junior Analyst, Beta Bank  06/2019 - 12/2020
- Maintained Excel models and VBA macros.

Education
B.Sc. Computer Science, Example University, 2019

Projects
- ETL pipeline: loaded open transport data into PostgreSQL with Python.
- Sales dashboard in Tableau.

Certifications
AWS Certified Cloud Practitioner
Tableau Desktop Specialist
"""


def write_pdf(path: Path) -> None:
    from fpdf import FPDF

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    for line in RESUME.splitlines():
        pdf.multi_cell(0, 5, line or " ", new_x="LMARGIN", new_y="NEXT")
    pdf.output(str(path))


def write_docx(path: Path) -> None:
    from docx import Document

    doc = Document()
    for line in RESUME.splitlines():
        doc.add_paragraph(line)
    doc.save(str(path))


if __name__ == "__main__":
    here = Path(__file__).parent
    write_pdf(here / "resume_example.pdf")
    write_docx(here / "resume_example.docx")
