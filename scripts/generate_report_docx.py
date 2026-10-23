from docx import Document
from pathlib import Path


def md_to_docx(md_path: str, docx_path: str):
    text = Path(md_path).read_text(encoding='utf-8')
    doc = Document()
    for line in text.splitlines():
        if line.strip().startswith('# '):
            doc.add_heading(line.strip().lstrip('# '), level=1)
        elif line.strip().startswith('## '):
            doc.add_heading(line.strip().lstrip('# '), level=2)
        else:
            doc.add_paragraph(line)
    doc.save(docx_path)


if __name__ == '__main__':
    md_to_docx('docs/PROJECT_REPORT.md', 'docs/PROJECT_REPORT.docx')
    print('Saved docs/PROJECT_REPORT.docx')
