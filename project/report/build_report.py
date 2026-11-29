"""Build the project report (.docx) from the analysis results.

Usage (from the repository root, with the project venv active):
    python project/report/build_report.py
then refresh the table of contents and export a PDF with the system Python:
    /usr/bin/python3 project/report/finalize_docx.py project/report/<draft>.docx project/report/<final>.docx project/report/<final>.pdf

Every number in the text comes from results/summary.json or results/tables/*.csv,
which the notebooks in project/notebooks write.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from docx_builder import Report  # noqa: E402
from report_helpers import ROOT, SUMMARY as S, Registry, fig, num, pct, pval, sig, table  # noqa: E402

TEMPLATE = ROOT / "examples" / "03_statapult-mm-launch-factorial.docx"
DRAFT = ROOT / "report" / "secom-doe-report_draft.docx"

R = Registry()
import appendix_plan  # noqa: E402  (registers every appendix table and figure in order)
appendix_plan.register(R)
import sections  # noqa: E402


def main():
    rep = Report(TEMPLATE)
    rep.cover("Design & Analysis of Experimentation:\nFactorial and response surface study of a\nmachine-learning wafer-fault detector",
              "December 2026", "Sulaiman Malik and Julianne Khademian", "Academic year 2026-2027")
    rep.toc("1-2")
    sections.write_body(rep, R)
    missing = R.uncited()
    if missing:
        print("WARNING: appendix items not cited in the body:", ", ".join(missing))
    appendix_plan.write_appendix(rep, R)
    rep.save(DRAFT)
    print(f"wrote {DRAFT}")


if __name__ == "__main__":
    main()
