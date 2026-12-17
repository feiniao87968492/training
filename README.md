# What the Record Reveals

**2027 MCM Training, Problem C — Scale, disclosure and influence in notable AI models.** [English paper (PDF)](paper/main.pdf) · [Measurement protocol](PROTOCOL.md) · [Model outputs](results/)

This is an analysis of the **contest snapshot**, not the current Epoch AI database. The 1,102 included records are notable models, not a census. The number of observed records varies by field. No live API or undisclosed data are needed.

## Reproduce

Use Python 3.10 and a current LaTeX distribution with `pdflatex`. Place the contest's `notable_ai_models(1950-2026).csv` and `Data_Dictionary.xlsx` at the repository root. Their SHA-256 hashes are in [the protocol](PROTOCOL.md). Original contest files are not redistributed here.

```sh
python -m pip install -r requirements.txt
python analysis/q12.py
python analysis/q3.py
python analysis/q4.py
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=paper paper/main.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=paper paper/main.tex
```

Run from the repository root. Q1--2 cover field-level disclosure and citation models; Q3 covers frontier classification, scale clusters and access interactions; Q4 covers time-ordered forecasts, token estimates and geographic accounting. Outputs are under `results/q12`, `results/q3`, and `results/q4`. Figures include their data and metadata. The policy memorandum and AI usage report are embedded in the PDF.

For an independent check with MATLAB R2024a, run `matlab -batch "addpath('analysis'); verify_scales"` from the same directory. It reads the original CSV and checks all 74 annual field counts, observed medians, eight central forecasts and eleven dense-model token estimates against the exported tables.
