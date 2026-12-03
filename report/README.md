# Final Report (`AAI-521 Group 1 / Team 01`)

Final APA 7th Edition technical report for **Old Photo Restoration Studio**, prepared for **AAI-521: Applied Computer Vision for AI** (MS-AAI, University of San Diego, instructed by Rajesh Soni, M.S.) and submitted **December 6, 2026** by **Diaesh Antony, N L N Sai Krishna Akula, and Ashok Bhairwal**.

## Files

| File | Description |
|---|---|
| `Team01_FinalReport.pdf` | Compiled 23-page APA 7 submission PDF (1-page Cover, 1-page Abstract, 9-page 12 pt double-spaced Written Body [10 written pages with Abstract], 1-page References, and Appendices A–C) |
| `Team01_FinalReport.tex` | LaTeX source using the `apa7` class (`man`, `12pt`, `floatsintext`, `biblatex`) |
| `references.bib` | BibLaTeX/APA bibliography containing all 11 cited references with verified DOIs |

## Building from Source

From inside the `report/` directory (figures are read from `../results/figures/`):

```bash
pdflatex -interaction=nonstopmode Team01_FinalReport.tex
biber Team01_FinalReport
pdflatex -interaction=nonstopmode Team01_FinalReport.tex
pdflatex -interaction=nonstopmode Team01_FinalReport.tex
```
