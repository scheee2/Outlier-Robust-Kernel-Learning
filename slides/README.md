# Slides: 20-minute talk

Beamer deck (16:9) styled after the poster: same palette, fonts, RPI and TRAIL logos, uppercase section titles with a gold rule.

- `slides.tex`: the deck (23 pages: title, roadmap, 4 parts with a divider slide each for the speaker hand-off, references, thank-you).
- `beamerthemeposter.sty`: theme (colors, title bar, callouts, divider slides).
- `slides.pdf`: compiled deck. `slides_notes.pdf`: same deck with talking points under each slide.
- `figures/`: logos and the two poster figures. `data/`: summary tables for the pgfplots charts, computed from the November result CSVs (`agnostic_all.csv`, `d_sweep_all.csv`).

Edit speaker names at the top of `slides.tex` (`\speakerA` ... `\speakerD`, `\groupnames`).

Build: `latexmk -pdf slides`. Notes version: `pdflatex -jobname=slides_notes "\def\withnotes{}\input{slides}"` (run twice).
