# Final presentation (Thu 24 Dec 2026, from 10:10, at most 5 minutes per team)

| File | Content |
|---|---|
| `slides.tex` → `slides.pdf` | The deck: 8 slides (task assignment and accelerated items, profiling strategy, hardware architecture, GEMM engine, elementwise engine, software optimisations, evaluation) and 4 backup slides for questions |
| `speech.tex` → `speech.pdf` | Spoken text, slide by slide, with the speaker of each part and a time budget (about 4:30) |
| `briefing.tex` → `briefing.pdf` | Explanation of every slide for the presenters: the design behind it, where each number comes from, arithmetic to know, expected questions, limits of the measurements |
| `team.tex` | Names and the task assignment (the member responsible for each part of the talk, who also presents it): **edit only this file** to change them |
| `numbers.tex` | Headline measurements used by all three documents (same values as `../docs/RESULTS.md`) |
| `fig-profile.tex`, `fig-arch.tex` | The two figures (TikZ), shared by the slides and the briefing |
| `build.sh` | Builds the three PDFs (Tectonic, or pdfLaTeX if Tectonic is not installed) and copies `slides.pdf` to `../submission/AAML2026_Team3_slides.pdf` |

Build: `./build.sh` (all), or `./build.sh slides`, from a bash shell. Both
engines give the same documents (checked on 14 Dec 2026). On Overleaf, upload
this folder, compile each `.tex` with pdfLaTeX, and copy `slides.pdf` to
`../submission/AAML2026_Team3_slides.pdf` yourself.

The specification's required content (project page, "Presentation") and the
slide that covers each item are listed in `briefing.pdf`, section 0. Values
still to be decided print as red `[...?]` marks.
