# Final presentation (Thu 24 Dec 2026, from 10:10, at most 5 minutes per team)

| File | Content |
|---|---|
| `slides.tex` → `slides.pdf` | The deck: 8 slides (task assignment and accelerated items, profiling strategy, hardware architecture, GEMM engine, elementwise engine, software optimisations, evaluation) and 4 backup slides for questions |
| `team.tex` | Names and the task assignment (the member responsible for each part of the talk, who also presents it) |
| `numbers.tex` | Headline measurements used by the slides (same values as `../docs/RESULTS.md`) |
| `fig-profile.tex`, `fig-arch.tex` | The two figures (TikZ) |
| `build.sh` | Builds `slides.pdf` (Tectonic, or pdfLaTeX if Tectonic is not installed) and copies it to `../submission/AAML2026_Team3_slides.pdf` |

Build: `./build.sh` from a bash shell. Both engines give the same document
(checked on 14 Dec 2026). On Overleaf, upload this folder, compile `slides.tex`
with pdfLaTeX, and copy `slides.pdf` to
`../submission/AAML2026_Team3_slides.pdf`.

The deck follows the content the specification asks for (project page,
"Presentation"): task assignment table and accelerated items (slide 2),
software profiling strategy (3) and hardware architecture (4), NPU details
(5, 6) and kernel optimisations (7), evaluation: accuracy, latency and
hardware utilisation (8).
