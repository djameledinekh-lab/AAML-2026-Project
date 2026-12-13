# Onboarding: what is left before the submission

For anyone (team member or coding agent) who opens this repository before the
submission deadline, **Thu 24 Dec 2026, 10:00**. State as of **14 Dec 2026**.
This file is a working document for the team: it is deleted in the last commit
before the merge into `main` (step 4), so it is not part of the submission.

## 1. Where the project stands

* **The design is finished and verified. Nothing in the hardware or the
  software needs to change.** Graded configuration (a clean clone, the
  `project.mk` distributed on Discord, no profiler) on the board: 5/5 golden
  tests PASS, 397,896,138 cycles for the 5 samples (about 79.6 M cycles or
  1.22 s per inference, 661x faster than the CPU template); timing met at
  65 MHz (WNS +0.211 ns). Details: [`docs/RESULTS.md`](docs/RESULTS.md).
* The work is on the branch **`feature/bert-npu-accelerator`**. `main` still
  holds the template and the profiler (`fa0d7dd`). **Only `main` counts**: the
  last commit on `main` is the submission time.
* The presentation is written and compiled (`presentation/`). The only thing
  missing in it is the task assignment: which member is responsible for each
  part of the talk. Until it is filled in, the PDFs show red `[member?]` marks.

## 2. What is left, in order

| # | Step | Who | When |
|---|---|---|---|
| 1 | Decide who is responsible for each part of the talk | both members | before step 2 |
| 2 | Fill in `presentation/team.tex`, rebuild the PDFs | anyone | before 24 Dec 10:00 |
| 3 | Check the `submission/` folder | anyone | after step 2 |
| 4 | Commit, push, delete this file, merge into `main` | anyone with write access | **before 24 Dec 10:00** |
| 5 | Upload the repository link and the slides to E3 | **one** member, once | **before 24 Dec 10:00** |
| 6 | Make the GitHub repository public | the repository owner | **after 24 Dec 10:00**, the same day |
| 7 | Rehearse the talk (at most 5 minutes) | both members | before 24 Dec 10:10 |

### Steps 1 and 2: task assignment

The specification ("Presentation") lists a *Task Assignment Table* as the
first required content and adds: "Each group member must present the part they
claimed responsibility for in the task assignment table." A team that does not
present loses 30 points. The table on slide 2 therefore has one row per part of
the talk, and the member responsible for a part also presents it:

| Part | Slides | Content | Macro in `team.tex` |
|---|---|---|---|
| 1 | 1–3 | opening, accelerated items, profiling strategy | `\SpeakerOne` |
| 2 | 4–6 | NPU hardware: architecture, GEMM engine, elementwise engine | `\SpeakerTwo` |
| 3 | 7–8 | kernel optimisations and the static plan, evaluation | `\SpeakerThree` |

With two members and three parts, one member takes two parts.

1. In `presentation/team.tex`, replace `\tbd{member}` in each of the three
   lines by `\MemberA` (Tomás Saura Martínez) or `\MemberB` (Djameledine Kacem
   Hadji). That file is the only one to edit: the slides, the speech and the
   briefing all take the names from it.
2. Rebuild, from a bash shell (Linux, macOS or WSL):

   ```
   cd presentation
   ./build.sh
   ```

   It uses Tectonic if it is installed and pdfLaTeX (TeX Live or MiKTeX)
   otherwise; both were checked on 14 Dec 2026 and give the same documents
   (slides 13 pages, briefing 6, speech 2). It writes `slides.pdf`,
   `briefing.pdf` and `speech.pdf` in `presentation/` and copies the slides to
   `submission/AAML2026_Team3_slides.pdf`.

   Without a local LaTeX installation: upload the `presentation/` folder to
   Overleaf, compile `slides.tex`, `briefing.tex` and `speech.tex` with
   pdfLaTeX (Overleaf's default), put the three PDFs back into `presentation/`
   and copy `slides.pdf` to `submission/AAML2026_Team3_slides.pdf` yourself.
3. Check: slide 2 of `slides.pdf`, the table at the top of `speech.pdf` and the
   slide table in section 0 of `briefing.pdf` show the names, and no red mark
   is left in any of the three PDFs.

### Step 3: the `submission/` folder

The specification asks for exactly two things on E3: "Submit your repo link and
slides to E3" (one submission per team, TA on Discord, 7 Dec 2026). The folder
holds those two files and nothing else:

```
submission/
├── repo-link.txt               one line: https://github.com/djameledinekh-lab/AAML-2026-Project
└── AAML2026_Team3_slides.pdf   the slides, a copy of presentation/slides.pdf made by build.sh
```

Check that the slides there are the current ones:
`cmp presentation/slides.pdf submission/AAML2026_Team3_slides.pdf` prints
nothing when the two files are identical. Both PDFs are committed.

The code itself is not uploaded: the TAs clone the repository, run
`make prog && make run` in `Platform/` with their `project.mk`, run their
evaluation script and record the metrics (specification, "Submission").

### Step 4: commit, push, merge into `main`

On the branch, after step 2:

```
git checkout feature/bert-npu-accelerator
git pull
git add presentation submission
git commit -m "Fill in the task assignment"
```

Then remove the working documents of the team, so that `main` holds only the
project: delete this file and the two notes that point to it (the line under
the title of `README.md` and the line under the title of `CLAUDE.md`):

```
git rm ONBOARDING.md
# edit README.md and CLAUDE.md: remove the line under the title that mentions ONBOARDING.md
git add README.md CLAUDE.md
git commit -m "Remove the team's working notes before the submission"
git push
```

Merge into `main` (or open a pull request on GitHub and merge it there):

```
git checkout main
git pull origin main
git merge --no-ff feature/bert-npu-accelerator
git push origin main
```

On GitHub, check that `main` shows the merge commit, and that its time is
before 24 Dec 10:00. **Do not push to `main` after 10:00**: the last commit on
`main` is taken as the submission time, so a later push would make the
submission late.

Optional, if a board is at hand: clone `main` into a new folder, copy the
distributed `project.mk` into `Platform/sw/`, then `make prog && make run` and
the menu key `t` (about 25 minutes for the bitstream and 20 for the five
tests). Expected: 5/5 PASS and the cycle counts of `docs/RESULTS.md`. This
check was done on 13 Dec 2026 on a clean clone of the same code.

### Step 5: E3

One member uploads, once for the team, before 10:00: the repository link
(`submission/repo-link.txt`) and `submission/AAML2026_Team3_slides.pdf`.

### Step 6: make the repository public

After 10:00 on 24 Dec, and not before (the specification asks to keep the
repository private until then): on GitHub, *Settings → General → Danger Zone →
Change repository visibility → Public*. The repository belongs to the personal
account `djameledinekh-lab`, so its owner has to do this. A repository that is
not public gets **0 points**.

### Step 7: rehearse

Thu 24 Dec 2026, talks from 10:10, at most 5 minutes per team.
`presentation/speech.pdf` is the spoken text (about 595 words, about 4:30, with
the hand-overs between parts); read it aloud twice with a timer. The text is a
script, not a requirement: rephrase freely, keep the numbers.

## 3. Where to find things

| What | Where |
|---|---|
| The slides | `presentation/slides.pdf`: 8 slides and 4 backup slides for questions (instruction set, full profile, timing per bitstream, verification) |
| The spoken text | `presentation/speech.pdf`: slide by slide, speaker of each part, timing |
| The explanation of every slide | `presentation/briefing.pdf`: §0 the presentation on one page (and which slide covers each required item), §1 the task and the rules behind the design, §2 slide by slide, §3 numbers and arithmetic without a calculator, §4 questions to expect with short answers, §5 limits of the measurements, §6 where everything is |
| The design | [`docs/DESIGN.md`](docs/DESIGN.md): §1 profiling, §2 hardware, §3 software, §4 correctness argument |
| The NPU, state machine by state machine | [`docs/gemm-npu-walkthrough.md`](docs/gemm-npu-walkthrough.md) (GEMM path), [`docs/ew-engine-walkthrough.md`](docs/ew-engine-walkthrough.md) (elementwise engine and row sums) |
| The software | [`docs/software-walkthrough.md`](docs/software-walkthrough.md): driver, the two required operators, static plan, fast kernels, host check |
| Every measured number | [`docs/RESULTS.md`](docs/RESULTS.md) (latency, profiles, simulation, host check, utilisation, timing) |
| Build, run, the assignment's rules, conventions | [`README.md`](README.md), [`CLAUDE.md`](CLAUDE.md) |
| Names, task assignment | `presentation/team.tex` |
| Headline numbers used by the presentation | `presentation/numbers.tex` |

Suggested reading for a presenter: `briefing.pdf` §0 and §2, then
`speech.pdf`, then the documents of the part they present:

* part 1 (profiling): `docs/DESIGN.md` §1, `docs/RESULTS.md` §2;
* part 2 (hardware): `docs/DESIGN.md` §2, `docs/gemm-npu-walkthrough.md`,
  `docs/ew-engine-walkthrough.md`;
* part 3 (software and evaluation): `docs/DESIGN.md` §3–4,
  `docs/software-walkthrough.md`, `docs/RESULTS.md` §1 and §5.

Everyone: `briefing.pdf` §4 (questions) and §5 (limits) before the talk.

## 4. If the design or the results change (not planned)

Any change to the hardware or the software must be checked again in order:
host check (`make -C Platform/sw/host check`, bit-exact), Verilator testbench
for RTL changes, a new bitstream with WNS >= 0, then a board run in the graded
configuration. Then update every place that shows the numbers:
`docs/RESULTS.md`, `README.md` ("Board result"), `presentation/numbers.tex`,
and the values typed in the text of `presentation/speech.tex` (slides 1 and 8)
and `presentation/briefing.tex` (§2 "Slide 8" and §3); rebuild the PDFs
(step 2). A search for the old value (for example `grep -rn 79.6 README.md docs
presentation`) finds them.
