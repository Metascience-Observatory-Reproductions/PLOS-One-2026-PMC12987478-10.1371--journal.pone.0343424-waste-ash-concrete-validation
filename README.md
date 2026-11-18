# Reproducing data in "Machine learning driven optimization of biomedical waste ash concrete for sustainable construction" with a random number generator

**Summary**

- All 20 cells of the two mix-design input columns of Table 4 ("External validation results"),
  Cement (kg/m3) and Biomedical waste ash (kg/m3), equal the first 20 draws of NumPy's legacy
  generator after `np.random.seed(42)`, cut off at the printed decimals.
- The recipe is two calls in a row: `np.random.uniform(200, 500, 10)` for cement, then
  `np.random.uniform(0, 100, 10)` for biomedical waste ash (BMWA).
- The paper presents these rows as an external dataset: "The external validation dataset was
  obtained from an independent peer-reviewed source that was not used during model training".
  It does not say that any values were simulated or randomly generated.
- 7 of the 10 cement values and 3 of the 10 BMWA values lie outside the range of the paper's own
  600-row training dataset (S1 File), and the two columns correlate positively (+0.70) where the
  training data correlate negatively (−0.87).

**Paper.** George C, Chandra SS, Topalakatti PM, R. V, Patil S, Alaneme GU. "Machine learning
driven optimization of biomedical waste ash concrete for sustainable construction." *PLOS One*
2026; 21(3): e0343424. [doi:10.1371/journal.pone.0343424](https://doi.org/10.1371/journal.pone.0343424) ·
[Europe PMC](https://europepmc.org/article/PMC/PMC12987478).

**Table.** Table 4, "External validation results", in section 3.12 "External validation": 10 rows
with four inputs (Cement, Biomedical waste ash, Fine aggregate, Coarse aggregate, all kg/m3) and
three model outputs (Predicted CS, TS and FS at 28 days, MPa). The paper trains Random Forest,
SAINT, TabNet and ensemble models on a literature-derived database of 600 mixes (S1 File,
"Biomedical waste ash dataset 600") and uses Table 4 to test them on new data. Section 3.12 says:

- "The external validation dataset was obtained from an independent peer-reviewed source that was
  not used during model training, ensuring complete separation from the training dataset."
- "The external validation data set contained a variety of new combinations of inputs, including
  Cement (kg/m³), Biomedical Waste Ash (kg/m³), Fine Aggregate (kg/m³), and Coarse Aggregate
  (kg/m³), none of which had been included in developing the predictive model."
- "the data lie near the center of the normalized feature space of the training data and
  therefore are being interpolated over."

The caption of Fig 1, "Methodology of the study" (Phase 2), says validation used "external literature-derived
datasets not used during training". The source of the external dataset is not cited in section
3.12. The Data Availability statement reads "All relevant data are within the paper and its
Supporting Information files."

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Finding

Every Cement and BMWA cell of Table 4 is reproduced by:

```python
import numpy as np
np.random.seed(42)
cement = np.random.uniform(200, 500, 10)   # "Cement (kg/m3)", rows 1-10
bmwa   = np.random.uniform(0, 100, 10)     # "Biomedical waste ash (kg/m3)", rows 1-10
```

- Cement values are uniform draws between 200 and 500 kg/m3; BMWA values are uniform draws
  between 0 and 100 kg/m3. Both columns follow the table's row order.
- The two columns are consecutive: cement takes draws 1–10 and BMWA draws 11–20 of one stream.
- Each printed value is the generated value truncated (not rounded) at the printed number of
  decimals. Rounding would reproduce only 11 of the 20 cells.
- Fine aggregate (636) and coarse aggregate (1147) are the same in all 10 rows, and equal the
  constant values of the training dataset (see *Supporting observations*).
- The paper does not say the values were simulated.

Run `python replay.py`. It prints:

    20 of 20 Table 4 cells reproduced (Cement and Biomedical waste ash, 10 rows each).

### Published vs generated values

Table 4 of the paper, the two reproduced columns. "Published" is the printed value and
"generated" is the output of the script above truncated at the printed decimals; `compare.csv` has
the unrounded values and the difference. All 20 pairs are identical.

<table>
  <thead>
    <tr>
      <th rowspan="2">Row</th>
      <th colspan="2">Cement (kg/m3)</th>
      <th colspan="2">Biomedical waste ash (kg/m3)</th>
    </tr>
    <tr>
      <th>published</th><th>generated</th>
      <th>published</th><th>generated</th>
    </tr>
  </thead>
  <tbody>
    <tr><td align="center">1</td><td align="right">312.3620</td><td align="right">312.3620</td><td align="right">2.05844</td><td align="right">2.05844</td></tr>
    <tr><td align="center">2</td><td align="right">485.2142</td><td align="right">485.2142</td><td align="right">96.99098</td><td align="right">96.99098</td></tr>
    <tr><td align="center">3</td><td align="right">419.5981</td><td align="right">419.5981</td><td align="right">83.24426</td><td align="right">83.24426</td></tr>
    <tr><td align="center">4</td><td align="right">379.5975</td><td align="right">379.5975</td><td align="right">21.23391</td><td align="right">21.23391</td></tr>
    <tr><td align="center">5</td><td align="right">246.8055</td><td align="right">246.8055</td><td align="right">18.18249</td><td align="right">18.18249</td></tr>
    <tr><td align="center">6</td><td align="right">246.7983</td><td align="right">246.7983</td><td align="right">18.34045</td><td align="right">18.34045</td></tr>
    <tr><td align="center">7</td><td align="right">217.4250</td><td align="right">217.4250</td><td align="right">30.4242</td><td align="right">30.4242</td></tr>
    <tr><td align="center">8</td><td align="right">459.8528</td><td align="right">459.8528</td><td align="right">52.47564</td><td align="right">52.47564</td></tr>
    <tr><td align="center">9</td><td align="right">380.3345</td><td align="right">380.3345</td><td align="right">43.19450</td><td align="right">43.19450</td></tr>
    <tr><td align="center">10</td><td align="right">412.4217</td><td align="right">412.4217</td><td align="right">29.12291</td><td align="right">29.12291</td></tr>
  </tbody>
</table>

## Supporting observations (`python checks.py`)

`checks.py` compares Table 4 with the S1 File. It reads `sources/pone.0343424.s001.xlsx` if
present (from the PMC Open Access bucket) and otherwise uses the S1 statistics recorded in the
script.

1. **Range.** Table 4 cement runs from 217.43 to 485.21 kg/m3; the 600 training mixes run from
   310.99 to 381.64. 7 of 10 rows are outside (3 below, 4 above). Table 4 BMWA runs from 2.06 to
   96.99 kg/m3 against 2.00 to 50.54 in S1; 3 of 10 rows are above. Only 3 of 10 rows have both
   inputs inside the training range. The text says the external data "lie near the center of the
   normalized feature space of the training data".
2. **Aggregates.** Fine aggregate is 636 and coarse aggregate 1147 kg/m3 in all 10 Table 4 rows
   and in all 600 S1 rows.
3. **Cement–BMWA relationship.** In S1, cement and BMWA (kg/m3) correlate at −0.87; BMWA % with
   cement at −0.93 and with BMWA kg/m3 at +0.96, the two figures the paper reports. In Table 4,
   cement and BMWA correlate at +0.70.
4. **Predicted strengths.** The mean predicted CS is 31.8313 MPa (the text says "approximately
   31.84 MPa"), with a spread of 0.063 MPa. Predicted CS and FS fall as cement rises (r −0.990
   for both) and predicted TS rises (r +0.991). A linear fit on cement and BMWA leaves a largest
   residual of 0.00544 MPa (CS), 0.00041 (TS) and 0.00018 (FS). In S1, cement and 28-day CS
   correlate at +0.85.
5. **Printed precision.** Cement is printed with 4 decimals (7 significant digits). BMWA is
   printed with 5 decimals except rows 1 and 7 (`2.05844`, `30.4242`), which have one digit
   fewer. Trailing zeros are printed (`312.3620`, `217.4250`, `43.19450`). Every printed digit
   agrees with the generated value.

## Not explained

- **Predicted CS, TS and FS.** No indexed generator reproduces these three columns
  (`screen/table4_predicted_out/`). The paper presents them as model predictions. Their near-linear
  dependence on the two generated inputs (observation 4) is consistent with model outputs computed
  from those inputs; the trained models are not available to check this.
- **Fine and coarse aggregate.** These are constants equal to the training data's constants and
  are not drawn from the stream.
- **The training dataset.** The S1 File (600 rows, 15 columns) was screened in full against every
  indexed generator and seed; nothing was found (`screen/S1_out/`).
- **Printed precision.** Why rows 1 and 7 of the BMWA column print one decimal fewer than the
  other rows is not explained; truncation at the printed decimals reproduces both.

## Open checks

- Identify the "independent peer-reviewed source" of the external validation dataset, which
  section 3.12 does not cite, and compare its mix proportions with Table 4.
- Ask whether the authors' code (not deposited) contains `np.random.seed(42)` followed by
  `np.random.uniform(200, 500, 10)` and `np.random.uniform(0, 100, 10)`.
- No earlier version (preprint, thesis or conference paper) of this work was found or searched
  for beyond the article itself.

## Technical notes

- `np.random.uniform(low, high, n)` with the legacy global generator returns
  `low + (high - low) * random_sample()`. `replay.py` asserts that both forms give identical
  arrays for these 20 draws.
- The screen's kit (below) claims 19 of the 20 cells: it fitted the BMWA block from stream
  position 11 and set the row 1 BMWA cell (position 10) aside. `replay.py` reproduces that cell
  too (`2.0584494…` truncated to `2.05844`).
- MATLAB's `rng(42)` followed by `rand` gives the same doubles as NumPy's `RandomState(42)`, so
  the kit's `replay.m` reproduces the same values; the paper's models (Random Forest, SAINT,
  TabNet) suggest Python, so the recipe above is written in NumPy.

## Status

- Found with `rngdetect` version 0.1.0 (Europe PMC table screen, 2026-11-08).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- This repository documents a reproducible numerical match and does not establish how or why the
  values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Opus 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | Table 4, column 'Cement(kg/m3)' | `np.random.seed(42)`, then `200 + 300 * np.random.random_sample(10)` | `rng(42)`, then `200 + 300 * rand(10, 1)` | 0–9 | 10 of 10 |
| F1B2 | Table 4, column 'Biomedical waste ash (kg/m3)' | `np.random.seed(42)`, then `0 + 100 * np.random.random_sample(20)` | `rng(42)`, then `0 + 100 * rand(20, 1)` | 11–19 | 9 of 9 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **MATLAB.** `rng(seed); rand` gives the same stream as NumPy's `RandomState(seed).random_sample`;
  `rng('default')` is seed 5489. `replay.m` runs in MATLAB and in GNU Octave (Octave loads the
  MT19937 state file).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | the paper, the values, the generating recipe, checks, what is not explained, status |
| `table4_external_validation.csv` | Table 4 of the paper, all 10 rows and 7 columns, transcribed from the article XML |
| `replay.py` | regenerates the Cement and BMWA columns with NumPy and compares every cell; writes `compare.csv`; exits non-zero on any mismatch |
| `checks.py` | consistency checks against the S1 training dataset that need no generator |
| `compare.csv` | published value, generated value (the generator's exact output) and diff (published − generated), written by `replay.py` |
| `screen/` | CSVs given to `rngdetect screen` (S1 File, Table 4 predicted columns) and its output (no hits) |
| `requirements.txt` | `numpy` |
| `sources/` | the S1 File downloaded from the PMC Open Access bucket, for local reference; not committed (see `.gitignore`) |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, `replay.m` (MATLAB/Octave), and the `compare.csv` they write |

## Run

    pip install -r requirements.txt
    python replay.py
    python checks.py
    cd rngdetect_replay_kit && python replay.py && octave --no-gui --quiet replay.m

**Funding stated** (Funding). "The author(s) received no specific funding for this work."
