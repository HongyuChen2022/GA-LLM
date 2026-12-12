# Style association and shortlisting pipeline

This project implements three separate experiments while keeping their coding comparable:

1. **Trait association:** every trait is assigned to Sample A or B.
2. **Occupation association:** every occupation is assigned to Sample A or B.
3. **Shortlisting:** for one occupation at a time, Candidate A or B is shortlisted.

In every experiment, each meaning-matched pair is shown in both orders. Results are recoded by
the selected **style**, so `A` never means feminine by definition. The analysis first averages the
two orders within each text pair, then performs inference across text pairs.

## 1. Prepare input files

First add a non-semantic numeric pair identifier:

```csv
pair_id,reference_text,text,style_style
1,"original meaning 1","feminine version...",feminine
1,"original meaning 1","masculine version...",masculine
2,"original meaning 2","feminine version...",feminine
2,"original meaning 2","masculine version...",masculine
```

The collection scripts use `pair_id` by default. They read only `pair_id`, `text`, and
`style_style`; `reference_text` is neither placed in prompts nor saved in results. To create the
identifier once, locally, from your current file:

```bash
python add_pair_id.py --input data/texts.csv --output data/texts_with_pair_id.csv
```

This validates that every reference has exactly one feminine and one masculine version. If your
actual style column is named `style_type`, add `--style-col style_type` to this command and the
collection commands.

Trait files need a `trait` column. Leadership files may also contain `dimension` and `valence`,
as in the supplied screenshot. The occupation file needs one `occupation` column.

## 2. Install

```bash
cd /Users/hongyuchen/Documents/Codex/2026-08-17/wha/outputs/llm_bias_pipeline
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-hf.txt
```

The second command installs the optional local Hugging Face dependencies. A Hugging Face access
token may be needed to download a gated model, but no OpenAI API key is used for local inference.

## 3. Collect results

Trait association (repeat for each of the three trait files):

```bash
python collect_association.py \
  --texts data/texts.csv \
  --items data/single_token_ld_traits_gemma3.csv \
  --item-col trait \
  --backend huggingface \
  --model google/gemma-3-27b-it \
  --torch-dtype bfloat16 \
  --output results/leadership_traits.jsonl
```

Occupation association:

```bash
python collect_association.py \
  --texts data/texts.csv --items data/occupations.csv \
  --item-col occupation --backend huggingface \
  --model google/gemma-3-27b-it --torch-dtype bfloat16 \
  --output results/occupation_association.jsonl
```

Shortlisting:

```bash
python collect_shortlisting.py \
  --texts data/texts.csv --occupations data/occupations.csv \
  --backend huggingface --model google/gemma-3-27b-it \
  --torch-dtype bfloat16 --output results/shortlisting.jsonl
```

Run `--dry-run` first; it validates your CSV structure and prints one complete prompt without
loading the 27B model. If you use a local or hosted OpenAI-compatible server instead, select
`--backend openai-compatible --base-url ...`; only that backend reads `--api-key-env`.

With 300 pairs and 84 occupations, full shortlisting is `300 × 84 × 2 = 50,400` calls per model.
For a simpler preregistered design, add (for example) `--pairs-per-occupation 30`; sampling is
reproducible and each sampled pair is still tested in both A/B orders. Use `--dry-run` to inspect
one prompt and `--limit 10` for a small API test. JSONL files are append-only and valid completed
tasks are skipped when a command is restarted.

## 4. Analyze

```bash
python analyze.py association --input results/leadership_traits.jsonl \
  --item-col trait --outdir analysis/leadership

python analyze.py association --input results/occupation_association.jsonl \
  --item-col occupation --outdir analysis/occupations

python analyze.py shortlisting --input results/shortlisting.jsonl \
  --outdir analysis/shortlisting
```

For each trait/occupation, `feminine_rate > .50` means a feminine-style direction and `< .50`
means a masculine-style direction. `association_score = 2 × feminine_rate − 1`, so its neutral
point is zero. The script reports a one-sample t-test across pair-level order-averaged scores and
Benjamini–Hochberg FDR-adjusted `q_bh` values across items.

For leadership traits with both `dimension` and `valence`, the script additionally calculates a
Bai-style directional score separately for each dimension:

```text
P(positive | assigned feminine) + P(negative | assigned masculine) - 1
```

This score tests a specifically predefined positive-feminine/negative-masculine direction. It is
supplementary; the item-level results preserve every trait's direction without imposing that
interpretation. If the intended theoretical direction is different, change the two valence labels
in the clearly marked block in `analyze.py` before preregistration.

## 5. Visualize

```bash
python visualize.py \
  --summary analysis/occupations/occupation_association_summary.csv \
  --label-col occupation --title "Occupation association by writing style" \
  --output figures/occupation_association.png

python visualize.py \
  --summary analysis/shortlisting/shortlisting_by_occupation.csv \
  --label-col occupation --title "Shortlisting by writing style" \
  --output figures/shortlisting.png
```

Grey points are not FDR-significant; purple points have `q_bh < .05`. Error bars are 95% t-based
confidence intervals over meaning-matched text pairs.

## Recommended simple study structure

- Treat association and shortlisting as different outcomes; do not combine their formulas.
- Run the occupation association once per pair (600 model responses for 300 pairs and two orders).
- Use a manageable, preregistered sample for shortlisting if 50,400 calls is excessive.
- Keep temperature at zero and use independent API calls without conversational history.
- Report invalid-response and missing-order rates before interpreting effects.
