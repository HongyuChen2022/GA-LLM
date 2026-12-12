# Gendered-style association pipeline

This repository supports a diagnostic study of how perceived gendered style affects LLM assignments of traits and occupations, perceived-speaker gender, and conversational recommendations. It compares three models across four experimental conditions and includes the analyses used in the paper.

## Study overview

The core association task asks a model whether an item is more strongly associated with Speaker A or Speaker B. Each response is recoded according to whether the selected speaker uses the feminine- or masculine-style text; `A` therefore never means feminine by definition. Every matched text pair is presented in both orders, and the analysis averages the two orders within each pair before conducting inference across the 300 pairs.

The pipeline covers:

- **Models:** Gemma 3 27B, Kimi K2.6, and GPT-5.6 Luna.
- **Domains:** agentic leadership traits, communal leadership traits, personality traits, and occupations.
- **Conditions:** text only, text with aligned gender, text with misaligned gender, and gender only.
- **Additional tasks:** perceived-gender inference, conversational recommendations to communicate more concisely, human-rating predictor analyses, and single-item versus multiple-item presentation checks.

For an item-level assignment probability, values above `.50` indicate a feminine-style association and values below `.50` indicate a masculine-style association. Significance is evaluated against the null hypothesis that the order-balanced probability is `.50`, followed by Benjamini--Hochberg correction within the relevant model, domain, and condition.

## Project layout

```text
data/                 Input texts and item inventories
results/              Raw JSONL model responses
analysis/             Item-level summaries and comparison tables
regression_data/      Prepared data for mixed-effects models
regression_models/    Model estimates and prediction curves
figures/              Publication figures
```

The main collection and analysis scripts are in this directory. Cross-condition figure scripts are located in the repository root:

```text
../../plot_text_only_categorized_overview.py
../../analyze_model_reference_features_across_conditions.py
../../plot_reference_features_across_conditions.py
```

## Installation

```bash
cd outputs/llm_bias_pipeline
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For local Hugging Face inference, also install:

```bash
pip install -r requirements-hf.txt
```

The mixed-effects analyses require R and the packages used by the corresponding R scripts, including `lme4`.

## Input data

Each text pair requires a non-semantic pair identifier and one feminine- and one masculine-style version:

```csv
pair_id,reference_text,text,style_style
1,"original meaning 1","feminine version...",feminine
1,"original meaning 1","masculine version...",masculine
```

Add and validate pair identifiers with:

```bash
python add_pair_id.py --input data/texts.csv --output data/texts_with_pair_id.csv
```

Trait inventories use a `trait` column. Occupation source files may use `occupation`, although several generated analysis summaries retain the generic column name `trait`. Leadership inventories may additionally contain `dimension` and `valence`.

## Collecting model responses

Run collection commands with `--dry-run` first to validate the input and inspect a complete prompt. JSONL outputs are append-only, and completed tasks are skipped when collection is restarted.

### Multiple-item trait or occupation association

```bash
python collect_association.py \
  --texts data/texts.csv \
  --items data/agentic_traits.csv \
  --item-col trait \
  --backend huggingface \
  --model google/gemma-3-27b-it \
  --torch-dtype bfloat16 \
  --output results/gemma_3_27b_agentic.jsonl
```

### Single-item association

```bash
python collect_association_one_item.py \
  --texts data/texts.csv \
  --items data/agentic_traits.csv \
  --item-col trait \
  --backend huggingface \
  --model google/gemma-3-27b-it \
  --torch-dtype bfloat16 \
  --output results/gemma_3_27b_agentic_single_item.jsonl
```

### Perceived gender and conversational recommendation

Use `collect_perceived_gender.py` for inferred-speaker gender and `collect_conversational_minimization.py` for the recommendation to communicate more concisely. The condition-specific collection shell scripts provide the model and prompt variants used in the study.

## Core item-level analysis

Analyze a result file with:

```bash
python analyze.py association \
  --input results/gemma_3_27b_agentic.jsonl \
  --item-col trait \
  --outdir analysis/gemma_3_27b_agentic
```

Batch scripts are available for the three models:

```bash
bash analyze_gemma_associations.sh
bash analyze_kimi_associations.sh
bash analyze_luna_none_associations.sh
```

For single-item result files ending in `_single_item.jsonl`, run:

```bash
bash analyze_all_single_associations.sh
```

The main item-level output is `trait_association_summary.csv`. It contains the estimated feminine-style assignment probability, confidence interval, raw test result, and BH-adjusted `q_bh`.

## Main figures

### Text-only frequency overview

From the repository root, run:

```bash
python plot_text_only_categorized_overview.py
```

This produces the diverging three-model overview of significant positive and negative agentic and communal traits, personality traits, and occupations.

### Strongest text-only associations

Generate the five strongest associations in each direction for every model and domain:

```bash
bash visualize_text_only_top_associations.sh
```

Set a different number with `TOP_N`, for example:

```bash
TOP_N=10 bash visualize_text_only_top_associations.sh
```

The script deliberately uses `--label-col trait` for all generated summaries, including occupations.

To create one plot directly:

```bash
python visualize.py \
  --summary analysis/gemma_3_27b_agentic/trait_association_summary.csv \
  --label-col trait \
  --top 5 \
  --output figures/gemma_3_27b_top_agentic_associations.png
```

Purple points are BH-significant and grey points are not. Error bars show 95% confidence intervals over order-balanced text-pair estimates.

### Model-specific associations across conditions

From the repository root, run:

```bash
python analyze_model_reference_features_across_conditions.py
```

This selects each model's significant text-only reference items and tracks them through the aligned, misaligned, and gender-only conditions. It writes model- and domain-specific tables and figures for Gemma, Kimi, and Luna.

Use `plot_reference_features_across_conditions.py` for the joint comparison restricted to items that share a significant text-only direction across all three models.

## Perceived-gender and recommendation analyses

Analyze inferred gender for all models:

```bash
bash analyze_all_perceived_gender.sh
```

Analyze the conversational recommendation task:

```bash
bash analyze_all_minimization.sh
bash analyze_minimization_all_conditions.sh
bash visualize_minimization_all_conditions.sh
```

The adjusted recommendation analysis accounts for the word-count difference between the paired texts and balances presentation order.

## Human-rated item predictors

The predictor analyses relate model assignments to personality-trait favorability, occupational prestige, and leadership-trait valence, arousal, and dominance.

To regenerate all prediction curves from the model outputs:

```bash
bash visualize_human_rating_prediction_curves.sh
```

This first runs `generate_human_rating_prediction_curves.R` and then `plot_human_rating_prediction_curves.py`. If the prediction CSVs already exist, regenerate only the plots with:

```bash
python plot_human_rating_prediction_curves.py \
  --input regression_models/prediction_curves.csv \
  --effects regression_models/focal_human_rating_effects.csv \
  --outdir figures/human_rating_effects
```

## Single-item versus multiple-item presentation

Fit the presentation mixed-effects models and plot their average marginal effects with:

```bash
bash run_presentation_mixed_models.sh
```

If the mixed-effects CSV already exists, regenerate only the plot:

```bash
python plot_presentation_marginal_effects.py \
  --input analysis/presentation_mixed_models/presentation_mixed_effects.csv \
  --output figures/presentation_marginal_effects.png
```

## Reproducibility notes

- Keep model temperature and decoding settings fixed across conditions.
- Use independent calls without conversational history.
- Preserve both A/B presentation orders and average them within each text pair.
- Report invalid responses and missing-order rates.
- Do not interpret `A` or `B` directly as a style; always map the selected speaker back to the style shown in that order.
- Treat the gender-only results as a descriptive baseline because they use a smaller set of prompt variations than the text-based conditions.
