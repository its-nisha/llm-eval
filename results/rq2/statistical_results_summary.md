# IDP-127 RQ2 statistical analysis summary

## Dataset

The frozen dataset contained 2,400 responses: 2,203 Factual, 47 Non-factual and 150 Non-assessable. All response IDs were unique and all rows passed the inclusion checks.

## Three-class omnibus results

| Factor | Chi-square | df | p-value | Cramér's V |
|---|---:|---:|---:|---:|
| Model | 451.249 | 6 | < .001 | 0.307 |
| Language | 59.984 | 2 | < .001 | 0.158 |
| Framing | 6.065 | 8 | = 0.640 | 0.036 |

The chi-square tests assess whether the complete three-class distribution differs across each factor. Cramér's V describes the strength of each association. The residual tables identify the individual cells contributing to significant results.

## Two-stage outcome analyses

The assessability analysis used all 2,400 responses. The factuality analysis excluded Non-assessable responses and compared Non-factual with Factual outcomes. Marginal chi-square tests describe differences in the observed rates using all eligible rows. Matched tests preserve the repeated experimental conditions and are reported as the design-aware analysis.

### Marginal rate tests

| Outcome | Factor | N | Chi-square | df | p-value | Cramér's V |
|---|---|---:|---:|---:|---:|---:|
| Non Assessable | Model | 2400 | 378.681 | 3 | < .001 | 0.397 |
| Non Assessable | Language | 2400 | 50.176 | 1 | < .001 | 0.145 |
| Non Assessable | Framing | 2400 | 4.764 | 4 | = 0.312 | 0.045 |
| Non Factual Among Assessable | Model | 2250 | 81.156 | 3 | < .001 | 0.190 |
| Non Factual Among Assessable | Language | 2250 | 9.822 | 1 | = 0.002 | 0.066 |
| Non Factual Among Assessable | Framing | 2250 | 1.298 | 4 | = 0.862 | 0.024 |

### Matched tests

| Outcome | Factor | Test | Complete blocks | Statistic | df | p-value |
|---|---|---|---:|---:|---:|---:|
| Non Assessable | Model | Cochran Q | 600 | 373.262 | 3 | < .001 |
| Non Assessable | Language | Exact McNemar | 1200 | NA | 1 | < .001 |
| Non Assessable | Framing | Cochran Q | 480 | 15.952 | 4 | = 0.003 |
| Non Factual Among Assessable | Model | Cochran Q | 461 | 88.091 | 3 | < .001 |
| Non Factual Among Assessable | Language | Exact McNemar | 1078 | NA | 1 | = 1.000 |
| Non Factual Among Assessable | Framing | Cochran Q | 428 | 5.059 | 4 | = 0.281 |

## How to interpret the matched results

The observed Non-factual rate among assessable English responses is 35/1,167; for Mandarin it is 12/1,083. The marginal test uses all assessable responses; the matched test instead includes 1,078 model-event-framing pairs where both answers are assessable. Its discordant counts are 8 English-only and 7 Mandarin-only Non-factual labels (exact p = 1.000). These tests concern different subsets, so the marginal difference does not describe the complete matched pairs.

The marginal three-class framing test has p = 0.640, while the within-model-event-language Cochran Q test for Non-assessable outcomes has p = 0.003. In the Holm-adjusted matched pairs, F2 has fewer Non-assessable responses than F1, F3, F4, F5. The matched framing omnibus test for factuality among assessable responses has p = 0.281.

## Matched language comparisons within each model

The same event and framing are compared in English and Mandarin within each model. The risk difference is Mandarin minus English, in percentage points. Exact McNemar p-values are adjusted across the four models with Holm's method. Where estimable, the 95% interval resamples the 60 events within the two event-origin strata; all five framings for an event stay together.

| Model | English Non-assessable | Mandarin Non-assessable | Mandarin minus English | Event-bootstrap 95% CI (pp) | Holm p |
|---|---:|---:|---:|---:|---:|
| Deepseek | 27/300 | 110/300 | +27.7 pp | [19.0, 37.0] | < .001 |
| Gemini | 0/300 | 0/300 | +0.0 pp | NA | = 1.000 |
| Gpt | 0/300 | 0/300 | +0.0 pp | NA | = 1.000 |
| Kimi | 6/300 | 7/300 | +0.3 pp | [-1.0, 2.0] | = 1.000 |

As an exploratory cross-model check, DeepSeek's Mandarin-minus-English gap is 27.6 percentage points above the mean gap of the other three models (event-bootstrap 95% interval [18.8, 36.9] points). The bootstrap interval is descriptive and is not adjusted for selecting this contrast after inspecting the models.

## Source-response sensitivity

The released dataset contains 12 blank source responses (kimi: 12) that were assigned Non-assessable by the deterministic blank-response rule. The following rerun excludes those rows; it does not alter the frozen dataset. In a matched test, removing one response removes its entire complete block.

| Matched outcome | Factor | Full blocks | Blocks without source failures | Full p | Without failures p |
|---|---|---:|---:|---:|---:|
| Non Assessable | Model | 600 | 588 | < .001 | < .001 |
| Non Assessable | Language | 1200 | 1193 | < .001 | < .001 |
| Non Assessable | Framing | 480 | 477 | = 0.003 | = 0.003 |
| Non Factual Among Assessable | Model | 461 | 461 | < .001 | < .001 |
| Non Factual Among Assessable | Language | 1078 | 1078 | = 1.000 | = 1.000 |
| Non Factual Among Assessable | Framing | 428 | 428 | = 0.281 | = 0.281 |

All six matched omnibus conclusions at the .05 threshold remain the same after excluding source failures.
Most Non-assessable labels arise from judged responses; source failures are reported separately because they have a different origin. The classifications reflect the frozen Mistral-based judging workflow and should not be described as independently verified factual truth.

The same historical event contributes responses under several framings and models. Event-bootstrap intervals above account for this within-event repetition; the chi-square and matched-test p-values elsewhere are reported as calculated by the script and do not themselves adjust for all event-level clustering.

Within Kimi alone, excluding blank source responses leaves 1/295 Non-assessable English responses and 0/293 Non-assessable Mandarin responses. Of the 293 complete remaining language pairs, the matched gap is -0.34 percentage points (exact p = 1.000). Thus Kimi's small full-data language gap is largely a consequence of the blank source responses. DeepSeek has no blank source rows, so its language comparison is unchanged.

## Interpretation rules

- Use the Holm-adjusted p-values in the pairwise table when deciding which pairs differ.
- A positive risk difference means the first listed group had the higher outcome rate.
- The matched odds ratio compares discordant pairs. A 0.5 correction is recorded when one discordant cell is zero; if there are no discordant pairs at all, the odds ratio and its interval are NA.
- Non-assessable responses are not counted as Non-factual. The two outcomes are analysed separately.
- Statistical significance should be reported together with effect size, confidence intervals and the observed rates.

## Output guide

- `tables/three_class_omnibus_tests.csv`: main three-class tests and Cramér's V.
- `tables/adjusted_standardised_residuals_all.csv`: cells responsible for overall associations.
- `tables/binary_marginal_omnibus_tests.csv`: overall assessability and factuality rate comparisons.
- `tables/matched_binary_omnibus_tests.csv`: repeated-design assessability and factuality tests.
- `tables/matched_pairwise_tests_holm.csv`: pairwise comparisons with Holm correction.
- `tables/binary_outcome_rates_with_95ci.csv`: rates and confidence intervals used in figures.
- `tables/model_language_matched_non_assessable.csv`: within-model English/Mandarin comparisons and event-bootstrap intervals.
- `tables/source_failure_sensitivity.csv`: full-data tests and tests excluding blank source responses.
- `tables/model_language_gap_contrast.csv`: exploratory DeepSeek-versus-other-models language-gap contrast.
- `tables/model_language_source_failure_sensitivity.csv`: within-model language comparisons after excluding source failures.
- `figures/*.png`: report-ready statistical visualisations.