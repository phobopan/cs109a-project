---
title: "Forecasting Beach Litter from Survey History"
subtitle: "CS109a Milestone 4 — Canvas project group 35"
author: "Cassidy Cheng | Phoebe Pan | Eli Su"
date: "December 2026"
---

# 1. Background and motivation

Marine litter is a monitoring problem before it is a cleanup problem. Under the OSPAR
Convention, volunteers across thirteen North-East Atlantic countries walk fixed 100-meter
stretches of beach several times a year and classify every item they find into roughly 120
categories. The resulting database is one of the longest-running standardized records of
coastal pollution anywhere, and it exists because cleanup and enforcement budgets are
finite: knowing *where* litter accumulates is what lets agencies decide where to send
people.

Monitoring, however, is retrospective. A survey tells you what was on a beach on the day
someone walked it. If the next survey's burden could be anticipated even approximately,
the same volunteer effort could be scheduled where it matters most, and unusually bad
surveys could be flagged for follow-up rather than discovered months later during annual
reporting.

The people affected are concrete: the agencies that report to OSPAR under legally binding
obligations, the volunteers who do the surveying, and the coastal communities whose beaches
absorb the litter. A model that forecasts litter badly is not merely uninformative — it
could send effort to the wrong beaches. That consideration shapes how we evaluate the work
throughout.

# 2. Problem statement

**Question.** For beaches in the OSPAR monitoring network with at least eight recorded
surveys, can the total litter count of a beach's *next* standardized 100-meter survey be
predicted using only information available *before* that survey takes place, with a lower
mean absolute error than the beach's own running median?

**Unit of observation.** One survey: one beach, on one date, walked under the OSPAR 100-meter
protocol. We excluded the parallel 1-kilometer protocol, whose counts are not comparable.

**Target.** The total number of litter items recorded in that survey. Because the
distribution is extreme, we model `log1p(total)` and convert predictions back to counts
before scoring.

**Benchmark.** The beach's own running median (the median of every earlier survey at that
beach).

# 3. Data and exploratory analysis

OSPAR publishes the same database through two front ends. We took three CSV exports from
the survey portal covering 2001–2014 and nine annual spreadsheets from ODIMS covering
2015–2023, verifying they are one database by checking their December 2014 overlap: all
fourteen Survey IDs matched. The merged panel holds **5,879 surveys of 248 beaches across
13 countries and 7 regions, spanning 2001-01-01 to 2023-10-31**.

Cleaning the panel produced several findings that shaped the modeling more than any
modeling choice did.

**The response is extreme.** Raw counts have a skew of 30.1, a median of 227 items and a
maximum of 223,437 — roughly 980 times the median (Figure 1a). This drove two decisions: we
model the log of the target, and we report **mean absolute error rather than RMSE**. The
worst 1% of surveys account for about 99% of total squared error, so RMSE would rank models
almost entirely by their behavior on a handful of observations.

**Those extreme observations are estimates, not counts.** 759 surveys have *fractional*
totals, which a count cannot have. The surveyors' own free-text notes explain why: where
litter is too dense to count, they measure a one-meter transect and scale it to 100 meters.
The five largest surveys in the dataset are all one Swedish beach measured this way. OSPAR's
own protocol-deviation flag does not capture this — 741 of the 759 are flagged "No" — so we
derive an indicator from whether the total is fractional. This finding reappears in our
error analysis as the single largest source of error.

**Most variation is between beaches, not within them.** The correlation between a survey
and its predecessor is +0.70 pooled across all surveys but only +0.28 once each beach's own
average is removed (Figure 1b–c); 59% of the variance sits between beaches and 41% within
them. A model can therefore look strong simply by learning which beaches are dirty, which is
why our benchmark is each beach's *own* running median rather than a global one: we wanted
the bar to already contain the easy part of the signal.

![The shape of the problem. **(a)** Litter totals across all 5,879 surveys, log scale; median 227 items, maximum 223,437, zero-count surveys omitted. **(b)** Each survey against the previous one at the same beach. **(c)** The same pair with each beach's own mean removed. The tight band in (b) becomes a cloud in (c): most of the predictability is *between* beaches, not within them.](figures/ms4_fig1_target_and_structure.png){width=100%}


Two further issues were corrected during cleaning. Litter codes introduced in 2015 and 2018
subdivide older codes while both remain populated, so naively summing every numeric column
inflates the total by about 21%; where both are present the children sum exactly to the
parent in 97–99% of rows, so we treat the parent as authoritative and fall back to the
sub-codes only where it is blank. Separately, the identifier `UK059` turned out to cover two
physically different beaches 78 km apart; it was the only such case among the 243 beaches
whose coordinates permit the test, and we gave the second beach its own identifier.

# 4. Methods and models

**Features.** Nineteen in total, every one knowable before the survey it describes: lagged
log counts at one and two surveys back; the beach's running median and standard deviation
of log counts; days since the previous survey; surveys so far; parsed latitude and
longitude; the beach's history of transect estimation; season as a categorical; coding era;
region; and six **composition features** giving the share of the beach's earlier litter that
was plastic, sanitary waste, paper, metal, wood or glass. The composition features are new
in this milestone, motivated by the observation that beaches with near-identical median
totals can have very different litter mixes.

Leakage control was the binding constraint on feature design. The row's own litter columns
sum to the target and can never be predictors. Less obviously, *whether a survey was
transect-estimated is only known once it has happened*, so we use the beach's history of
estimation rather than the row's own flag. Every history feature is shifted so that a
survey never contributes to its own predictors, and the first survey of each beach
correctly has none.

**Pipeline.** Median imputation and standardization for numeric features, most-frequent
imputation and one-hot encoding for categorical ones, all inside a scikit-learn `Pipeline`
so they are fitted on training folds only. This is a leakage guard rather than tidiness:
fitting a scaler on the full panel would let the test period shape the training
representation.

**Splits.** Milestone 3 used a two-way split and reported on the holdout once, which is
honest only while nothing is selected against it. Comparing five model families and tuning
them is selection, so this milestone uses a **three-way split**: within each beach and
forward in time, the earliest 60% trains (3,316 rows), the next 20% validates (1,102), and
the most recent 20% tests (1,050). All 197 qualifying beaches appear in all three. The test
split is scored exactly once, in Section 5.

That design has a known weakness: because beaches are cut independently, a training row
from one beach can post-date a test row from another. We therefore repeated the entire
procedure under a strictly temporal design — train through 2018, validate 2019–2020, test
2021 onward, restricted to beaches already present in training so that no cold-start
confound is introduced — and report both.

**Models.** Five families, chosen to span the bias–variance range at this sample size:
ordinary linear regression (the Milestone 3 model, and the simplest thing that could work),
ridge and lasso (to test whether regularization helps at 19 features), random forest, and
histogram gradient boosting. Each was tuned over a small grid on **validation only** —
ridge and lasso over alpha, the forest over depth and leaf size, boosting over depth and
learning rate — and each was fitted with and without the composition features so their
contribution could be measured rather than assumed. The selected model was then refitted on
train and validation combined before its single test evaluation.

# 5. Results and interpretation

On validation, gradient boosting with composition features was best at MAE 814.0, against
891.5 for the benchmark. Every linear variant landed within about 2 MAE of the others
(828–830), and the random forest was *worse* than plain linear regression (834.4). With
roughly 3,300 training rows and features that are already summaries of beach history, a
forest has little additional structure to find.

**Table 1. Test-set performance, per-beach split (1,050 surveys, scored once).**

| Model | MAE | RMSE | $R^2$ | vs benchmark |
|---|---|---|---|---|
| Gradient boosting (final) | **787.9** | 8,936 | 0.115 | -7.1% |
| Milestone 3 linear model | 807.6 | 9,400 | 0.020 | -4.8% |
| Benchmark: beach running median | 848.1 | 9,486 | 0.002 | — |
| Previous survey | 1,323.5 | 12,955 | -0.861 | +56% |

The final model improves on the benchmark by about 7%, and a paired bootstrap on the MAE
difference gives -60.3 with a 95% interval of [-109.8, -16.6], excluding zero (Figure 2).
The Milestone 3 linear model also beats the benchmark (-40.6, [-67.3, -14.5]).

**The gain over Milestone 3 is not significant.** Gradient boosting versus the linear model
is -19.7 with an interval of [-55.0, +9.3]. Five model families, two feature sets and a
hyperparameter search bought roughly twenty items of MAE that we cannot distinguish from
noise.

**The improvement is also sensitive to the split.** Under the strictly temporal design, the
final model reaches MAE 625.1 against the benchmark's 659.4 — a 5.2% improvement whose
interval, [-87.8, +16.4], includes zero, while the simpler Milestone 3 linear model still
clears the benchmark (-50.7, [-77.3, -27.0]). Some of the headline gain came from training on
periods later than those being scored. We therefore quote the conservative estimate: the
honest claim is a modest improvement that is robust under one split design and not
distinguishable from the benchmark under a stricter one. (Absolute errors are lower
throughout the temporal design because its 2021–2023 test period is easier than the mixture
the per-beach split produces; each model should be compared only against its own
benchmark.)

![The headline comparison under both split designs (per-beach test n=1,050; temporal test n=1,014). **(a)** Test MAE; read each model against the benchmark bar of its own color, since the two designs score different test periods. **(b)** The same results as paired-bootstrap differences from the benchmark, with 95% intervals. The final model clears the benchmark on the per-beach split and ties on the temporal one; the Milestone 3 linear model clears it on both.](figures/ms4_fig2_results.png){width=100%}


**Selection overfitting is visible in the open.** On the temporal validation set, gradient
boosting beat linear regression by 105 MAE (708.1 against 813.4); on the temporal test set
it *lost* to it, 625.1 against 608.7 (Figure 3a). Had we tuned and reported on a single
holdout — as Milestone 3's two-way split would have required — we would have reported a
large improvement that does not exist. This is the clearest argument we have for the
three-way split.

**What the model learned.** Permutation importance on the test set is dominated by the
beach's own running median (0.277) and the previous survey's count (0.117); every other
feature contributes less than 0.02 (Figure 3b). This is the between-beach signal of
Section 3 reappearing inside the model: most of what it knows is *which beach this is*. The
six composition features rank near the bottom, at 0.003 and below, and do not earn their
place — they help marginally under one split and slightly hurt under the other.

![What the extra modeling did and did not achieve. **(a)** Under the temporal design, gradient boosting leads linear regression by 105 MAE on validation and loses to it on test — selection overfitting in plain view, and the reason a two-way split would have misled us. **(b)** Permutation importance on the test set: mean over ten shuffles, whiskers one standard deviation. Two features carry nearly all of it; the new composition features rank last.](figures/ms4_fig3_model_behaviour.png){width=100%}


**Table 2. Test error by how the survey was measured.**

| | n | model MAE | benchmark MAE | improvement |
|---|---|---|---|---|
| Counted | 892 | 230.3 | 261.4 | 11.9% |
| Transect-estimated | 158 | 3,935.7 | 4,160.6 | 5.4% |

Error is seventeen times higher on transect-estimated surveys, which are 15% of the test
set and occupy the whole right tail of the error distribution (Figure 4b). This is the
Section 3 measurement finding playing out as predicted, and it is a limit of the data rather
than of the model: those targets are extrapolations from a one-meter strip, and no model can
predict an unreliable quantity reliably. Error by beach litter level is comparatively flat in
percentage terms (6–14% improvement across quartiles), so the model helps clean and dirty
beaches alike.

![Where the error lives. **(a)** Predicted against actual counts on the test set, log–log, with the identity line. The scatter sits above the line on the left and below it on the right: the model pulls predictions toward each beach's usual level, which is what minimizing MAE rewards. **(b)** Absolute error by measurement type, on a log scale. The 158 transect-estimated surveys account for nearly all of the large errors.](figures/ms4_fig4_diagnostics.png){width=100%}


# 6. Conclusions and discussion

**What we can claim.** For OSPAR beaches with at least eight recorded surveys, the next
survey's litter count can be predicted from prior history, season and location with a mean
absolute error between 0% and 7% below the beach's own running median, depending on how
strictly the train/test split is drawn. The previous survey's count — the intuitive
baseline — is far worse than either, by about 56%, which tells us the series is noise around
a stable beach level rather than a trend.

**What we cannot claim.** That gradient boosting beats ordinary linear regression here: on
one test set they are indistinguishable, and on the other the linear model is better despite
losing badly on validation. That the composition features add predictive value. And that any
of this generalizes beyond the OSPAR network — these beaches are selected for monitoring,
not sampled at random, so the population is "beaches someone chose to watch."

**Limitations.** The largest is measurement: 15% of the test set consists of extrapolated
rather than counted totals, and they carry most of the error. The second is
that our conclusions are split-sensitive, which we have reported rather than resolved. The
third is restriction: requiring eight surveys drops 50 of 248 beaches, biasing toward
well-monitored sites.

**Future work**, in the order we would attempt it: model the transect-estimated surveys
separately or down-weight them, since they dominate the error while being the least
trustworthy observations; predict a distribution rather than a point estimate, because the
operationally useful question is the *risk* of an unusually bad survey rather than its
expected size; and incorporate covariates OSPAR does not record — storm history, river
outflow, nearby population — which may explain within-beach variation that survey history
alone cannot.

# 7. Broader impact

The direct beneficiaries would be the agencies and volunteer groups who allocate limited
surveying and cleanup effort. A model that anticipates which beaches will be worst next
season could concentrate effort usefully, and our error analysis suggests where it is
trustworthy: predictions on ordinary counted surveys are good to about 230 items, while
predictions on beaches that require transect sampling are not reliable at all.

The risks run in the other direction. A forecast is a reason to send people somewhere, and
equally a reason not to. If a model systematically underestimates a beach, that beach loses
attention — and our error analysis shows the model is *least* accurate precisely on the
dirtiest sites, where the consequences of under-attention are greatest. Deployment would
need to report intervals rather than point estimates, and should not be used to justify
reducing monitoring frequency: the model's performance depends on the very survey history
that reduced monitoring would erode.

There is also a question of what gets measured. OSPAR's database is a remarkable public
good built largely by volunteers, and its known imperfections — transect estimation, code
changes in 2010, 2015 and 2018, identifiers reused across beaches — are the ordinary
texture of long-running citizen science rather than defects. Our strongest finding was not
about models at all: it was that the measurement process, not the modeling, sets the
ceiling. That is a general property of environmental monitoring data, and it suggests
investment in consistent measurement would buy more predictive accuracy here than any
further modeling would.

# AI Usage
We primarily used Claude Code to assist with generating the modeling pipeline, and to suggest next steps for the project based upon our results at each milestone. All EDA and feature composition steps were done without the use of AI. For any code in the model training pipeline, as well as summary text that AI generated, we fully read through the results and steps to ensure that there was no data leakage, unsound conclusions, or incorrect assumptions. 

# References

1. OSPAR Commission. *Beach Litter Monitoring Database*. https://beachlitter.ospar.org/
   (accessed 1–2 November 2026).
2. OSPAR Commission. *OSPAR Data and Information Management System (ODIMS): Marine Litter
   Beach Monitoring — 100m sampling units*. https://odims.ospar.org/ (accessed 1 November 2026).
3. OSPAR Commission. *Guideline for Monitoring Marine Litter on the Beaches in the OSPAR
   Maritime Area*, Agreement 2010-02.
4. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of
   Machine Learning Research*, 12, 2825–2830.
5. McKinney, W. (2010). Data Structures for Statistical Computing in Python. *Proceedings
   of the 9th Python in Science Conference*, 56–61.
6. Harris, C. R. et al. (2020). Array programming with NumPy. *Nature*, 585, 357–362.
7. Hunter, J. D. (2007). Matplotlib: A 2D Graphics Environment. *Computing in Science &
   Engineering*, 9(3), 90–95.
