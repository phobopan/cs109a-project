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

These monitoring surveys are retrospective; they document a past state rather than providing immediate relevance for the future. However, they provide a basis for forecasting the expected state of a beach during the next survey season, which provides volunteer organizations like OSPAR the ability to do more than behave reactively; rather, they may be able to triage their efforts to locations that need it the most. These forecasts also give organizations the ability to instantly flag unusually bad surveys for follow-up by supplying an expected baseline for comparison, and provide a quantitative context for legislative activities.

Though the issue of marine litter may at first seem abstract, the volunteers who could potentially be affected and the communities in which these beaches are located are real. With this in mind, we aim to produce forecasts with a specificity and accuracy that allows for on-the-ground action.

# 2. Problem statement

**Question.** For beaches in the OSPAR monitoring network with at least eight recorded
surveys, can the total litter count of a beach's *next* standardized 100-meter survey be
predicted using only information available *before* that survey takes place, with a lower
mean absolute error than the beach's own running median?

**Unit of observation.** Each observation consists of one 100-meter survey of a beach on a specific date, logged under OSPAR's survey protocols. Beaches are categorized under their own ID labels, and each sorted into one of seven regions. Other characteristics of the surveys, including the stopping and starting coordinates, are also included within the data columns.

We excluded the 1-kilometer surveys from our data, as these surveys were rarer and the counts are not comparable.

**Target.** The total number of litter items recorded in that survey, summed from around 120 type codes for litter. Because the
distribution is extreme, we model `log1p(total)` and convert predictions back to counts
before scoring.

**Benchmark.** The beach's own running median (the median of every earlier survey at that
beach).

# 3. Data and exploratory analysis

OSPAR publishes the same database through two front ends. We took three CSV exports from
the survey portal covering 2001–2014 and nine annual spreadsheets from ODIMS covering
2015–2023, verifying they are one database by checking their December 2014 overlap; all
fourteen Survey IDs matched. The merged panel holds **5,879 surveys of 248 beaches across
13 countries and 7 regions, spanning 2001-01-01 to 2023-10-31**.

Cleaning the panel produced several findings that shaped the modeling.

**The response variable is highly asymmetric.** Raw counts have a skew of 30.1, with a median of 227 items and a
maximum of 223,437 — roughly 980 times the median (Figure 1a). This drove two decisions: we
model the log of the target, and we report **mean absolute error rather than RMSE**. The outliers in our surveys, consisting of about 1% of the total, account for about 99% of the total squared error, so RMSE would rank models almost entirely by their behavior on a small number of nonstandard observations; MAE provides a stabler method of measurement.

**Those extreme observations are estimates, not counts.** 759 surveys have *fractional*
totals, which is functionally impossible. These fractional counts arise in situations where beaches were too hazardous for the full 100-meter survey area to be traversed; in these cases, surveyors measured a one-meter transect and scaled their findings to 100 meters to derive an overall estimate. The five surveys with the highest counts in the dataset are all from one Swedish beach measured using transect sampling. OSPAR's
own protocol-deviation flag does not capture this — 741 of the 759 are flagged "No" — so we
derive an indicator from whether the total is fractional. This finding reappears in our
error analysis as the single largest source of error.

**Most variation is between beaches, not within them.** The correlation between a survey
and its predecessor is +0.70 pooled across all surveys but only +0.28 once each beach's own
average is removed (Figure 1b–c); 59% of the variance exists between beaches and 41% within
them. A model can therefore look strong simply by learning which beaches are dirty, which is
why our benchmark is each beach's *own* running median rather than a global one; otherwise, predictions are too general to be actionable.

![Visualizing the extreme skews and across-beach correlations. **(a)** Litter totals across all 5,879 surveys, log scale; median 227 items, maximum 223,437, zero-count surveys omitted. **(b)** Each survey against the previous one at the same beach. **(c)** The same pair with each beach's own mean removed. The tight band in (b) becomes a cloud in (c): most of the predictability is *between* beaches, not within them.](figures/ms4_fig1_target_and_structure.png){width=100%}


Two further issues were corrected during cleaning. Litter codes introduced in 2015 and 2018 that changed how previous surveys were logged subdivided older codes, and these older codes were still present in the data with their associated counts. This means that some counts were effectively doubled, so summing every numeric column inflates the total by about 21%; where both are present the children sum exactly to the
parent in 97–99% of rows, so we treat the parent as authoritative and fall back to the
sub-codes only where it is blank. Separately, the identifier `UK059` turned out to cover two
physically different beaches 78 km apart; it was the only such case among the 243 beaches
whose coordinates permit the test, and we gave the second beach its own identifier. After processing, it became clear that the second beach had only 3 surveys logged (below our minimum of 8), so we dropped it from our analysis entirely.

# 4. Methods and models

**Features.** In total, there are nineteen features associated with each observation: lagged
log counts at one and two surveys back; the beach's running median and standard deviation
of log counts; days since the previous survey; surveys so far; parsed latitude and
longitude; the beach's history of transect estimation; season as a categorical variable; coding era;
region; and six **composition features** giving the share of the beach's earlier litter that
was plastic, sanitary waste, paper, metal, wood or glass. We introduced these features—they are not natively present in our raw data—after EDA revealed that beaches with identical or near-identical median counts can have very different compositions.

Leakage control was the binding constraint on feature design. The row's own litter columns
sum to the target and can never be predictors. *Whether a survey was
transect-estimated is only known once it has happened*, since we cannot predict whether a beach is so densely littered that a volunteer would choose to estimate its litter count ahead of time. So, we used the beach's history of
estimation rather than the row's own flag, so that we still relied only on information available prior to the survey. Every history feature is shifted so that a
survey never contributes to its own predictors, and the first survey of each beach
correctly has none.

**Pipeline.** Missing values in numeric columns were imputed based on the specific beach's median values. Similarly, missing categorical values were imputed based on majority values. Categorical columns were also one-hot encoded. All of this processing took place inside a scikit-learn `Pipeline` so as to be fit based only on training folds; otherwise, we would see data leakage from our validation and test sets.

**Splits.** Milestone 3 used a two-way split and scored on the held-out data once because we tested only one model. Because we now introduce multiple models and must tune and select between them, we use a three-way split for this milestone. Within each beach, sorted chronologically from oldest to newest, the earliest 60% trains (3,316 rows), the next 20% validates (1,102), and
the most recent 20% tests (1,050). All 197 qualifying beaches appear in all three. The test
split is scored exactly once, in Section 5.

That design has a known weakness: a training row
from one beach can post-date a test row from another. We therefore repeated the entire
procedure under a strictly temporal design — train through 2018, validate 2019–2020, test
2021 onward, restricted to beaches already present in training, and report both.

**Models.** We tested five families of models, chosen to represent different amounts of bias and variance at our sample size: 
ordinary linear regression (the Milestone 3 model, and the simplest thing that could work),
ridge and lasso (to test whether regularization helps at 19 features), random forest, and
histogram gradient boosting. Each was tuned over a small grid on **validation only** —
ridge and lasso over alpha, the forest over depth and leaf size, boosting over depth and
learning rate — and each was fitted with and without the composition features so their
contribution could be measured. The selected model was then refitted on
train and validation combined before its single test evaluation.

# 5. Results and interpretation

On validation, gradient boosting with composition features performed best with MAE 814.0, against
891.5 for the benchmark. Every linear variant landed within about 2 MAE of the others
(828–830). The random forest performed worse than baseline linear regression, with MAE 834.4. With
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

Importantly, the gain over Milestone 3 is not significant. Using gradient boosting for our final model improved our MAE value by 19.7 when compared to the linear model with an interval of [-55.0, +9.3], so we cannot meaningfully distinguish the improvement itself from noise

**The improvement is also sensitive to the split.** Under the strictly temporal design, the
final model reaches MAE 625.1 against the benchmark's 659.4, a 5.2% improvement whose
interval, [-87.8, +16.4], includes zero. By including zero, this means we cannot draw a conclusion about whether our model actually beat the benchmark. Looking back, the simpler Milestone 3 linear model still
clears the benchmark (-50.7, [-77.3, -27.0]). But, that model included training on
periods later than those being scored, due to the per-beach rather than temporal split. So overall, our models reveal a modest improvement under a per-beach split design and not
distinguishable from the benchmark under a stricter, temporal one. (Absolute errors are lower
throughout the temporal design because its 2021–2023 test period is easier than the mixture
the per-beach split produces; each model should be compared only against its own
benchmark.)

![The headline comparison under both split designs (per-beach test n=1,050; temporal test n=1,014). **(a)** Test MAE; read each model against the benchmark bar of its own color, since the two designs score different test periods. **(b)** The same results as paired-bootstrap differences from the benchmark, with 95% intervals. The final model clears the benchmark on the per-beach split and ties on the temporal one; the Milestone 3 linear model clears it on both.](figures/ms4_fig2_results.png){width=100%}


Our test results also act as proof of the necessity of a third test set. On the temporal validation set, gradient
boosting beat linear regression by 105 MAE (708.1 against 813.4); on the temporal test set
it *lost* to it, 625.1 against 608.7 (Figure 3a). If we had split the data into only two groups, for training and validation, we would have chosen our model based on the validation set and come away with the conclusion that the gradient boosting model far outperforms the linear model, which is in fact counter-indicated by its performance on the test set.

Our permutation importance tests also reveal which features are most important to the model's predictions. Most significant are the beach's own running median (0.277) and the count from the previous survey (0.117); every other feature contributes less than 0.02 (Figure 3b). This indicates, again, what we examined in Section 3: most of the model's prediction comes from it knowing which beach it is predicting on, rather than from any other features.

The six composition features that we introduced to differentiate between beaches with similar totals rank near the bottom in terms of significance, and are overall negligible; they improve performance with one split and hurt performance under the other.

![What the extra modeling did and did not achieve. **(a)** Under the temporal design, gradient boosting leads linear regression by 105 MAE on validation and loses to it on test. **(b)** Permutation importance on the test set, using the mean over ten shuffles. Whiskers indicate one standard deviation. The running median and previous survey account for almost all significance, and our composition features have little to no effect.](figures/ms4_fig3_model_behaviour.png){width=100%}


**Table 2. Test error by how the survey was measured.**

| | n | model MAE | benchmark MAE | improvement |
|---|---|---|---|---|
| Counted | 892 | 230.3 | 261.4 | 11.9% |
| Transect-estimated | 158 | 3,935.7 | 4,160.6 | 5.4% |

Error is seventeen times higher on transect-estimated surveys, which are 15% of the test
set and occupy the whole right tail of the error distribution (Figure 4b). This indicates an issue with the data rather than with the model;those targets are extrapolations from a one-meter strip, and no model can
predict an unreliable quantity reliably. Error by beach litter level is comparatively flat in
percentage terms (6–14% improvement across quartiles), so the model helps clean and dirty
beaches alike.

![Error distributions. **(a)** Predicted against actual counts on the test set, log–log, with the identity line. The scatter sits above the line on the left and below it on the right: the model pulls predictions toward each beach's usual level, which is what minimizing MAE rewards. **(b)** Absolute error by measurement type, on a log scale. The 158 transect-estimated surveys account for nearly all of the large errors.](figures/ms4_fig4_diagnostics.png){width=100%}


# 6. Conclusions and discussion

**Overall conclusion.** For OSPAR beaches with at least eight recorded surveys, the next
survey's litter count can be predicted from prior history, season and location with a mean
absolute error between 0% and 7% below the beach's own running median, depending on how
strictly the train/test split is drawn. The previous survey's count — the intuitive
baseline — is far worse than either, by about 56%, which indicates that there is enough variation within a single beach that the previous survey cannot appropriately capture expected outcomes for the next season.

From our results, we can conclude that gradient boosting does not provide a significant improvement for predictions on this dataset; on one test set, the outcomes are indistinguishable, and on the other, the linear model performs better despite losing badly on validation. Further, we conclude that the composition features have little impact on the overall counts of litter.

Notably, all of these findings are specific to the dataset provided by OSPAR. Beaches within the OSPAR network are selected for monitoring rather than being sampled at random, so we cannot make any claims about generalization; beaches that have not previously been surveyed may be subject to other conditions that make them completely different from the beaches within our dataset, so we cannot expect our model to behave well with those unseen beaches.

**Limitations.** The largest is measurement: 15% of the test set consists of extrapolated
rather than counted totals, which is where most of our model's error is. The second is
that our conclusions are split-sensitive, which we have reported rather than resolved. The
third is restriction: requiring eight surveys drops 50 of 248 beaches, biasing toward
well-monitored sites.

**Future work**. With additional scope, we'd try to model the transect-estimated surveys
separately or down-weight them, since they dominate the error while being the least
trustworthy observations. We would want to move towards predicting a distribution rather than a point estimate, because the
operationally useful question is the *risk* of an unusually bad survey rather than its
expected size. And lastly, with additional data, we could try to incorporate covariates OSPAR does not record — storm history, river
outflow, nearby population — which may explain within-beach variation that survey history
alone cannot.

# 7. Broader impact

The direct beneficiaries would be the agencies and volunteer groups who allocate limited
surveying and cleanup effort. A model that anticipates which beaches will be worst next
season could concentrate effort usefully, and our error analysis suggests where it is
trustworthy: predictions on ordinary counted surveys are good to about 230 items, while
predictions on beaches that require transect sampling are not reliable at all.

There are issues, however, with relying on a model for forecasting. If a model consistently underestimates the amount of litter that will be on a beach, then that beach loses attention that it might need. Our error analysis shows, in fact, that the model is least accurate on the sites with the highest counts, where the consequences of under-attention are the most pronounced; therefore, any use of a model like this should be cautious, and the model's report should not be used to justify reducing the frequency at which a beach is monitored.

With that said, the majority of our model's issues came from noise included within the data, and its performance was limited by the quality of the information collected by the surveyors. This indicates that investment in consistent measurement and further standardization of collection protocols could contribute more credence to a model than any tuning decisions made after the fact.

# AI Usage
We primarily used Claude Code to assist with generating the modeling pipeline, and to suggest next steps for the project based upon our results at each milestone. All EDA and feature composition steps were done without the use of AI. For any code in the model training pipeline, as well as summary text that AI generated, we fully read through the results and steps to ensure that there was no data leakage, unsound conclusions, or incorrect assumptions. All text was reviewed independently several times and revised substantially for comprehension, clarity, and verification. 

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
