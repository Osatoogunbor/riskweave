# Research notes

These notes record why I built Riskweave, the design decisions I made, the problems I found along the way, and what I would do differently in a real deployment.

## Why I built this

I wanted to understand why risk prediction is so rarely used in UK adult social care, even though the signals that come before a crisis are often recorded somewhere. When I looked at how home care is organised, I found that the relevant information is split between care providers, GP practices, pharmacies and local authorities, and that each holds its records under separate governance obligations. The technical problem of predicting risk seemed smaller than the organisational problem of combining evidence without pooling personal data. I built Riskweave to work through both problems end to end, from generating data to the screen a care coordinator would see, and to find out where the hard parts actually are.

## Design decisions

I treated each data source as if it belonged to a different organisation from the start, generating care-visit and GP signals in separate scripts with independent random seeds. I chose a 0–100 score with three bands (URGENT, MONITOR, STABLE) because a coordinator needs a ranked list and a clear threshold more than a raw probability. Every score is accompanied by reasons, because an unexplained number would be hard to act on and hard to challenge. I kept the interface as decision support: the care-plan assistant drafts text, and every draft is labelled as advisory for human review. I also stored a 90-day score history, so the dashboard can show who is getting worse, not only who is at highest risk today.

## Why synthetic data

I used synthetic data because real social care and clinical records are special category personal data, and I had no lawful basis or governance approval to use them. Synthetic data also let me publish the whole project, including the data, without any risk to real people. I informed the distributions with published figures: the age profile of people receiving home care, typical visit frequency and duration from NICE QS123, and the scale of domiciliary care from Department of Health and Social Care and NHS Digital reporting. The cost is that the relationships between signals and outcomes are ones I wrote myself, so the model's performance tells me about the pipeline, not about real-world prediction. I have tried to state this wherever metrics appear.

## Why federated architecture

The main reason multi-organisation analytics stalls in adult social care is not a lack of algorithms but the difficulty of agreeing to move identifiable records between data controllers. A federated design, in which each organisation scores its own data locally and shares only scores, reduces the amount of personal data that has to move and keeps each organisation in control of its records. In this prototype I simulate that design rather than implement it. A single model is trained centrally on all 13 features, and each source's sub-score is estimated by holding the other source's features at their mean. Independent local models and federated training, such as federated averaging, are the next step and are described in `docs/architecture.md`.

## Why an XGBoost and logistic regression blend

Gradient-boosted trees capture non-linear effects and interactions, such as weight loss combined with declining mood, and work well on small tabular datasets, but with only 320 training examples they can be unstable and overconfident. Logistic regression is more stable and easier to interpret, but it misses interactions. I blended them at 40% XGBoost and 60% logistic regression to combine the two strengths. When I checked the final model, the blend narrowed the extremes only modestly: 44% of people scored below 0.1 or above 0.9 with XGBoost alone, compared with 39% for the blend. Most of the improvement in score spread came from fixing the data generator (see below). I did not formally measure calibration, which is a gap I note in the model card.

## Why SHAP plus rule-based reasons

SHAP values show how each feature pushed a particular person's score up or down, and TreeExplainer computes them exactly and quickly for the XGBoost component. However, SHAP output is numeric and needs some training to read, and it explains only the tree part of the blend. I therefore added rule-based alert reasons, such as "3 missed care visits this week" or "no GP contact in 48 days", which describe observed facts in plain English. The two layers serve different readers: the reasons tell a coordinator what to check, and the SHAP chart shows a more technical reader what the model relied on.

## Problems found and fixed during development

**Near-binary scores.** My first model produced scores clustered almost entirely near 0 or 100. The cause was the data generator: I had driven every signal from a single hidden risk factor, so all the signals were almost perfectly correlated and the classes were trivially separable. I rewrote the generators so that each signal varies independently, which allows a person to have poor visit patterns but good GP contact, for example. I also blended the tree model with logistic regression. The generator change did most of the work, and the blend had a smaller smoothing effect. The final model produces a continuous distribution (304 distinct scores across 400 people) instead of two clusters, although many scores still sit near the ends of the range.

**Random trend chart.** The 14-day trend chart on each person's profile was originally drawn from random numbers at page load, so it changed between sessions and did not reflect any stored data. That made the "is this person getting worse?" question impossible to answer honestly. I replaced it with a stored 90-day risk history file, generated once and read by the dashboard. The same file now drives the deterioration tab, which ranks people by their 7-day change in score.

**SHAP computed but unused.** The training script built and saved a SHAP explainer, but the interface never used it and showed only rule-based reasons. I wired the explainer into the Service User Detail page, so each person now has a bar chart of feature contributions, with a note that it explains the XGBoost component of the blend. This made the explainability claim true in the interface, not only in the training code.

**Non-deterministic risk history.** I later found that the risk history changed every time I regenerated it, even though the script set random seeds. The cause was that each person's trajectory was seeded with Python's built-in `hash()` of their user ID, and Python randomises string hashing per process. I replaced this with a seed taken from the numeric part of the user ID, and confirmed that two consecutive runs now produce byte-identical output.

**GP signals did not drive the synthetic label.** While writing the model card, I checked why the GP sub-scores were low (never above 28 out of 100) even for people with several clinical concerns. The synthetic hospitalisation label was built only from care-visit signals and age, and the GP features were generated independently of it, so each GP feature had a correlation with the label close to zero. The model was behaving correctly, but the prototype could not show that adding a second source improves prediction. I moved label generation into a separate script, `generate_outcomes.py`, which plays the role of linked hospital admissions data. It combines a standardised care component and a standardised GP component with equal weight, plus a small age term and noise. I then added a source ablation to the training script. Under 5-fold cross-validation, the AUC-ROC was 0.747 for care signals only, 0.798 for GP signals only, and 0.866 for both combined. On the single fixed test split, the combined model (0.828) only matched the GP-only model, which shows how noisy an 80-person test set is. One showcase case shows the effect clearly: Harold Patel has acceptable care visits but poor GP signals, and his score moved from 27 (STABLE) to 83 (URGENT). Because I designed these relationships myself, the result demonstrates that the pipeline can measure the contribution of each source, not that real care and GP data would behave this way.

## What I would change in a real deployment

I would start with a data protection impact assessment and agreements with each participating organisation, before writing any model code. I would build genuinely separate local models that run inside each organisation's environment, learn the aggregation from sub-scores alone, and evaluate federated training against a centrally trained baseline. The label would come from real outcomes, such as recorded unplanned admissions, using pseudonymised linked data under appropriate approvals, with time-based validation rather than a random split. I would measure calibration and fairness across age, sex, ethnicity and deprivation, and work with care coordinators to set thresholds that match their capacity. I would also either run the care-plan assistant on a model hosted within the organisation, or remove it, so that no personal data is sent to an external service.

## Limitations and future work

All results come from 400 synthetic people with relationships I designed, so they show the pipeline working, not real predictive value. The test set has 80 people. I used cross-validation only for the source ablation, and I did not produce confidence intervals or a calibration analysis. The federated design is simulated rather than implemented. The 90-day history is generated backwards from today's score, not by re-scoring past data. Future work includes independent local models with federated averaging, pharmacy and local-authority modules, privacy analysis of the shared scores, and a fairness evaluation.

## References

- NHS Digital (now NHS England). *Adult Social Care Activity and Finance Report, England.* Annual statistical publication.
- Skills for Care. *The state of the adult social care sector and workforce in England.* Annual report.
- National Institute for Health and Care Excellence. *Home care for older people* (Quality Standard QS123), 2016. https://www.nice.org.uk/guidance/qs123
- Care Act 2014, c. 23. https://www.legislation.gov.uk/ukpga/2014/23
- Care Quality Commission. *The state of health care and adult social care in England* (State of Care). Annual report.
