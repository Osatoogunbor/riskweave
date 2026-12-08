# Riskweave architecture

This document describes the federated design that Riskweave explores, and how closely the prototype implements it.

## The problem the design addresses

In UK adult social care, the early signs that a person is deteriorating at home tend to be spread across organisations. A domiciliary care provider records missed visits, short visits, changes in mood and weight, and the tone of carers' notes. A GP practice holds contact history, long-term conditions, medication records and clinical flags. Each organisation is a separate data controller with its own obligations under UK GDPR, the Data Security and Protection Toolkit (DSPT) and the Caldicott Principles. Moving identifiable records into one shared database to combine these signals is slow to agree and often does not happen.

## Target design: federated scoring

The federated design keeps personal records inside the organisation that holds them and moves only derived risk scores.

1. Each organisation runs a **local scoring module** inside its own secure environment.
2. The module reads that organisation's records and produces a **risk sub-score** for each person. Raw records never leave the boundary.
3. Only the sub-scores, keyed by a pseudonymous identifier, are sent to a central **aggregation engine**.
4. The aggregation engine combines the sub-scores into one calibrated 0–100 risk score per person, keeping each source's contribution visible.
5. An **explainability layer** attaches SHAP feature contributions and plain-English alert reasons.
6. A **care coordinator dashboard** presents the combined score, the reasons, and the trend over time. Any action is a human decision.

```mermaid
flowchart LR
    subgraph CP["Care provider boundary"]
        CPD[("Visit logs<br/>carer notes<br/>weight and mood flags")]
        CPM["Local scoring module"]
        CPD --> CPM
    end

    subgraph GP["GP practice boundary"]
        GPD[("Clinical signals<br/>conditions, contact history<br/>medication collection")]
        GPM["Local scoring module"]
        GPD --> GPM
    end

    AGG["Aggregation engine<br/>combined 0-100 risk score"]
    EXP["Explainability layer<br/>SHAP values and alert reasons"]
    DASH["Care coordinator dashboard<br/>human review and decision"]

    CPM -- "care sub-score only" --> AGG
    GPM -- "GP sub-score only" --> AGG
    AGG --> EXP
    EXP --> DASH
```

The only things that cross an organisational boundary in this design are scores. The records themselves stay where they are.

## What the prototype actually implements

In this prototype, **both modules run in one environment** to simulate the federated design.

- The two synthetic data sources are generated as separate files (`data/care_visits.csv` and `data/gp_signals.csv`) with independent random seeds, which mirrors the fact that they would come from different organisations.
- The synthetic outcome label is generated separately (`data/outcomes.csv`) from both sources, standing in for linked hospital admissions data that neither organisation holds on its own.
- `train_model.py` merges the two sources and trains a **single model centrally on all 13 features**: an XGBoost classifier blended 40/60 with a logistic regression.
- The **care sub-score** is estimated by passing each person's care features through the central model with the GP features held at their population mean. The **GP sub-score** is estimated the same way, the other way round. These sub-scores show each source's contribution, but they are not produced by independent local models.
- SHAP values come from a TreeExplainer on the XGBoost component. The alert reasons come from transparent threshold rules.
- `train_model.py` also runs a source ablation (care only, GP only, both) so that each source's contribution can be measured. The results are in `docs/model_card.md`.
- The Streamlit dashboard (`app.py`) reads the scored output, the SHAP explainer and the 90-day risk history.

```mermaid
flowchart LR
    C[("care_visits.csv")] --> M["Merge on user_id"]
    G[("gp_signals.csv")] --> M
    O[("outcomes.csv")] --> M
    M --> T["Central training<br/>XGBoost + logistic regression"]
    T --> S["Combined risk score"]
    T --> SUB["Sub-scores estimated by<br/>holding other source at its mean"]
    T --> SH["SHAP TreeExplainer"]
    S --> H["90-day history generator"]
    S --> APP["Streamlit dashboard"]
    SUB --> APP
    SH --> APP
    H --> APP
```

## Future work

- **Independent local models.** Train a separate model on each source's features inside its own boundary, and learn the aggregation as a second-stage model on the sub-scores alone.
- **Federated training.** Use federated averaging, or a similar approach, so model parameters rather than records are shared during training.
- **Further sources.** Add pharmacy and local-authority modules. In this prototype, medication collection is a signal within the GP module.
- **Privacy safeguards on scores.** Assess whether shared scores could leak information about individuals, and consider secure aggregation or differential privacy.
- **Record linkage.** Define how a pseudonymous identifier would be agreed across organisations without sharing identifiable data.
