# Riskweave

**A research prototype demonstrating federated machine learning architecture for adult social care risk prediction.**

Riskweave is a self-initiated research project exploring how risk signals held by independent organisations can be combined into an explainable, individual-level risk score in a way that is compatible with personal data staying in its originating environment. In this prototype the signals come from care providers and GP practices, with medication collection modelled as a signal within the GP module; pharmacy and local-authority modules are future work. It is built end-to-end from synthetic data generation through model training to an interactive decision-support interface.

The project is a technical case study, not a commercial product. Design choices are grounded in published NHS statistics, the UK Care Act 2014, and the data governance constraints that have historically prevented multi-organisation analytics in UK adult social care.

## What the project demonstrates

- **Federated-by-design architecture, simulated.** The target design has each data source (care visits, GP clinical signals) score risk locally, with only the resulting scores combined centrally. In this prototype both sources run in one environment: a single model is trained centrally on all 13 features, and each source's sub-score is estimated by holding the other source's features at their mean. Independent local models and federated training (for example, federated averaging) are future work.
- **Blended ML model.** A gradient-boosted classifier (XGBoost) is blended with logistic regression for more stable probability output, producing a continuous risk spectrum rather than binary predictions.
- **Explainability layer.** SHAP values are computed per prediction and supplemented with plain-English alert reasons, so care coordinators see why a person is flagged.
- **Historical risk tracking.** 90-day stored risk history lets the dashboard surface who is deteriorating fastest, not only who is at highest risk today.
- **Decision support, not decision replacement.** An LLM-generated care-plan assistant aligned to Care Act 2014 language drafts suggestions, and every output is marked as advisory for human review.

## Architecture overview

1. **Care-provider signals:** visit logs, carer note sentiment, missed-visit patterns, weight and mood flags.
2. **GP/clinical signals:** GP contact gaps, active conditions, medication collection, blood pressure and UTI risk flags.
3. **Scoring and aggregation:** a single centrally trained model produces one calibrated 0–100 risk score from all 13 features. Per-source sub-scores are estimated by holding the other source's features at their mean, so each source's contribution can be shown separately. This simulates, but does not implement, local scoring inside each organisation.
4. **Decision-support interface:** a Streamlit dashboard with a population view, individual profiles with SHAP charts and 14-day trends, a deterioration-tracking tab, an architecture explainer, and the care-plan assistant.

See `docs/architecture.md` for the data-flow diagram.

## Quickstart

Requirements: Python 3.11 or higher.

    git clone https://github.com/Osatoogunbor/riskweave.git
    cd riskweave
    python -m venv .venv
    .venv\Scripts\Activate      (macOS/Linux: source .venv/bin/activate)
    pip install -r requirements.txt

Generate the synthetic data and train the model (run in this order):

    python generate_care_data.py    # data/care_visits.csv  (400 synthetic service users)
    python generate_gp_data.py      # data/gp_signals.csv
    python generate_outcomes.py     # data/outcomes.csv     (synthetic label from both sources)
    python train_model.py           # data/scored_users.csv and model/*.pkl; prints source ablation
    python generate_history.py      # data/risk_history.csv (90 days per user; needs scored_users.csv)

Run the dashboard:

    streamlit run app.py

For the care-plan assistant, copy `.env.example` to `.env` and add an OpenAI API key. The rest of the dashboard runs without it.

## Data

All data is synthetic. No real patient, carer, or clinical records are used. Distributions were informed by published NHS Digital Adult Social Care Activity figures, Skills for Care workforce data, and NICE quality standards. See `RESEARCH_NOTES.md` for references.

## Project status

A completed research prototype, not intended for use in live care settings. Published as a portfolio artefact demonstrating applied machine learning design within UK regulatory and governance constraints.

## Further reading

- `RESEARCH_NOTES.md`: design decisions and trade-offs
- `docs/architecture.md`: federated architecture and data flow
- `docs/model_card.md`: model details, limitations, intended use

## Licence

MIT. See `LICENSE`.

## Author

Osato Ogunbor
