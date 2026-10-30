# Bank Marketing Propensity: who should a bank call first?

A retail-banking case study on the UCI Bank Marketing dataset: 41,188 real telemarketing calls a Portuguese bank made between May 2008 and November 2010 to sell a term deposit. I explore what drives a "yes", build a model that ranks clients by how likely they are to subscribe, and test it the way it would actually be used: trained on earlier calls, scored on later ones.

The headline lesson is about **evaluation, not algorithms**. A shuffled train/test split makes the model look far better than it is, and one popular column leaks the answer. Tested honestly, a simple logistic regression beat LightGBM.

## Key findings

1. **The economy moved the success rate more than anything about the client.** Only 4.7% of calls in the first half of the data ended in a subscription, when the 3-month Euribor rate averaged 4.92%. In the last 20% of calls Euribor averaged 1.03% and 30.8% of calls succeeded. Calls made when Euribor was under 1% converted at 45.7%, against 4.8% when it was above 4%.
2. **A random split flatters the model, and call duration leaks the answer.** LightGBM scores an AUC of 0.806 on a random split but 0.657 when trained on the first 80% of calls and tested on the last 20%. Adding `duration` (only known once the call has ended) pushes the time-ordered AUC up to 0.800, which is why it is excluded. Logistic regression did best out of time (AUC 0.703, average precision 0.509 against a 30.8% base rate), because tree models cannot extrapolate macro-economic features beyond the range they were trained on.
3. **Ranking still pays.** On the later test period, the top 10% of clients by score subscribed at 62.7% (2.0x the base rate), and calling the top 30% reached 51.9% of all subscribers. A previous successful campaign is the strongest client signal (65.1% subscribed again, against 8.8% for clients never contacted before), while the success rate falls with each extra call in the same campaign, from 13.0% on the first call to 3.6% at ten or more.

![Rate vs Euribor](charts/01_rate_vs_euribor.png)
![Segments](charts/02_rate_by_segment.png)
![Repeat calls](charts/03_repeat_calls.png)
![ROC and PR](charts/04_roc_pr.png)
![Gains](charts/05_gains.png)
![Importance](charts/06_importance.png)

## Method

- **Cleaning** (`src/clean.py`): tidy names, binary target, a "previously contacted" flag (`pdays = 999` means never). Rows are in date order, which the split relies on.
- **Leakage check**: `duration` is dropped from the real models and only used to show how much it inflates scores.
- **Validation**: first 80% of calls for training, last 20% for testing (time-ordered), with a shuffled split run alongside for comparison.
- **Models**: logistic regression (one-hot + scaling, balanced class weights) and LightGBM, compared on ROC AUC and average precision (better than accuracy when only 11% say yes).
- **Business view**: cumulative gains, a score-decile table and permutation importance. The Streamlit app lets you enter your own cost per call and value per deposit to see where calling stops paying (these are user assumptions, not data).

## Limitations

- One bank, one product, one country, and 2008 to 2010 was an unusual period, so the macro effect may not repeat.
- Scores come from a class-balanced model, so they rank clients well but are not calibrated probabilities.
- There is no control group, so this predicts who says yes, not who says yes *because* they were called (that would need uplift modelling).
- The dataset has no year column; the time split relies on the documented row order.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash run_pipeline.sh            # download, clean, analyse, write charts
streamlit run app/streamlit_app.py
```

## Project structure

```
src/download.py     fetch the dataset from the UCI repository
src/clean.py        clean and add features
src/analysis.py     EDA, leakage check, models, gains, importance, charts
app/                Streamlit explorer with a calling-plan calculator
charts/             saved figures
data/processed/     key_findings.json, deciles, importance, scored test set
```

## Data source

Moro, S., Rita, P. & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306. Licensed under CC BY 4.0. Related paper: Moro, Cortez & Rita (2014), "A data-driven approach to predict the success of bank telemarketing", *Decision Support Systems* 62, 22–31.

---
Built by Anthony Adusei-Poku ([@anthony07-max](https://github.com/anthony07-max)).
