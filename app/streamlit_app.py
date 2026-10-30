"""Interactive explorer: who to call first, and what it costs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

PROC = Path(__file__).resolve().parents[1] / "data" / "processed"
st.set_page_config(page_title="Bank marketing propensity", layout="wide")
st.title("Who should the bank call first?")
st.caption("UCI Bank Marketing data (Portuguese bank, 41,188 calls, May 2008 to Nov 2010). Model tested on the last 20% of calls in date order.")

if not (PROC / "test_scored.csv").exists():
    st.error("Run `bash run_pipeline.sh` first."); st.stop()
k = json.loads((PROC / "key_findings.json").read_text())
te = pd.read_csv(PROC / "test_scored.csv").sort_values("score", ascending=False).reset_index(drop=True)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Test base rate", f"{k['test_base_rate']:.1%}")
c2.metric("Test AUC (time-ordered)", f"{k[k['best_model'] + '_test_auc']:.3f}")
c3.metric("AUC with a random split", f"{k['LightGBM_random_split_auc']:.3f}")
c4.metric("Subscribers in top 20%", f"{k['gains_top20']:.0%}")

st.subheader("Calling plan")
st.write("The cost and value below are **your own assumptions**, not figures from the data. Change them to see where calling stops paying.")
a, b = st.columns(2)
cost = a.number_input("Cost per call (EUR, assumption)", 0.5, 100.0, 5.0, 0.5)
value = b.number_input("Value of one new deposit (EUR, assumption)", 1.0, 2000.0, 15.0, 5.0)
te["called"] = np.arange(1, len(te) + 1)
te["subs"] = te.subscribed.cumsum()
te["profit"] = te.subs * value - te.called * cost
te["pct_called"] = te.called / len(te) * 100
best = te.loc[te.profit.idxmax()]
st.write(f"With these assumptions, profit peaks after calling **{best.pct_called:.0f}%** of clients "
         f"({int(best.called):,} calls, {int(best.subs):,} subscribers), against calling everyone: "
         f"EUR {best.profit:,.0f} vs EUR {te.profit.iloc[-1]:,.0f}.")
st.plotly_chart(px.line(te, x="pct_called", y="profit", labels={"pct_called": "% of test clients called (best score first)", "profit": "Cumulative profit (EUR)"}), width='stretch')

st.subheader("Score deciles")
st.dataframe(pd.read_csv(PROC / "test_deciles.csv"), width='stretch')

st.subheader("Segments")
seg = st.selectbox("Split subscription rate by", ["job", "poutcome", "month", "contact", "education"])
st.plotly_chart(px.bar(te.groupby(seg).subscribed.mean().sort_values().reset_index(), x="subscribed", y=seg, orientation="h", labels={"subscribed": "Subscription rate (test period)"}), width='stretch')
