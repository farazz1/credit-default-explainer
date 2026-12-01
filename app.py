import json, joblib, numpy as np, pandas as pd, streamlit as st
import shap, matplotlib.pyplot as plt
from lime.lime_tabular import LimeTabularExplainer

st.set_page_config(page_title="Credit Default Explainer", layout="wide")

@st.cache_resource
def load():
    model = joblib.load("xgb_model.joblib")
    meta = json.load(open("meta.json"))
    train = pd.read_csv("train.csv").drop(columns="DEFAULT")
    try:
        sh = joblib.load("shap_explainer.joblib")
    except Exception:
        bg = pd.read_csv("background.csv")
        sh = shap.TreeExplainer(model, data=bg, model_output="probability",
                                feature_perturbation="interventional")
    return model, meta, train, sh

model, meta, train, shap_exp = load()
feats, cat_idx, rng = meta["features"], meta["cat_idx"], meta["ranges"]
med = train.median()

CAT = {"SEX": {1: "Male", 2: "Female"},
       "EDUCATION": {1: "Graduate school", 2: "University", 3: "High school", 4: "Other"},
       "MARRIAGE": {1: "Married", 2: "Single", 3: "Other"}}
HELP = {"LIMIT_BAL": "Credit limit", "AGE": "Age in years",
        "PAY_1": "Last month status: -2/-1/0 = on time or unused, 1-8 = months late"}

st.title("Credit Card Default: Prediction and Explanation")
st.caption("Predicts the chance a customer misses next month's payment, and explains why "
           "using LIME and SHAP. Both are shown on the probability scale.")

with st.form("f"):
    cols = st.columns(3); vals = {}
    for i, c in enumerate(feats):
        with cols[i % 3]:
            if c in CAT:
                opts = list(CAT[c]); vals[c] = st.selectbox(c, opts, index=opts.index(int(med[c])),
                                                            format_func=lambda k, c=c: CAT[c][k])
            elif c.startswith("PAY_") and not c.startswith("PAY_AMT"):
                opts = list(range(-2, 9)); vals[c] = st.selectbox(c, opts, index=opts.index(int(med[c])),
                                                                  help=HELP.get("PAY_1"))
            else:
                lo, hi = int(rng[c][0]), int(rng[c][1])
                vals[c] = st.number_input(c, min_value=lo, max_value=hi, value=int(med[c]),
                                          step=1, help=HELP.get(c, f"Allowed range {lo} to {hi}"))
    go = st.form_submit_button("Predict and explain")

def validate(v):
    errs = []
    for c in feats:
        if not (rng[c][0] <= v[c] <= rng[c][1]):
            errs.append(f"{c} must be between {rng[c][0]:.0f} and {rng[c][1]:.0f}")
    return errs

def explain(xdf, seed=0, n=5000):
    xr = xdf.values.astype(float)[0]
    p = float(model.predict_proba(xdf)[0, 1])
    lime = LimeTabularExplainer(train.values, feature_names=feats, class_names=["no_default", "default"],
                                categorical_features=cat_idx, mode="classification",
                                discretize_continuous=True, kernel_width=1.0, random_state=seed)
    e = lime.explain_instance(xr, lambda a: model.predict_proba(pd.DataFrame(a, columns=feats)),
                              num_features=len(feats), num_samples=n, labels=(1,))
    r2 = e.score[1] if isinstance(e.score, dict) else e.score
    lp = e.local_pred[1] if isinstance(e.local_pred, dict) else e.local_pred
    lw = pd.Series({feats[i]: w for i, w in e.as_map()[1]})
    sv = np.asarray(shap_exp.shap_values(xdf, check_additivity=False))[0]
    sw = pd.Series(sv, index=feats)
    base = float(np.ravel(shap_exp.expected_value)[0])
    return p, float(r2), float(np.ravel(lp)[0]), lw, sw, base

def bar(w, title):
    t = w.reindex(w.abs().nlargest(10).index)[::-1]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.barh(t.index, t.values, color=["tab:red" if v > 0 else "tab:blue" for v in t.values])
    ax.set_title(title); ax.axvline(0, color="k", lw=.5); plt.tight_layout()
    return fig

if go:
    errs = validate(vals)
    if errs:
        st.error("Invalid input:\n- " + "\n- ".join(errs)); st.stop()
    xdf = pd.DataFrame([vals], columns=feats).astype(float)
    with st.spinner("Computing explanations..."):
        p, r2, lp, lw, sw, base = explain(xdf)

    st.header("Prediction")
    a, b = st.columns(2)
    a.metric("Probability of default", f"{p:.1%}"); b.metric("Probability of no default", f"{1-p:.1%}")
    st.write("Predicted class (cutoff 0.5): **" + ("DEFAULT" if p >= 0.5 else "NO DEFAULT") + "**")

    st.header("Explanations (red = pushes toward default, blue = away)")
    c1, c2 = st.columns(2)
    c1.pyplot(bar(lw, "LIME: local weights")); c2.pyplot(bar(sw, "SHAP: contributions (probability)"))

    st.header("Diagnostics")
    d1, d2 = st.columns(2)
    with d1:
        st.subheader("LIME")
        st.write(f"Local weighted fidelity (R²): **{r2:.3f}**")
        st.write(f"Black-box prediction: **{p:.3f}**  |  LIME surrogate prediction: **{lp:.3f}**")
        if abs(p - lp) > 0.15:
            st.warning("LIME's local model differs noticeably from the real model here. Interpret LIME with caution.")
    with d2:
        st.subheader("SHAP (probability scale)")
        recon = base + sw.sum()
        st.write(f"Baseline (expected value): **{base:.3f}**")
        st.write(f"Reconstructed output (baseline + sum of contributions): **{recon:.3f}**")
        st.write(f"Absolute reconstruction error: **{abs(recon - p):.2e}**")

    tl, ts = list(lw.abs().nlargest(3).index), list(sw.abs().nlargest(3).index)
    shared = [f for f in tl if f in ts]
    st.header("Agreement between LIME and SHAP")
    st.write(f"LIME top 3: {tl}  \nSHAP top 3: {ts}")
    st.write(f"Top-3 agreement: **{len(shared)}/3 = {len(shared)/3:.2f}**")
    if shared:
        da = np.mean([np.sign(lw[f]) == np.sign(sw[f]) for f in shared])
        st.write(f"Directional agreement on shared features: **{da:.0%}**")
    else:
        st.write("Directional agreement: not applicable (no shared top-3 features).")

    st.header("In plain language")
    top = sw.abs().nlargest(3).index
    parts = [f"{f} ({'raises' if sw[f] > 0 else 'lowers'} the risk)" for f in top]
    st.write(f"The model estimates a **{p:.0%}** chance this customer misses next month's payment, "
             f"compared with about {base:.0%} for an average customer. According to SHAP, the most "
             f"influential factors are: {', '.join(parts)}.")
    fid = "low, so treat LIME's ranking with caution" if r2 < 0.3 else ("moderate" if r2 < 0.6 else "high")
    st.info("**Limitations:** These explanations describe how the model behaves, not why the customer "
            "will actually behave a certain way, and they do not show cause and effect. "
            f"LIME is an approximation built from random nearby cases; its fidelity here is {fid}, "
            "and its results can change slightly between runs. Several bill and payment columns are "
            "closely related, so credit can be split between them differently by each method. "
            "The model is trained on one dataset from one period and should not be the sole basis "
            "for real lending decisions.")