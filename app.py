import json, joblib, numpy as np, pandas as pd, streamlit as st
import cloudpickle, shap, matplotlib.pyplot as plt
from sklearn.utils import check_random_state

st.set_page_config(page_title="Credit Default Explainer", page_icon="💳", layout="wide")

# ---------- load saved artifacts (no training happens here) ----------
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
    with open("lime_explainer.pkl", "rb") as f:
        lime = cloudpickle.load(f)
    return model, meta, train, sh, lime

model, meta, train, shap_exp, lime_exp = load()
feats, rng = meta["features"], meta["ranges"]
med = train.median()

CAT = {"SEX": {1: "Male", 2: "Female"},
       "EDUCATION": {1: "Graduate school", 2: "University", 3: "High school", 4: "Other"},
       "MARRIAGE": {1: "Married", 2: "Single", 3: "Other"}}
GROUPS = {"Repayment status (PAY_1-6)": [f"PAY_{i}" for i in range(1, 7)],
          "Bill amounts (BILL_AMT1-6)": [f"BILL_AMT{i}" for i in range(1, 7)],
          "Payment amounts (PAY_AMT1-6)": [f"PAY_AMT{i}" for i in range(1, 7)],
          "Credit limit": ["LIMIT_BAL"],
          "Demographics": ["SEX", "EDUCATION", "MARRIAGE", "AGE"]}

def example(kind):
    v = {c: int(med[c]) for c in feats}
    if kind == "high":
        v.update(PAY_1=2, PAY_2=2, PAY_3=2, PAY_4=2, LIMIT_BAL=30000)
    elif kind == "low":
        v.update(PAY_1=-1, PAY_2=-1, PAY_3=-1, LIMIT_BAL=300000)
    return v

# ---------- session state for inputs ----------
if "vals" not in st.session_state:
    st.session_state.vals = example("median")
    st.session_state.run = False

# ---------- helpers ----------
def validate(v):
    return [f"{c} must be between {rng[c][0]:.0f} and {rng[c][1]:.0f}"
            for c in feats if not (rng[c][0] <= v[c] <= rng[c][1])]

def explain(xdf, seed=0, n=5000):
    xr = xdf.values.astype(float)[0]
    p = float(model.predict_proba(xdf)[0, 1])
    rs = check_random_state(seed)                       # reseed all three references
    lime_exp.random_state = rs; lime_exp.base.random_state = rs
    lime_exp.discretizer.random_state = rs
    e = lime_exp.explain_instance(xr, lambda a: model.predict_proba(pd.DataFrame(a, columns=feats)),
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
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.barh(t.index, t.values, color=["tab:red" if v > 0 else "tab:blue" for v in t.values])
    ax.set_title(title); ax.axvline(0, color="k", lw=.5); plt.tight_layout()
    return fig

def waterfall(sw, base, p, k=8):
    top = sw.reindex(sw.abs().nlargest(k).index)
    rest = sw.drop(top.index).sum()
    labels = ["Baseline"] + list(top.index) + ["All other"] + ["Prediction"]
    steps = [base] + list(top.values) + [rest]
    cum = np.cumsum(steps)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    left = 0
    for i, (lab, s) in enumerate(zip(labels[:-1], steps)):
        if i == 0:
            ax.barh(i, s, color="gray"); left = s
        else:
            ax.barh(i, s, left=left, color="tab:red" if s > 0 else "tab:blue"); left += s
    ax.barh(len(labels) - 1, p, color="black")
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis(); ax.set_xlabel("Probability of default"); plt.tight_layout()
    return fig

def gauge(p):
    fig, ax = plt.subplots(figsize=(5, 1.0))
    ax.barh(0, 1, color="#e6e6e6"); ax.barh(0, p, color="tab:green" if p < .3 else ("orange" if p < .5 else "tab:red"))
    ax.axvline(0.5, color="k", ls="--", lw=1); ax.set_xlim(0, 1); ax.axis("off")
    ax.text(0.5, -0.65, "cutoff 0.5", ha="center", fontsize=7); plt.tight_layout()
    return fig

# ---------- header ----------
st.title("💳 Credit Card Default: Prediction and Explanation")
st.caption("Estimates the chance a customer misses next month's payment, then explains the "
           "estimate with two methods (LIME and SHAP), both on the probability scale. "
           "Dataset: UCI Default of Credit Card Clients (Taiwan, 2005).")

tab_in, tab_res, tab_exp, tab_diag, tab_about = st.tabs(
    ["1. Input", "2. Prediction", "3. Explanations", "4. Diagnostics and agreement", "5. About and limits"])

# ---------- tab 1: input ----------
with tab_in:
    st.write("Load an example customer or enter your own values, then click **Predict and explain**.")
    b1, b2, b3 = st.columns(3)
    if b1.button("Typical customer"): st.session_state.vals = example("median"); st.rerun()
    if b2.button("High-risk example (late payments, low limit)"): st.session_state.vals = example("high"); st.rerun()
    if b3.button("Low-risk example (on time, high limit)"): st.session_state.vals = example("low"); st.rerun()
    with st.form("f"):
        cols = st.columns(3); vals = {}
        cur = st.session_state.vals
        for i, c in enumerate(feats):
            with cols[i % 3]:
                if c in CAT:
                    opts = list(CAT[c]); vals[c] = st.selectbox(c, opts, index=opts.index(int(cur[c])),
                                                                format_func=lambda k, c=c: CAT[c][k])
                elif c.startswith("PAY_") and not c.startswith("PAY_AMT"):
                    opts = list(range(-2, 9)); vals[c] = st.selectbox(
                        c, opts, index=opts.index(int(cur[c])),
                        help="-2/-1/0 = no delay or unused; 1-8 = months of payment delay")
                else:
                    lo, hi = int(rng[c][0]), int(rng[c][1])
                    vals[c] = st.number_input(c, min_value=lo, max_value=hi, value=int(cur[c]), step=1,
                                              help=f"Allowed range {lo} to {hi}")
        go = st.form_submit_button("Predict and explain", type="primary")
    if go:
        st.session_state.vals = vals; st.session_state.run = True

# ---------- compute ----------
ready = st.session_state.run
if ready:
    v = st.session_state.vals
    errs = validate(v)
    if errs:
        with tab_in: st.error("Invalid input:\n- " + "\n- ".join(errs))
        ready = False
    else:
        xdf = pd.DataFrame([v], columns=feats).astype(float)
        with st.spinner("Computing explanations..."):
            p, r2, lp, lw, sw, base = explain(xdf)

if not ready:
    for t in (tab_res, tab_exp, tab_diag):
        with t: st.info("Enter values in tab 1 and click **Predict and explain**.")
else:
    # ---------- tab 2: prediction ----------
    with tab_res:
        a, b, c = st.columns(3)
        a.metric("Probability of default", f"{p:.1%}")
        b.metric("Probability of no default", f"{1-p:.1%}")
        level = "Low" if p < .3 else ("Medium" if p < .5 else "High")
        c.metric("Risk level", level, help="Low < 30%, Medium 30-50%, High >= 50% (cutoff 0.5)")
        st.pyplot(gauge(p))
        st.write("Predicted class (cutoff 0.5): **" + ("DEFAULT" if p >= 0.5 else "NO DEFAULT") + "**")
        top = sw.abs().nlargest(3).index
        parts = [f"**{f}** ({'raises' if sw[f] > 0 else 'lowers'} the risk)" for f in top]
        st.subheader("In plain language")
        st.write(f"The model estimates a **{p:.0%}** chance that this customer misses next month's payment, "
                 f"compared with about {base:.0%} for an average customer. According to SHAP, the most "
                 f"influential factors are: {', '.join(parts)}.")
        with st.expander("What does this number mean?"):
            st.write("It is the share of similar past customers the model expects to miss a payment. "
                     "It is an estimate from patterns in historical data, not a certainty about this person.")

        st.subheader("What-if: change the last month's repayment status")
        new_pay1 = st.slider("PAY_1 (-2 to 8)", -2, 8, int(v["PAY_1"]))
        alt = pd.DataFrame([{**v, "PAY_1": new_pay1}], columns=feats).astype(float)
        p_alt = float(model.predict_proba(alt)[0, 1])
        st.write(f"With PAY_1 = {new_pay1}, the probability of default would be **{p_alt:.1%}** "
                 f"({p_alt - p:+.1%} versus your input).")

    # ---------- tab 3: explanations ----------
    with tab_exp:
        st.write("Red bars push the estimate toward default, blue bars push it away.")
        c1, c2 = st.columns(2)
        c1.pyplot(bar(lw, "LIME: local weights")); c2.pyplot(bar(sw, "SHAP: contributions (probability)"))
        with st.expander("What does this mean?"):
            st.write("**SHAP** splits the gap between the average prediction and this customer's prediction "
                     "among the features, so the pieces add up exactly. **LIME** fits a simple model on "
                     "slightly altered copies of this customer, and its weights describe that simple model. "
                     "The two methods can rank features differently, especially when columns are related.")
        st.subheader("SHAP waterfall: from the average customer to this prediction")
        st.pyplot(waterfall(sw, base, p))
        st.subheader("Grouped view: which kind of information matters most?")
        gs = pd.Series({g: sw[cols].sum() for g, cols in GROUPS.items()})
        gl = pd.Series({g: lw[cols].sum() for g, cols in GROUPS.items()})
        g1, g2 = st.columns(2)
        g1.pyplot(bar(gl, "LIME (summed per group)")); g2.pyplot(bar(gs, "SHAP (summed per group)"))
        st.caption("Bill and payment columns are strongly related (the six bill columns correlate about 0.89), "
                   "so grouping them gives a steadier picture than single columns. Summing LIME weights is a "
                   "heuristic. SHAP sums are exact.")

    # ---------- tab 4: diagnostics ----------
    with tab_diag:
        d1, d2 = st.columns(2)
        with d1:
            st.subheader("LIME diagnostics")
            fid = "low" if r2 < 0.3 else ("moderate" if r2 < 0.6 else "high")
            st.write(f"Local weighted fidelity (R²): **{r2:.3f}** ({fid})")
            st.write(f"Black-box prediction: **{p:.3f}**  |  LIME surrogate prediction: **{lp:.3f}**")
            if abs(p - lp) > 0.15:
                st.warning("LIME's local model differs noticeably from the real model here. Interpret LIME with caution.")
            with st.expander("What does this mean?"):
                st.write("R² says how well LIME's simple model matches the real model near this customer "
                         "(1 is perfect). A low value means LIME's ranking is less trustworthy. "
                         "Fidelity and the prediction gap measure different things.")
        with d2:
            st.subheader("SHAP diagnostics (probability scale)")
            recon = base + sw.sum()
            st.write(f"Baseline (expected value): **{base:.3f}**")
            st.write(f"Reconstructed output (baseline + sum of contributions): **{recon:.3f}**")
            st.write(f"Absolute reconstruction error: **{abs(recon - p):.2e}**")
            with st.expander("What does this mean?"):
                st.write("SHAP's contributions should add up to the model's output. An error near zero "
                         "confirms the explanation is exact on the probability scale.")
        tl, ts = list(lw.abs().nlargest(3).index), list(sw.abs().nlargest(3).index)
        shared = [f for f in tl if f in ts]
        st.subheader("Agreement between LIME and SHAP")
        st.write(f"LIME top 3: {tl}  \nSHAP top 3: {ts}")
        st.write(f"Top-3 agreement: **{len(shared)}/3 = {len(shared)/3:.2f}**")
        if shared:
            da = np.mean([np.sign(lw[f]) == np.sign(sw[f]) for f in shared])
            st.write(f"Directional agreement on shared features: **{da:.0%}**")
        else:
            st.write("Directional agreement: not applicable (no shared top-3 features).")
        with st.expander("What does this mean?"):
            st.write("Agreement is the share of the top-3 features that both methods list. "
                     "Low agreement does not mean one method is wrong. Related columns, such as the six "
                     "bill amounts, can split credit differently between methods.")

# ---------- tab 5: about ----------
with tab_about:
    st.subheader("Limitations")
    st.write("- These explanations describe how the **model** behaves, not why a person will act a certain way, "
             "and they do not show cause and effect.\n"
             "- LIME is an approximation built from random nearby cases. Its fidelity varies by customer and its "
             "lower-ranked features can change between runs.\n"
             "- Related bill and payment columns make single-feature rankings less stable.\n"
             "- The model catches roughly one third of actual defaulters at the 0.5 cutoff.\n"
             "- The data is one dataset from Taiwan in 2005 and may not apply elsewhere.\n"
             "- Sex and marital status are model inputs, which raises fairness concerns. "
             "This tool must not be the sole basis for real lending decisions.")
    st.subheader("How it works")
    st.write("An XGBoost model, trained once and saved, makes the prediction. A saved SHAP explainer and a saved "
             "LIME explainer (kernel width 1.0, reseeded on every request) produce the explanations. "
             "Nothing is retrained when you click Predict.")