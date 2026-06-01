import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from scipy.stats import (
    norm, lognorm, expon, gamma, weibull_min, beta as beta_dist,
    uniform, triang, logistic, cauchy, laplace, erlang,
    poisson, binom, geom, nbinom, kstest
)
import re, warnings, datetime
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="KLOUPROB · by KLOUFRENS",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CSS — PALETA ACADÉMICA KLOUFRENS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }
.stApp { background: #F8F9FA; color: #333333; }
[data-testid="stSidebar"] { background: #FFFFFF !important; border-right: 1px solid #DEE2E6; }
.kp-header { background: linear-gradient(135deg,#FFFFFF 0%,#F1F3F5 100%); border:1px solid #DEE2E6; border-radius:16px; padding:1.2rem 2rem; margin-bottom:1.5rem; display:flex; align-items:center; justify-content:space-between; box-shadow:0 2px 4px rgba(0,0,0,0.04); }
.kp-logo { display:flex; align-items:center; gap:16px; }
.kp-icon { width:52px; height:52px; background:linear-gradient(135deg,#C8102E,#800020); border-radius:12px; display:flex; align-items:center; justify-content:center; font-weight:700; font-size:18px; color:#fff; box-shadow:0 4px 10px rgba(128,0,32,0.25); }
.kp-title { font-size:28px; font-weight:700; letter-spacing:2px; background:linear-gradient(135deg,#C8102E,#800020); -webkit-background-clip:text; -webkit-text-fill-color:transparent; background-clip:text; }
.kp-subtitle { font-size:11px; color:#6C757D; letter-spacing:3px; text-transform:uppercase; margin-top:2px; font-weight:600; }
.kp-badge { background:rgba(200,16,46,0.08); border:1px solid rgba(200,16,46,0.2); color:#C8102E; padding:6px 16px; border-radius:20px; font-size:12px; font-family:'JetBrains Mono',monospace; letter-spacing:1px; font-weight:600; }
.metric-row { display:grid; grid-template-columns:repeat(5,1fr); gap:12px; margin-bottom:1.5rem; }
.metric-card { background:#FFFFFF; border:1px solid #DEE2E6; border-radius:12px; padding:16px; text-align:center; border-bottom:3px solid #800020; box-shadow:0 2px 4px rgba(0,0,0,0.03); }
.metric-label { font-size:10px; color:#6C757D; text-transform:uppercase; letter-spacing:1.5px; margin-bottom:6px; font-weight:600; }
.metric-value { font-size:20px; font-weight:700; font-family:'JetBrains Mono',monospace; color:#800020; }
.metric-value.muted { color:#333333; }
.section-label { font-size:10px; font-weight:700; color:#800020; letter-spacing:2px; text-transform:uppercase; margin-bottom:8px; margin-top:16px; }
.detail-panel { background:#FFFFFF; border:1px solid #DEE2E6; border-radius:16px; padding:1.5rem; box-shadow:0 4px 6px rgba(0,0,0,0.03); }
.detail-dist-name { font-size:22px; font-weight:700; color:#800020; margin-bottom:4px; }
.param-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:10px; margin:1rem 0; }
.param-card { background:#F8F9FA; border:1px solid #DEE2E6; border-radius:10px; padding:12px; text-align:center; }
.param-name { font-size:10px; color:#6C757D; text-transform:uppercase; letter-spacing:1px; margin-bottom:4px; font-weight:600; }
.param-value { font-size:15px; font-weight:600; color:#C8102E; font-family:'JetBrains Mono',monospace; }
.kp-divider { border:none; border-top:1px solid #DEE2E6; margin:1rem 0; }
.stButton > button { background:linear-gradient(135deg,#C8102E,#800020) !important; color:#fff !important; border:none !important; font-family:'Space Grotesk',sans-serif !important; font-weight:700 !important; border-radius:10px !important; box-shadow:0 4px 6px rgba(128,0,32,0.2) !important; }
.stButton > button:hover { opacity:0.9 !important; transform:translateY(-2px) !important; }
.help-card { background:#FFFFFF; border:1px solid #DEE2E6; border-radius:14px; padding:1.4rem 1.6rem; margin-bottom:1rem; box-shadow:0 2px 4px rgba(0,0,0,0.02); }
.help-title { font-size:16px; font-weight:700; color:#800020; margin-bottom:10px; }
.help-body { font-size:13px; color:#333333; line-height:1.8; }
.help-body b { color:#C8102E; }
.report-section { background:#FFFFFF; border:1px solid #DEE2E6; border-radius:14px; padding:1.5rem; margin-bottom:1rem; box-shadow:0 2px 4px rgba(0,0,0,0.02); }
.kp-footer { display:flex; align-items:center; justify-content:center; gap:20px; padding:1.2rem; border-top:1px solid #DEE2E6; margin-top:2rem; font-size:11px; color:#6C757D; font-family:'JetBrains Mono',monospace; font-weight:600; }
.epn-circle { width:38px; height:38px; background:linear-gradient(135deg,#C8102E,#800020); border-radius:50%; border:2px solid #800020; display:flex; align-items:center; justify-content:center; font-size:10px; font-weight:700; color:#FFFFFF; box-shadow:0 2px 4px rgba(128,0,32,0.3); }
.epn-text { font-size:10px; color:#6C757D; line-height:1.4; }
.epn-text b { color:#800020; font-size:11px; }
.stTabs [role="tab"] { color:#6C757D; font-weight:600; }
.stTabs [aria-selected="true"] { color:#C8102E !important; border-bottom:3px solid #C8102E !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="kp-header">
  <div class="kp-logo">
    <div class="kp-icon">KP</div>
    <div>
      <div class="kp-title">KLOUPROB</div>
      <div class="kp-subtitle">by KLOUFRENS · Ajuste de Distribuciones de Probabilidad</div>
    </div>
  </div>
  <div class="kp-badge">Concurso Simulación 2026A</div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# REGISTRY
# ─────────────────────────────────────────────
DISTRIBUTIONS = {
    "Normal":        {"type": "continuous", "color": "#C8102E"},
    "Lognormal":     {"type": "continuous", "color": "#800020"},
    "Exponencial":   {"type": "continuous", "color": "#1f77b4"},
    "Gamma":         {"type": "continuous", "color": "#2ca02c"},
    "Weibull":       {"type": "continuous", "color": "#ff7f0e"},
    "Beta":          {"type": "continuous", "color": "#9467bd"},
    "Uniforme":      {"type": "continuous", "color": "#8c564b"},
    "Triangular":    {"type": "continuous", "color": "#e377c2"},
    "Logistica":     {"type": "continuous", "color": "#7f7f7f"},
    "Cauchy":        {"type": "continuous", "color": "#bcbd22"},
    "Laplace":       {"type": "continuous", "color": "#17becf"},
    "Erlang":        {"type": "continuous", "color": "#d62728"},
    "Poisson":       {"type": "discrete",   "color": "#1f77b4"},
    "Binomial":      {"type": "discrete",   "color": "#ff7f0e"},
    "Geometrica":    {"type": "discrete",   "color": "#2ca02c"},
    "Binomial Neg.": {"type": "discrete",   "color": "#9467bd"},
}

# Display names (with accents/unicode) for UI only
DISPLAY_NAMES = {
    "Normal": "Normal", "Lognormal": "Lognormal", "Exponencial": "Exponencial",
    "Gamma": "Gamma", "Weibull": "Weibull", "Beta": "Beta",
    "Uniforme": "Uniforme", "Triangular": "Triangular",
    "Logistica": "Logística", "Cauchy": "Cauchy", "Laplace": "Laplace",
    "Erlang": "Erlang", "Poisson": "Poisson", "Binomial": "Binomial",
    "Geometrica": "Geométrica", "Binomial Neg.": "Binomial Neg.",
}

# Formulas for display (unicode OK here, just strings)
FORMULAS = {
    "Normal":        "f(x) = (1/s*sqrt(2pi)) * exp(-(x-mu)^2 / 2s^2)",
    "Lognormal":     "f(x) = (1/x*s*sqrt(2pi)) * exp(-(ln x - mu)^2 / 2s^2)",
    "Exponencial":   "f(x) = lambda * exp(-lambda*(x-loc))",
    "Gamma":         "f(x) = beta^alpha * x^(alpha-1) * exp(-beta*x) / Gamma(alpha)",
    "Weibull":       "f(x) = (k/lambda)*(x/lambda)^(k-1) * exp(-(x/lambda)^k)",
    "Beta":          "f(x) = x^(alpha-1)*(1-x)^(beta-1) / B(alpha,beta)  [normalizado]",
    "Uniforme":      "f(x) = 1/(b-a)   para x en [a, b]",
    "Triangular":    "Triangulo en [a, c(moda), b]",
    "Logistica":     "f(x) = exp(-z) / (s*(1+exp(-z))^2)",
    "Cauchy":        "f(x) = 1 / (pi*gamma*(1+((x-x0)/gamma)^2))",
    "Laplace":       "f(x) = (1/2b) * exp(-|x-mu|/b)",
    "Erlang":        "f(x) = lambda^k * x^(k-1) * exp(-lambda*x) / (k-1)!",
    "Poisson":       "P(X=k) = exp(-lambda) * lambda^k / k!",
    "Binomial":      "P(X=k) = C(n,k) * p^k * (1-p)^(n-k)",
    "Geometrica":    "P(X=k) = p * (1-p)^(k-1)",
    "Binomial Neg.": "P(X=k) = C(r+k-1,k) * p^r * (1-p)^k",
}

# PDF-safe parameter name map (no unicode symbols)
PDF_PARAM_NAMES = {
    "mu": "mu", "sigma": "sigma", "loc": "loc", "escala": "escala",
    "alpha": "alpha", "beta": "beta", "k": "k", "lambda": "lambda",
    "a": "a", "b": "b", "c(moda)": "c(moda)", "s": "s",
    "x0": "x0", "gamma": "gamma", "r": "r", "p": "p", "n": "n",
    "lambda=1/esc": "lambda",
}

def safe_param_name(k):
    """Convert Unicode param key to ASCII-safe for PDF."""
    replacements = {
        "μ": "mu", "σ": "sigma", "α": "alpha", "β": "beta",
        "γ": "gamma", "λ": "lambda", "x₀": "x0",
    }
    for u, a in replacements.items():
        k = k.replace(u, a)
    return k

DIST_INFO = {
    "Normal":        ("🔴", "La clásica campana de Gauss. Ideal para errores de medición o variables naturales simétricas.", "Simétrica, mu controla el centro, sigma la dispersión."),
    "Lognormal":     ("🍷", "Usada cuando el logaritmo de los datos sigue una Normal. Típica en tiempos de reparación e ingresos.", "Siempre positiva, con sesgo a la derecha."),
    "Exponencial":   ("🔵", "Modela el tiempo entre eventos en un proceso de Poisson. Ej: tiempo entre llegadas de clientes.", "Sin memoria: P(X>s+t|X>s) = P(X>t)."),
    "Gamma":         ("🟢", "Generalización de la Exponencial. Modela tiempos de espera de múltiples eventos.", "alpha controla forma, beta la escala."),
    "Weibull":       ("🟠", "Muy usada en ingeniería de confiabilidad para modelar tiempos de vida y tasas de fallo.", "k<1: tasa decreciente; k=1: Exponencial; k>1: tasa creciente."),
    "Beta":          ("🟣", "Distribución acotada en [0,1]. Ideal para proporciones, tasas de error o probabilidades.", "Muy flexible: puede ser U, J, campana o uniforme."),
    "Uniforme":      ("🟤", "Todos los valores entre a y b son igualmente probables.", "Máxima incertidumbre entre dos límites conocidos."),
    "Triangular":    ("🩷", "Definida por mínimo, moda y máximo. Útil cuando se tienen estimaciones de expertos.", "Fácil de interpretar y muy usada en simulación."),
    "Logistica":     ("🔘", "Similar a la Normal pero con colas más pesadas. Usada en regresión logística.", "Simétrica alrededor de mu."),
    "Cauchy":        ("🟡", "Distribución de colas muy pesadas. No tiene media ni varianza definidas.", "Útil para fenómenos extremos e impredecibles."),
    "Laplace":       ("🩵", "También llamada doble exponencial. Colas más pesadas que la Normal.", "Robusta ante outliers."),
    "Erlang":        ("🔴", "Caso especial de la Gamma con k entero. Suma de k variables Exponenciales.", "Usada en teoría de colas (Erlang-B, Erlang-C)."),
    "Poisson":       ("🔵", "Número de eventos en un intervalo de tiempo fijo. Ej: llamadas por hora.", "Discreta. Media = Varianza = lambda."),
    "Binomial":      ("🟠", "Número de éxitos en n ensayos independientes con probabilidad p.", "Discreta. Converge a Normal para n grande."),
    "Geometrica":    ("🟢", "Número de ensayos hasta el primer éxito.", "Discreta. Única distribución discreta sin memoria."),
    "Binomial Neg.": ("🟣", "Número de ensayos hasta obtener r éxitos.", "Generalización de la Geométrica."),
}

# ─────────────────────────────────────────────
# PLOT LAYOUT
# ─────────────────────────────────────────────
PLOT_BG = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#FFFFFF",
    font=dict(color="#333333", family="Space Grotesk"),
    xaxis=dict(gridcolor="#E9ECEF", zerolinecolor="#E9ECEF", linecolor="#DEE2E6"),
    yaxis=dict(gridcolor="#E9ECEF", zerolinecolor="#E9ECEF", linecolor="#DEE2E6"),
    margin=dict(l=50, r=20, t=40, b=50),
)

def make_layout(**extra):
    layout = dict(PLOT_BG)
    layout.update(extra)
    return layout

# ─────────────────────────────────────────────
# FITTING ENGINE
# ─────────────────────────────────────────────
def fit_distribution(name, data):
    d = data
    try:
        if name == "Normal":
            mu, sigma = norm.fit(d)
            return {"mu": mu, "sigma": sigma}, norm(mu, sigma)
        elif name == "Lognormal":
            if np.any(d <= 0): return None, None
            s, loc, scale = lognorm.fit(d, floc=0)
            return {"sigma": s, "loc": loc, "escala": scale}, lognorm(s, loc, scale)
        elif name == "Exponencial":
            loc, scale = expon.fit(d)
            return {"loc": loc, "lambda": round(1/scale, 5)}, expon(loc, scale)
        elif name == "Gamma":
            a, loc, scale = gamma.fit(d, floc=min(d)*0.99)
            return {"alpha": a, "loc": loc, "escala": scale}, gamma(a, loc, scale)
        elif name == "Weibull":
            c, loc, scale = weibull_min.fit(d, floc=min(d)*0.99)
            return {"k": c, "loc": loc, "lambda": scale}, weibull_min(c, loc, scale)
        elif name == "Beta":
            mn, mx = min(d), max(d)
            if mx == mn: return None, None
            dn = np.clip((d - mn) / (mx - mn + 1e-10), 1e-6, 1-1e-6)
            a, b, _, _ = beta_dist.fit(dn, floc=0, fscale=1)
            inner = beta_dist(a, b)
            class ScB:
                def __init__(self): self.mn=mn; self.mx=mx; self._d=inner
                def pdf(self, x): xn=np.clip((np.array(x)-mn)/(mx-mn+1e-10),0,1); return self._d.pdf(xn)/(mx-mn+1e-10)
                def cdf(self, x): xn=np.clip((np.array(x)-mn)/(mx-mn+1e-10),0,1); return self._d.cdf(xn)
                def ppf(self, q): return self._d.ppf(q)*(mx-mn)+mn
                def logpdf(self, x): v=self.pdf(x); return np.log(np.where(v>0,v,1e-300))
            return {"alpha": a, "beta": b, "a": mn, "b": mx}, ScB()
        elif name == "Uniforme":
            loc, scale = uniform.fit(d)
            return {"a": loc, "b": loc+scale}, uniform(loc, scale)
        elif name == "Triangular":
            mn, mx = min(d), max(d)
            cv = np.clip((np.mean(d)-mn)/(mx-mn+1e-10), 0.01, 0.99)
            return {"a": mn, "moda": round(mn+cv*(mx-mn),4), "b": mx}, triang(cv, loc=mn, scale=mx-mn)
        elif name == "Logistica":
            loc_, s_ = logistic.fit(d)
            return {"mu": loc_, "s": s_}, logistic(loc_, s_)
        elif name == "Cauchy":
            loc_, s_ = cauchy.fit(d)
            return {"x0": loc_, "gamma": s_}, cauchy(loc_, s_)
        elif name == "Laplace":
            loc_, s_ = laplace.fit(d)
            return {"mu": loc_, "b": s_}, laplace(loc_, s_)
        elif name == "Erlang":
            a_, loc_, scale_ = gamma.fit(d, floc=0)
            k = max(1, round(a_))
            return {"k": k, "lambda": round(1/scale_,5)}, erlang(k, loc=loc_, scale=scale_)
        elif name == "Poisson":
            lam = np.mean(d)
            return {"lambda": lam}, poisson(lam)
        elif name == "Binomial":
            n_ = max(1, int(np.max(d)))
            p_ = np.clip(np.mean(d)/n_, 0.001, 0.999)
            return {"n": n_, "p": p_}, binom(n_, p_)
        elif name == "Geometrica":
            p_ = np.clip(1/np.mean(d), 0.001, 0.999)
            return {"p": p_}, geom(p_)
        elif name == "Binomial Neg.":
            m = np.mean(d); v = np.var(d)
            if v <= m: return None, None
            p_ = np.clip(m/v, 0.001, 0.999)
            r_ = max(1, round(m**2/(v-m)))
            return {"r": r_, "p": p_}, nbinom(r_, p_)
    except Exception:
        pass
    return None, None

def compute_stats(data, name, params, frozen):
    n = len(data)
    r = {"name": name, "params": params, "frozen": frozen,
         "color": DISTRIBUTIONS[name]["color"], "dtype": DISTRIBUTIONS[name]["type"]}
    try:
        ll = float(np.sum(frozen.logpdf(data) if r["dtype"]=="continuous" else frozen.logpmf(data)))
        k  = len(params)
        r["ll"]  = ll
        r["aic"] = 2*k - 2*ll
        r["bic"] = k*np.log(n) - 2*ll
    except Exception:
        r["ll"] = r["aic"] = r["bic"] = float("nan")
    if r["dtype"] == "continuous":
        try:
            ks, pv = kstest(data, frozen.cdf)
            r["ks_stat"] = float(ks); r["ks_pval"] = float(pv)
        except Exception:
            r["ks_stat"] = r["ks_pval"] = float("nan")
        try:
            sd = np.sort(data)
            F  = np.clip(np.array([frozen.cdf(x) for x in sd]), 1e-10, 1-1e-10)
            i  = np.arange(1, n+1)
            S  = float(np.sum((2*i-1)*(np.log(F)+np.log(1-F[::-1]))))
            r["ad_stat"] = max(0.0, -n - S/n)
        except Exception:
            r["ad_stat"] = float("nan")
    else:
        r["ks_stat"] = r["ks_pval"] = r["ad_stat"] = float("nan")
    pv = r.get("ks_pval", float("nan"))
    r["fit_label"] = ("Excelente" if not np.isnan(pv) and pv > 0.10 else
                      "Aceptable" if not np.isnan(pv) and pv > 0.05 else
                      "Deficiente" if not np.isnan(pv) else "N/A")
    r["fit_icon"]  = ("✅" if r["fit_label"]=="Excelente" else
                      "⚠️" if r["fit_label"]=="Aceptable" else
                      "❌" if r["fit_label"]=="Deficiente" else "")
    return r

def generate_demo(dist_name, n=300):
    rng = np.random.default_rng(42)
    if dist_name == "Normal":        return rng.normal(50, 10, n)
    elif dist_name == "Exponencial": return rng.exponential(20, n)
    elif dist_name == "Lognormal":   return rng.lognormal(3, 0.5, n)
    elif dist_name == "Weibull":     return rng.weibull(2, n) * 30
    elif dist_name == "Gamma":       return rng.gamma(3, 5, n)
    elif dist_name == "Uniforme":    return rng.uniform(10, 50, n)
    elif dist_name == "Poisson":     return rng.poisson(5, n).astype(float)
    elif dist_name == "Binomial":    return rng.binomial(20, 0.4, n).astype(float)
    return rng.normal(0, 1, n)

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="section-label">📊 Datos de entrada</div>', unsafe_allow_html=True)
    input_mode = st.radio("Modo", ["Manual","Archivo CSV/TXT","Demo"], horizontal=True, label_visibility="collapsed")

    if input_mode == "Manual":
        raw_text = st.text_area("Ingresa tus datos", placeholder="12.3, 14.1, 9.8 ...\no en columna:\n10.2\n11.8", height=140)
        if st.button("📥 Cargar datos", use_container_width=True):
            # MAGIA 1: Convertir comas a puntos decimales
            clean_text = re.sub(r'(\d),(\d)', r'\1.\2', raw_text)
            nums = [float(x) for x in re.split(r"[\s,;\n\t]+", clean_text.strip()) if x]
            if len(nums) >= 5:
                st.session_state["data"] = np.array(nums)
                st.success(f"✓ {len(nums)} datos cargados")
            else:
                st.error("Ingresa al menos 5 valores")
                
    elif input_mode == "Archivo CSV/TXT":
        uploaded = st.file_uploader("Sube tu archivo", type=["csv","txt","dat"])
        if uploaded:
            content = uploaded.read().decode("utf-8", errors="ignore")
            # MAGIA 2: Si el CSV tiene comas como decimales, las convierte a puntos para no dividir los números
            content = re.sub(r'(\d),(\d)', r'\1.\2', content)
            nums = [float(x) for x in re.split(r"[\s,;\n\t]+", content) if x and not x.isalpha()]
            if len(nums) >= 5:
                st.session_state["data"] = np.array(nums)
                st.success(f"✓ {len(nums)} datos desde {uploaded.name}")
            else:
                st.error("Sin suficientes datos numéricos")
                
    else:
        demo_dist = st.selectbox("Distribución demo", ["Normal","Exponencial","Lognormal","Weibull","Gamma","Uniforme","Poisson","Binomial"])
        demo_n    = st.slider("N datos", 50, 2000, 300, 50)
        if st.button("🎲 Generar datos demo", use_container_width=True):
            st.session_state["data"] = generate_demo(demo_dist, demo_n)
            st.success(f"✓ {demo_n} datos ({demo_dist})")

    if "data" in st.session_state:
        d = st.session_state["data"]
        st.markdown('<hr class="kp-divider">', unsafe_allow_html=True)
        st.markdown('<div class="section-label">📈 Resumen rápido</div>', unsafe_allow_html=True)
        c1,c2 = st.columns(2)
        c1.metric("N", f"{len(d):,}"); c2.metric("Media", f"{np.mean(d):.3f}")
        c1.metric("Desv.Est.", f"{np.std(d,ddof=1):.3f}"); c2.metric("Mín/Máx", f"{np.min(d):.2f}/{np.max(d):.2f}")

    st.markdown('<hr class="kp-divider">', unsafe_allow_html=True)
    st.markdown('<div class="section-label">🎯 Distribuciones</div>', unsafe_allow_html=True)
    cont_dists = [k for k,v in DISTRIBUTIONS.items() if v["type"]=="continuous"]
    disc_dists  = [k for k,v in DISTRIBUTIONS.items() if v["type"]=="discrete"]
    st.caption("Continuas"); sel_cont=[]
    cols=st.columns(2)
    defaults_on = {"Normal","Lognormal","Exponencial","Gamma","Weibull","Uniforme"}
    for i,dn in enumerate(cont_dists):
        with cols[i%2]:
            lbl = DISPLAY_NAMES.get(dn, dn)
            if st.checkbox(lbl, value=dn in defaults_on, key=f"cb_{dn}"): sel_cont.append(dn)
    st.caption("Discretas"); sel_disc=[]
    cols2=st.columns(2)
    for i,dn in enumerate(disc_dists):
        with cols2[i%2]:
            lbl = DISPLAY_NAMES.get(dn, dn)
            if st.checkbox(lbl, value=False, key=f"cb_{dn}"): sel_disc.append(dn)
    selected_dists = sel_cont + sel_disc

    st.markdown('<hr class="kp-divider">', unsafe_allow_html=True)
    st.markdown('<div class="section-label">⚙️ Configuración</div>', unsafe_allow_html=True)
    alpha       = st.select_slider("Nivel α", [0.01,0.05,0.10], value=0.05)
    n_bins_auto = st.checkbox("Bins automáticos", value=True)
    n_bins      = None if n_bins_auto else st.slider("Bins", 5, 100, 20)
    st.markdown("<br>", unsafe_allow_html=True)
    run_btn = st.button("⚡ Ajustar distribuciones", use_container_width=True, type="primary")

# ─────────────────────────────────────────────
# EMPTY STATE
# ─────────────────────────────────────────────
if "data" not in st.session_state:
    st.markdown("""
    <div style="text-align:center;padding:4rem 2rem;">
      <div style="font-size:64px;margin-bottom:1rem">📊</div>
      <div style="font-size:24px;color:#800020;margin-bottom:8px;font-weight:700">Bienvenido a KLOUPROB</div>
      <div style="font-size:16px;color:#6C757D">1. Ingresa datos → 2. Selecciona distribuciones → 3. ⚡ Ajustar</div>
    </div>""", unsafe_allow_html=True)
    st.stop()

data_arr = st.session_state["data"]
n_data   = len(data_arr)
mean_    = np.mean(data_arr); std_  = np.std(data_arr, ddof=1)
skew_    = float(stats.skew(data_arr)); kurt_ = float(stats.kurtosis(data_arr))

st.markdown(f"""
<div class="metric-row">
  <div class="metric-card"><div class="metric-label">N</div><div class="metric-value">{n_data:,}</div></div>
  <div class="metric-card"><div class="metric-label">Media</div><div class="metric-value muted">{mean_:.4f}</div></div>
  <div class="metric-card"><div class="metric-label">Desv. Est.</div><div class="metric-value muted">{std_:.4f}</div></div>
  <div class="metric-card"><div class="metric-label">Asimetría</div><div class="metric-value muted">{skew_:.4f}</div></div>
  <div class="metric-card"><div class="metric-label">Curtosis</div><div class="metric-value muted">{kurt_:.4f}</div></div>
</div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# RUN FITTING
# ─────────────────────────────────────────────
if run_btn:
    if not selected_dists:
        st.warning("Selecciona al menos una distribución."); st.stop()
    with st.spinner("Ajustando distribuciones..."):
        results = []
        for dn in selected_dists:
            params, frozen = fit_distribution(dn, data_arr)
            if params is None: continue
            results.append(compute_stats(data_arr, dn, params, frozen))
        results.sort(key=lambda r: r.get("aic", float("inf")))
        st.session_state["results"] = results

results = st.session_state.get("results", [])

n_bins_calc = (max(10, min(60, int(1+3.322*np.log10(n_data)))) if n_bins is None else n_bins)
counts, edges = np.histogram(data_arr, bins=n_bins_calc, density=True)
bin_centers   = 0.5*(edges[:-1]+edges[1:])
bin_width     = edges[1]-edges[0]
x_min, x_max  = np.min(data_arr), np.max(data_arr)
pad           = (x_max-x_min)*0.05
x_range       = np.linspace(x_min-pad, x_max+pad, 500)

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab_vis, tab_res, tab_det, tab_rep, tab_help = st.tabs([
    "📊 Visualización","🏆 Resultados","🔍 Detalle","📄 Reporte","❓ Ayuda"
])

# ════════════════════════════════════════════
# TAB 1 – VISUALIZACIÓN
# ════════════════════════════════════════════
with tab_vis:
    if not results:
        st.info("Presiona **⚡ Ajustar distribuciones** para ver los gráficos.")
    else:
        sub1, sub2, sub3, sub4 = st.tabs(["Histograma","CDF","P-P Plot","Q-Q Plot"])
        sorted_d = np.sort(data_arr)

        # ── Histograma ──
        with sub1:
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=bin_centers, y=counts, width=bin_width*0.95,
                name="Datos", marker_color="rgba(200,16,46,0.15)",
                marker_line_color="rgba(200,16,46,0.4)", marker_line_width=1
            ))
            for r in results[:6]:
                try:
                    fig.add_trace(go.Scatter(
                        x=x_range, y=[r["frozen"].pdf(x) for x in x_range],
                        mode="lines", name=DISPLAY_NAMES.get(r["name"],r["name"]),
                        line=dict(color=r["color"], width=2.5)
                    ))
                except Exception: pass
            legend_cfg = dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                              bgcolor="rgba(255,255,255,0.9)", bordercolor="#DEE2E6", borderwidth=1)
            fig.update_layout(**make_layout(
                height=440, showlegend=True, legend=legend_cfg,
                xaxis=dict(gridcolor="#E9ECEF", zerolinecolor="#E9ECEF", linecolor="#DEE2E6",
                           title=dict(text="Valor", font=dict(size=13, color="#333333"))),
                yaxis=dict(gridcolor="#E9ECEF", zerolinecolor="#E9ECEF", linecolor="#DEE2E6",
                           title=dict(text="Densidad de probabilidad", font=dict(size=13, color="#333333")))
            ))
            st.plotly_chart(fig, use_container_width=True)

        # ── CDF ──
        with sub2:
            ecdf_y = np.arange(1, n_data+1)/n_data
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(
                x=sorted_d, y=ecdf_y, mode="markers", name="ECDF",
                marker=dict(color="#333333", size=3)
            ))
            for r in results[:6]:
                if r["dtype"]!="continuous": continue
                try:
                    fig2.add_trace(go.Scatter(
                        x=x_range, y=[r["frozen"].cdf(x) for x in x_range],
                        mode="lines", name=DISPLAY_NAMES.get(r["name"],r["name"]),
                        line=dict(color=r["color"], width=2)
                    ))
                except Exception: pass
            fig2.update_layout(**make_layout(
                height=440, showlegend=True,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                            bgcolor="rgba(255,255,255,0.9)", bordercolor="#DEE2E6", borderwidth=1),
                xaxis=dict(gridcolor="#E9ECEF", zerolinecolor="#E9ECEF", linecolor="#DEE2E6",
                           title=dict(text="Valor", font=dict(size=13, color="#333333"))),
                yaxis=dict(gridcolor="#E9ECEF", zerolinecolor="#E9ECEF", linecolor="#DEE2E6",
                           range=[0,1], title=dict(text="Probabilidad acumulada F(x)", font=dict(size=13, color="#333333")))
            ))
            st.plotly_chart(fig2, use_container_width=True)

        # ── P-P Plot ──
        with sub3:
            best = results[0]
            if best["dtype"]=="continuous":
                try:
                    pv_ = np.arange(1,n_data+1)/(n_data+1)
                    ft_ = np.array([best["frozen"].cdf(x) for x in sorted_d])
                    fig3 = go.Figure()
                    fig3.add_trace(go.Scatter(
                        x=ft_, y=pv_, mode="markers",
                        name=DISPLAY_NAMES.get(best["name"],best["name"]),
                        marker=dict(color=best["color"], size=5, opacity=0.7)
                    ))
                    fig3.add_trace(go.Scatter(
                        x=[0,1], y=[0,1], mode="lines", name="Ajuste perfecto",
                        line=dict(color="#333333", dash="dash", width=1.5)
                    ))
                    fig3.update_layout(**make_layout(
                        height=440, showlegend=True,
                        legend=dict(bgcolor="rgba(255,255,255,0.9)", bordercolor="#DEE2E6", borderwidth=1),
                        xaxis=dict(gridcolor="#E9ECEF", zerolinecolor="#E9ECEF", linecolor="#DEE2E6",
                                   range=[0,1], title=dict(text="Probabilidad teórica F(x)", font=dict(size=13, color="#333333"))),
                        yaxis=dict(gridcolor="#E9ECEF", zerolinecolor="#E9ECEF", linecolor="#DEE2E6",
                                   range=[0,1], title=dict(text="Probabilidad empírica Fn(x)", font=dict(size=13, color="#333333")))
                    ))
                    st.plotly_chart(fig3, use_container_width=True)
                except Exception as e: st.warning(f"P-P Plot: {e}")
            else: st.info("P-P Plot solo para distribuciones continuas.")

        # ── Q-Q Plot ──
        with sub4:
            best = results[0]
            if best["dtype"]=="continuous" and hasattr(best["frozen"],"ppf"):
                try:
                    pv_ = np.arange(1,n_data+1)/(n_data+1)
                    qt_ = np.array([best["frozen"].ppf(p) for p in pv_])
                    mn_ = min(np.min(qt_),np.min(sorted_d)); mx_ = max(np.max(qt_),np.max(sorted_d))
                    fig4 = go.Figure()
                    fig4.add_trace(go.Scatter(
                        x=qt_, y=sorted_d, mode="markers",
                        name=DISPLAY_NAMES.get(best["name"],best["name"]),
                        marker=dict(color=best["color"], size=5, opacity=0.7)
                    ))
                    fig4.add_trace(go.Scatter(
                        x=[mn_,mx_], y=[mn_,mx_], mode="lines", name="Ajuste perfecto",
                        line=dict(color="#333333", dash="dash", width=1.5)
                    ))
                    fig4.update_layout(**make_layout(
                        height=440, showlegend=True,
                        legend=dict(bgcolor="rgba(255,255,255,0.9)", bordercolor="#DEE2E6", borderwidth=1),
                        xaxis=dict(gridcolor="#E9ECEF", zerolinecolor="#E9ECEF", linecolor="#DEE2E6",
                                   title=dict(text="Cuantiles teóricos", font=dict(size=13, color="#333333"))),
                        yaxis=dict(gridcolor="#E9ECEF", zerolinecolor="#E9ECEF", linecolor="#DEE2E6",
                                   title=dict(text="Cuantiles empíricos", font=dict(size=13, color="#333333")))
                    ))
                    st.plotly_chart(fig4, use_container_width=True)
                except Exception as e: st.warning(f"Q-Q Plot: {e}")
            else: st.info("Q-Q Plot solo para distribuciones continuas con función cuantil.")

# ════════════════════════════════════════════
# TAB 2 – RESULTADOS
# ════════════════════════════════════════════
with tab_res:
    if not results:
        st.info("Presiona **⚡ Ajustar distribuciones** para ver los resultados.")
    else:
        st.markdown("### 🏆 Ranking de ajuste")
        st.caption(f"Ordenados por AIC · nivel α = {alpha} · N = {n_data:,} datos")
        table_data = []
        for i, r in enumerate(results):
            rank_icon = ["🥇","🥈","🥉"][i] if i < 3 else f"#{i+1}"
            pv = r.get("ks_pval", float("nan"))
            table_data.append({
                "Rank": rank_icon,
                "Distribución": DISPLAY_NAMES.get(r["name"],r["name"]),
                "Tipo": "Continua" if r["dtype"]=="continuous" else "Discreta",
                "K-S stat": f"{r.get('ks_stat',float('nan')):.4f}" if not np.isnan(r.get("ks_stat",float("nan"))) else "—",
                "p-valor K-S": f"{pv:.4f}" if not np.isnan(pv) else "—",
                "A-D stat": f"{r.get('ad_stat',float('nan')):.4f}" if not np.isnan(r.get("ad_stat",float("nan"))) else "—",
                "AIC": f"{r.get('aic',float('nan')):.2f}" if not np.isnan(r.get("aic",float("nan"))) else "—",
                "BIC": f"{r.get('bic',float('nan')):.2f}" if not np.isnan(r.get("bic",float("nan"))) else "—",
                "Ajuste": f"{r['fit_icon']} {r['fit_label']}",
            })
        df_table = pd.DataFrame(table_data)
        st.dataframe(df_table, use_container_width=True, hide_index=True)

        st.markdown("#### Comparación AIC")
        aic_vals = [r.get("aic", float("nan")) for r in results]
        valid = [(DISPLAY_NAMES.get(r["name"],r["name"]), v, r["color"]) for r,v in zip(results,aic_vals) if not np.isnan(v)]
        if valid:
            names_v, vals_v, cols_v = zip(*valid)
            fig_aic = go.Figure(go.Bar(x=list(names_v), y=list(vals_v),
                marker_color=list(cols_v), marker_line_width=0))
            fig_aic.update_layout(**make_layout(height=320, showlegend=False,
                xaxis=dict(gridcolor="#E9ECEF", zerolinecolor="#E9ECEF", linecolor="#DEE2E6",
                           title=dict(text="Distribución", font=dict(size=13,color="#333333"))),
                yaxis=dict(gridcolor="#E9ECEF", zerolinecolor="#E9ECEF", linecolor="#DEE2E6",
                           title=dict(text="AIC (menor = mejor)", font=dict(size=13,color="#333333")))))
            st.plotly_chart(fig_aic, use_container_width=True)

        csv_bytes = df_table.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Descargar resultados CSV", csv_bytes, "klouprob_resultados.csv", "text/csv")

# ════════════════════════════════════════════
# TAB 3 – DETALLE
# ════════════════════════════════════════════
with tab_det:
    if not results:
        st.info("Ajusta las distribuciones primero.")
    else:
        dist_options = [DISPLAY_NAMES.get(r["name"],r["name"]) for r in results]
        sel_idx = st.selectbox("Distribución a inspeccionar:", range(len(dist_options)),
                               format_func=lambda i: dist_options[i], key="sel_det")
        detail = results[sel_idx]
        if detail:
            col_l, col_r = st.columns([1,2])
            with col_l:
                def fmt_param(v):
                    if isinstance(v, float): return f"{v:.5f}"
                    return str(v)
                params_html = "".join(
                    f'<div class="param-card"><div class="param-name">{k}</div>'
                    f'<div class="param-value">{fmt_param(v)}</div></div>'
                    for k,v in detail["params"].items()
                )
                pv_str = (f"{detail.get('ks_pval',float('nan')):.5f}"
                          if not np.isnan(detail.get("ks_pval",float("nan"))) else "N/A")
                ad_str = (f"{detail.get('ad_stat',float('nan')):.5f}"
                          if not np.isnan(detail.get("ad_stat",float("nan"))) else "N/A")
                st.markdown(f"""
                <div class="detail-panel">
                  <div class="detail-dist-name">{DISPLAY_NAMES.get(detail['name'],detail['name'])}</div>
                  <div style="font-size:11px;color:#6C757D;margin-bottom:1rem;font-weight:600;font-family:monospace">{FORMULAS.get(detail['name'],'')}</div>
                  <div class="param-grid">{params_html}</div>
                  <hr class="kp-divider">
                  <div style="font-size:12px;color:#333333;line-height:2.2;font-weight:600">
                    <div style="display:flex;justify-content:space-between;border-bottom:1px solid #E9ECEF;padding-bottom:2px"><span>Log-verosimilitud</span><span style="color:#C8102E;font-family:monospace">{detail.get('ll',0):.4f}</span></div>
                    <div style="display:flex;justify-content:space-between;border-bottom:1px solid #E9ECEF;padding-bottom:2px"><span>AIC</span><span style="color:#C8102E;font-family:monospace">{detail.get('aic',0):.4f}</span></div>
                    <div style="display:flex;justify-content:space-between;border-bottom:1px solid #E9ECEF;padding-bottom:2px"><span>BIC</span><span style="color:#C8102E;font-family:monospace">{detail.get('bic',0):.4f}</span></div>
                    <div style="display:flex;justify-content:space-between;border-bottom:1px solid #E9ECEF;padding-bottom:2px"><span>K-S stat</span><span style="color:#C8102E;font-family:monospace">{detail.get('ks_stat',float('nan')):.5f}</span></div>
                    <div style="display:flex;justify-content:space-between;border-bottom:1px solid #E9ECEF;padding-bottom:2px"><span>p-valor K-S</span><span style="color:#C8102E;font-family:monospace">{pv_str}</span></div>
                    <div style="display:flex;justify-content:space-between"><span>A-D stat</span><span style="color:#C8102E;font-family:monospace">{ad_str}</span></div>
                  </div>
                </div>""", unsafe_allow_html=True)

            with col_r:
                fig_d = make_subplots(rows=1, cols=2,
                    subplot_titles=["PDF ajustada","P-P Plot"], horizontal_spacing=0.12)
                fig_d.add_trace(go.Bar(x=bin_centers, y=counts, width=bin_width*0.95,
                    marker_color="rgba(128,0,32,0.15)", marker_line_color="rgba(128,0,32,0.4)",
                    marker_line_width=1, showlegend=False), row=1, col=1)
                try:
                    fig_d.add_trace(go.Scatter(x=x_range, y=[detail["frozen"].pdf(x) for x in x_range],
                        mode="lines", line=dict(color=detail["color"], width=2.5),
                        showlegend=False), row=1, col=1)
                except Exception: pass
                if detail["dtype"]=="continuous":
                    try:
                        pv2 = np.arange(1,n_data+1)/(n_data+1)
                        ft2 = np.array([detail["frozen"].cdf(x) for x in np.sort(data_arr)])
                        fig_d.add_trace(go.Scatter(x=ft2, y=pv2, mode="markers",
                            marker=dict(color=detail["color"],size=3,opacity=0.6),showlegend=False), row=1,col=2)
                        fig_d.add_trace(go.Scatter(x=[0,1],y=[0,1],mode="lines",
                            line=dict(color="#333333",dash="dash"),showlegend=False), row=1,col=2)
                    except Exception: pass
                fig_d.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF",
                    font=dict(color="#333333",family="Space Grotesk"),
                    margin=dict(l=40,r=10,t=50,b=40), height=340)
                fig_d.update_xaxes(gridcolor="#E9ECEF", linecolor="#DEE2E6", row=1, col=1,
                                   title_text="Valor", title_font=dict(size=11,color="#333333"))
                fig_d.update_yaxes(gridcolor="#E9ECEF", linecolor="#DEE2E6", row=1, col=1,
                                   title_text="Densidad", title_font=dict(size=11,color="#333333"))
                fig_d.update_xaxes(gridcolor="#E9ECEF", linecolor="#DEE2E6", row=1, col=2,
                                   title_text="Prob. teórica", title_font=dict(size=11,color="#333333"))
                fig_d.update_yaxes(gridcolor="#E9ECEF", linecolor="#DEE2E6", row=1, col=2,
                                   title_text="Prob. empírica", title_font=dict(size=11,color="#333333"))
                st.plotly_chart(fig_d, use_container_width=True)

# ════════════════════════════════════════════
# TAB 4 – REPORTE PDF
# ════════════════════════════════════════════
with tab_rep:
    st.markdown("### 📄 Generador de Reporte")
    if not results:
        st.info("Ajusta las distribuciones primero para generar el reporte.")
    else:
        col_r1, col_r2 = st.columns([1,2])
        with col_r1:
            st.markdown('<div class="report-section">', unsafe_allow_html=True)
            report_title  = st.text_input("Título del reporte", value="Analisis de Ajuste de Distribuciones")
            report_author = st.text_input("Autor / Equipo", value="KLOUFRENS")
            report_course = st.text_input("Materia / Curso", value="Simulacion 2026A")
            report_notes  = st.text_area("Notas adicionales", placeholder="Descripción del análisis...", height=80)
            include_all   = st.checkbox("Incluir todas las distribuciones ajustadas", value=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with col_r2:
            st.markdown('<div class="report-section">', unsafe_allow_html=True)
            st.markdown("#### Vista previa")
            best_r  = results[0]
            pv_best = best_r.get("ks_pval", float("nan"))
            params_str = ", ".join(
                (f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}")
                for k,v in best_r["params"].items()
            )
            st.markdown(f"""
**{report_title}** Equipo: `{report_author}` · Curso: `{report_course}`  
Fecha: `{datetime.datetime.now().strftime('%d/%m/%Y %H:%M')}`

---
**Resumen de datos** — N={n_data:,} · Media={mean_:.4f} · Desv.Est.={std_:.4f}

**Mejor distribución: {DISPLAY_NAMES.get(best_r['name'],best_r['name'])}** {best_r['fit_icon']} {best_r['fit_label']}  
p-valor K-S = {(f"{pv_best:.5f}") if not np.isnan(pv_best) else 'N/A'} · AIC = {best_r.get('aic',0):.3f} · BIC = {best_r.get('bic',0):.3f}  
Parámetros: {params_str}
""")
            if report_notes:
                st.markdown(f"**Notas:** {report_notes}")
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── PDF GENERATION — Cross-platform ──
        def generate_pdf_report():
            from fpdf import FPDF

            pdf = FPDF()
            pdf.set_auto_page_break(auto=True, margin=18)
            pdf.add_page()

            # ── HEADER BAND ──
            pdf.set_fill_color(248, 249, 250)
            pdf.rect(0, 0, 210, 38, 'F')
            pdf.set_font("Helvetica", "B", 22)
            pdf.set_text_color(128, 0, 32)
            pdf.set_xy(12, 7)
            pdf.cell(0, 10, "KLOUPROB", ln=True)
            pdf.set_font("Helvetica", "", 9)
            pdf.set_text_color(108, 117, 125)
            pdf.set_xy(12, 19)
            pdf.cell(0, 5, "by KLOUFRENS  |  Ajuste de Distribuciones de Probabilidad", ln=True)
            pdf.set_xy(12, 26)
            pdf.cell(0, 5, f"Escuela Politecnica Nacional  |  {report_course}", ln=True)

            pdf.set_y(48)

            # ── REPORT TITLE ──
            pdf.set_font("Helvetica", "B", 15)
            pdf.set_text_color(51, 51, 51)
            pdf.cell(0, 9, report_title, ln=True)
            pdf.set_font("Helvetica", "", 9)
            pdf.set_text_color(108, 117, 125)
            pdf.cell(0, 5, f"Autor/Equipo: {report_author}    Fecha: {datetime.datetime.now().strftime('%d/%m/%Y %H:%M')}", ln=True)
            if report_notes:
                pdf.set_font("Helvetica", "", 8)
                pdf.set_text_color(108,117,125)
                pdf.multi_cell(0, 4, f"Notas: {report_notes}")
            pdf.ln(3)

            # Divider
            pdf.set_draw_color(200,16,46); pdf.set_line_width(0.4)
            pdf.line(10, pdf.get_y(), 200, pdf.get_y()); pdf.ln(4)

            # ── 1. ESTADISTICAS DESCRIPTIVAS ──
            pdf.set_font("Helvetica","B",11); pdf.set_text_color(128,0,32)
            pdf.cell(0,7,"1.  Estadisticas Descriptivas",ln=True)
            pdf.ln(1)
            rows_stat = [
                ("N (muestra)",             f"{n_data:,}"),
                ("Media",                   f"{mean_:.6f}"),
                ("Desviacion estandar",      f"{std_:.6f}"),
                ("Minimo",                  f"{np.min(data_arr):.6f}"),
                ("Maximo",                  f"{np.max(data_arr):.6f}"),
                ("Mediana",                 f"{np.median(data_arr):.6f}"),
                ("Asimetria (Skewness)",    f"{skew_:.6f}"),
                ("Curtosis (Kurtosis)",     f"{kurt_:.6f}"),
                ("Percentil 25%",           f"{np.percentile(data_arr,25):.6f}"),
                ("Percentil 75%",           f"{np.percentile(data_arr,75):.6f}"),
            ]
            col_w = [105, 75]
            pdf.set_font("Helvetica","B",8)
            pdf.set_fill_color(200,16,46); pdf.set_text_color(255,255,255)
            for h,w in zip(["Estadistico","Valor"], col_w):
                pdf.cell(w,6,h,border=1,fill=True)
            pdf.ln()
            pdf.set_font("Helvetica","",8)
            for i,(label,val) in enumerate(rows_stat):
                pdf.set_fill_color(248,249,250) if i%2==0 else pdf.set_fill_color(255,255,255)
                pdf.set_text_color(51,51,51)
                pdf.cell(col_w[0],5,label,border=1,fill=True)
                pdf.set_text_color(128,0,32)
                pdf.cell(col_w[1],5,val,border=1,fill=True)
                pdf.ln()
            pdf.ln(5)

            # ── 2. RESULTADOS DEL AJUSTE ──
            pdf.set_font("Helvetica","B",11); pdf.set_text_color(128,0,32)
            pdf.cell(0,7,"2.  Resultados del Ajuste  (ordenados por AIC)",ln=True)
            pdf.ln(1)
            cols_t = ["Distribucion","Tipo","K-S stat","p-valor","A-D stat","AIC","BIC","Ajuste"]
            widths  = [30,16,22,22,22,22,22,24]
            pdf.set_font("Helvetica","B",7)
            pdf.set_fill_color(200,16,46); pdf.set_text_color(255,255,255)
            for h,w in zip(cols_t,widths):
                pdf.cell(w,6,h,border=1,fill=True)
            pdf.ln()
            show_results = results if include_all else results[:6]
            for i,r in enumerate(show_results):
                pdf.set_fill_color(248,249,250) if i%2==0 else pdf.set_fill_color(255,255,255)
                pv_r = r.get("ks_pval",float("nan"))
                
                # Replace special chars for FPDF
                dist_name = DISPLAY_NAMES.get(r["name"],r["name"]).replace("í", "i").replace("é", "e")
                
                row_vals = [
                    dist_name,
                    "Cont." if r["dtype"]=="continuous" else "Disc.",
                    f"{r.get('ks_stat',float('nan')):.4f}" if not np.isnan(r.get("ks_stat",float("nan"))) else "-",
                    f"{pv_r:.4f}" if not np.isnan(pv_r) else "-",
                    f"{r.get('ad_stat',float('nan')):.4f}" if not np.isnan(r.get("ad_stat",float("nan"))) else "-",
                    f"{r.get('aic',float('nan')):.2f}" if not np.isnan(r.get("aic",float("nan"))) else "-",
                    f"{r.get('bic',float('nan')):.2f}" if not np.isnan(r.get("bic",float("nan"))) else "-",
                    r["fit_label"],
                ]
                pdf.set_font("Helvetica","B" if i==0 else "",7)
                pdf.set_text_color(51,51,51)
                for val,w in zip(row_vals,widths):
                    pdf.cell(w,5,str(val),border=1,fill=True)
                pdf.ln()
            pdf.ln(5)

            # ── 3. PARAMETROS DE LA MEJOR DISTRIBUCION ──
            pdf.set_font("Helvetica","B",11); pdf.set_text_color(128,0,32)
            pdf.cell(0,7,"3.  Mejor Distribucion - Parametros Estimados (MLE)",ln=True)
            pdf.ln(1)
            pdf.set_font("Helvetica","",9); pdf.set_text_color(51,51,51)
            
            b_name = DISPLAY_NAMES.get(best_r['name'],best_r['name']).replace("í", "i").replace("é", "e")
            pdf.cell(0,5,f"Distribucion: {b_name}",ln=True)
            
            pdf.set_font("Helvetica","",8); pdf.set_text_color(108,117,125)
            pdf.cell(0,4,f"Formula: {FORMULAS.get(best_r['name'],'')}",ln=True)
            pdf.ln(2)
            for k,v in best_r["params"].items():
                pdf.set_font("Helvetica","B",9); pdf.set_text_color(200,16,46)
                pdf.cell(50,5,f"  {safe_param_name(k)} =",border=0)
                pdf.set_font("Helvetica","",9); pdf.set_text_color(51,51,51)
                vstr = f"{v:.6f}" if isinstance(v,float) else str(v)
                pdf.cell(0,5,vstr,ln=True)
            pdf.ln(4)

            # ── 4. INTERPRETACION ──
            pdf.set_font("Helvetica","B",11); pdf.set_text_color(128,0,32)
            pdf.cell(0,7,"4.  Interpretacion del Ajuste",ln=True)
            pdf.ln(1)
            pdf.set_font("Helvetica","",9); pdf.set_text_color(51,51,51)
            pv_b = best_r.get("ks_pval",float("nan"))
            if not np.isnan(pv_b):
                if pv_b > alpha:
                    conclusion = (
                        f"Con un nivel de significancia de {alpha}, NO se rechaza la hipotesis nula. "
                        f"Los datos son estadisticamente compatibles con una distribucion {b_name} "
                        f"(p-valor = {pv_b:.4f} > alpha = {alpha}). "
                        f"Se recomienda usar esta distribucion para modelar la variable analizada."
                    )
                else:
                    conclusion = (
                        f"Con un nivel de significancia de {alpha}, SE RECHAZA la hipotesis nula. "
                        f"Los datos no son completamente compatibles con la distribucion {b_name} "
                        f"(p-valor = {pv_b:.4f} < alpha = {alpha}), sin embargo es el mejor ajuste "
                        f"disponible entre las distribuciones evaluadas segun el criterio AIC."
                    )
            else:
                conclusion = (
                    f"La distribucion {b_name} fue seleccionada como mejor ajuste "
                    f"segun el criterio AIC = {best_r.get('aic',float('nan')):.4f}."
                )
            pdf.multi_cell(0,5,conclusion)
            pdf.ln(4)

            # ── FOOTER ──
            pdf.set_fill_color(248,249,250)
            pdf.rect(0,277,210,20,'F')
            pdf.set_draw_color(200,16,46); pdf.set_line_width(0.3)
            pdf.line(10,277,200,277)
            pdf.set_font("Helvetica","",7); pdf.set_text_color(108,117,125)
            pdf.set_xy(10,281)
            pdf.cell(0,4,"KLOUPROB  |  by KLOUFRENS  |  Escuela Politecnica Nacional  |  Concurso Academico de Simulacion 2026A")

            resultado = pdf.output(dest="S")
            return resultado.encode("latin-1") if isinstance(resultado, str) else bytes(resultado)

        if st.button("🖨️ Generar y descargar reporte PDF", use_container_width=True, type="primary"):
            with st.spinner("Generando reporte PDF..."):
                try:
                    pdf_bytes = generate_pdf_report()
                    fname = f"KLOUPROB_Reporte_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}.pdf"
                    st.download_button(
                        label="📥 Descargar PDF",
                        data=pdf_bytes,
                        file_name=fname,
                        mime="application/pdf",
                        use_container_width=True
                    )
                    st.success("✅ Reporte generado exitosamente.")
                except Exception as e:
                    st.error(f"Error generando PDF: {e}")

        st.markdown("---")
        st.markdown("#### Exportar datos")
        c1e, c2e = st.columns(2)
        if results:
            table_exp = []
            for i,r in enumerate(results):
                pv=r.get("ks_pval",float("nan"))
                table_exp.append({
                    "Rank":i+1,
                    "Distribucion":DISPLAY_NAMES.get(r["name"],r["name"]),
                    "Tipo":r["dtype"],
                    "K-S":f"{r.get('ks_stat',float('nan')):.5f}",
                    "p-valor":f"{pv:.5f}" if not np.isnan(pv) else "—",
                    "AIC":f"{r.get('aic',float('nan')):.3f}",
                    "BIC":f"{r.get('bic',float('nan')):.3f}",
                    "Ajuste":r["fit_label"]
                })
            df_exp = pd.DataFrame(table_exp)
            with c1e:
                st.download_button("⬇️ Resultados CSV", df_exp.to_csv(index=False).encode(),
                                   "klouprob_resultados.csv","text/csv",use_container_width=True)
        with c2e:
            raw_csv = pd.DataFrame({"datos":data_arr}).to_csv(index=False).encode()
            st.download_button("⬇️ Datos CSV", raw_csv, "klouprob_datos.csv","text/csv",use_container_width=True)

# ════════════════════════════════════════════
# TAB 5 – AYUDA
# ════════════════════════════════════════════
with tab_help:
    st.markdown("### ❓ Módulo Educativo KLOUPROB")
    st.markdown('<hr class="kp-divider">', unsafe_allow_html=True)
    st.markdown("""
    <div class="help-card">
      <div class="help-title">¿Qué significa ajustar datos a una distribución?</div>
      <div class="help-body">
        Es el proceso matemático de encontrar la curva teórica (ej. Normal, Exponencial) que mejor imita la forma
        del histograma de tus datos reales. Se usa el método de <b>Máxima Verosimilitud (MLE)</b> para estimar
        los parámetros óptimos de cada distribución. Esto es vital para modelar incertidumbre en simulaciones
        computacionales y tomar decisiones bajo incertidumbre.
      </div>
    </div>""", unsafe_allow_html=True)

    st.markdown("#### 📚 Diccionario de Distribuciones")
    col_h1, col_h2 = st.columns(2)
    dist_items = list(DIST_INFO.items())
    for i,(dname,(icon,desc,tip)) in enumerate(dist_items):
        col = col_h1 if i%2==0 else col_h2
        dtype = DISTRIBUTIONS[dname]["type"]
        bc = "#C8102E" if dtype=="continuous" else "#1f77b4"
        bl = "Continua" if dtype=="continuous" else "Discreta"
        rgb = "200,16,46" if dtype=="continuous" else "31,119,180"
        with col:
            st.markdown(f"""
            <div class="help-card">
              <div class="help-title">{icon} {DISPLAY_NAMES.get(dname,dname)}
                <span style="background:rgba({rgb},0.08);color:{bc};border:1px solid {bc}44;
                padding:2px 8px;border-radius:20px;font-size:10px;margin-left:8px">{bl}</span>
              </div>
              <div class="help-body">{desc}<br>
                <span style="color:#6C757D;font-size:12px;font-weight:600">💡 {tip}</span>
              </div>
            </div>""", unsafe_allow_html=True)

    st.markdown('<hr class="kp-divider">', unsafe_allow_html=True)
    st.markdown("""
    <div class="help-card">
      <div class="help-title">📐 Criterios de Evaluación del Ajuste</div>
      <div class="help-body">
        <b>p-valor (Kolmogorov-Smirnov):</b> Si es mayor a α (por defecto 0.05), indica que <i>no hay evidencia
        estadística para rechazar</i> que los datos provienen de esa distribución. Mayor es mejor.<br><br>
        <b>K-S stat (estadístico D):</b> Distancia máxima entre la CDF teórica y la empírica. Más cercano a 0 es mejor.<br><br>
        <b>A-D stat (Anderson-Darling):</b> Similar al K-S pero da más peso a las colas.<br><br>
        <b>AIC (Criterio de Información de Akaike):</b> Penaliza modelos con más parámetros.
        <b>Regla de oro: el valor más bajo gana.</b><br><br>
        <b>BIC (Criterio de Información Bayesiano):</b> Similar al AIC pero con penalización más fuerte.
      </div>
    </div>
    <div class="help-card">
      <div class="help-title">🚀 ¿Cómo usar KLOUPROB paso a paso?</div>
      <div class="help-body">
        <b>1. Datos:</b> Ingresa manualmente, sube un CSV/TXT o genera datos demo.<br>
        <b>2. Selección:</b> Elige las distribuciones a ajustar en el panel izquierdo.<br>
        <b>3. Configuración:</b> Define el nivel de significancia α y los bins del histograma.<br>
        <b>4. Ajuste:</b> Presiona <b>⚡ Ajustar distribuciones</b>. Se usará MLE para estimar parámetros.<br>
        <b>5. Resultados:</b> Ve el ranking por AIC con todas las métricas estadísticas.<br>
        <b>6. Detalle:</b> Inspecciona cualquier distribución con parámetros y gráficos.<br>
        <b>7. Reporte:</b> Genera y descarga un PDF profesional con todos los resultados.
      </div>
    </div>
    <div class="help-card">
      <div class="help-title">📊 Gráficos disponibles</div>
      <div class="help-body">
        <b>Histograma:</b> Frecuencia relativa de los datos con curvas PDF superpuestas.<br>
        <b>CDF:</b> Función de distribución acumulada empírica vs. teórica.<br>
        <b>P-P Plot:</b> Probabilidades teóricas vs. empíricas. Puntos sobre la diagonal = ajuste perfecto.<br>
        <b>Q-Q Plot:</b> Cuantiles teóricos vs. empíricos. Detecta desviaciones en las colas.
      </div>
    </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.markdown("""
<div class="kp-footer">
  <div class="epn-logo" style="display:flex;align-items:center;gap:10px">
    <div class="epn-circle">EPN</div>
    <div class="epn-text">
      <b>Escuela Politécnica Nacional</b><br>
      Quito · Ecuador · Est. 1869
    </div>
  </div>
  <div style="color:#DEE2E6;font-size:18px">|</div>
  <div>
    <span style="color:#C8102E;font-weight:700">KLOUPROB</span>
    <span style="color:#6C757D"> · by KLOUFRENS · Concurso Académico Simulación 2026A</span>
  </div>
</div>
""", unsafe_allow_html=True)
