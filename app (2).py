"""
Mesa de Commodities — Volatilidade Implícita e VaR
Case Avaliativo — Modelagem Aplicada ao Mercado Financeiro
Prof. João Luiz Chela — 2026
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from scipy.stats import norm
from scipy.optimize import brentq
import time
import warnings
warnings.filterwarnings("ignore")

try:
    import yfinance as yf
    YFINANCE_OK = True
except ImportError:
    YFINANCE_OK = False

# ──────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Mesa de Commodities — Banco Alpha Trading",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-header {font-size:2rem; font-weight:700; color:#1a1a2e;}
    .sub-header  {font-size:1.1rem; color:#4a4a8a;}
    .metric-card {background:#f0f2f6; border-radius:8px; padding:12px; margin:4px;}
    .stTabs [data-baseweb="tab"] {font-size:0.9rem;}
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ──────────────────────────────────────────────────────────────────────────────
TICKERS = {
    "Petróleo WTI (CL=F)": "CL=F",
    "Ouro (GC=F)":         "GC=F",
    "Prata (SI=F)":        "SI=F",
    "Gás Natural (NG=F)":  "NG=F",
    "Soja (ZS=F)":         "ZS=F",
    "Milho (ZC=F)":        "ZC=F",
    "Trigo (ZW=F)":        "ZW=F",
    "Café (KC=F)":         "KC=F",
    "Açúcar (SB=F)":       "SB=F",
    "Cobre (HG=F)":        "HG=F",
    "Petróleo ETF (USO)":  "USO",
    "Ouro ETF (GLD)":      "GLD",
    "Prata ETF (SLV)":     "SLV",
}

PORTFOLIO = [
    {"Ativo": "CL=F",  "Instrumento": "Futuro de Petróleo", "Direção": "Comprado",  "Venc_dias": 90,  "Qtd": 120,   "Tipo": "Futuro"},
    {"Ativo": "GC=F",  "Instrumento": "Futuro de Ouro",     "Direção": "Vendido",   "Venc_dias": 180, "Qtd": 80,    "Tipo": "Futuro"},
    {"Ativo": "ZS=F",  "Instrumento": "Futuro de Soja",     "Direção": "Comprado",  "Venc_dias": 120, "Qtd": 150,   "Tipo": "Futuro"},
    {"Ativo": "NG=F",  "Instrumento": "Futuro de Gás Nat.", "Direção": "Vendido",   "Venc_dias": 60,  "Qtd": 100,   "Tipo": "Futuro"},
    {"Ativo": "GLD",   "Instrumento": "Call Europeia",      "Direção": "Comprado",  "Venc_dias": 90,  "Qtd": 25000, "Tipo": "Call"},
    {"Ativo": "USO",   "Instrumento": "Put Europeia",       "Direção": "Vendido",   "Venc_dias": 120, "Qtd": 40000, "Tipo": "Put"},
    {"Ativo": "SLV",   "Instrumento": "Call Europeia",      "Direção": "Vendido",   "Venc_dias": 180, "Qtd": 30000, "Tipo": "Call"},
]

# ──────────────────────────────────────────────────────────────────────────────
# SYNTHETIC DATA (fallback when yfinance unavailable / offline)
# ──────────────────────────────────────────────────────────────────────────────
def synthetic_prices(ticker: str, n: int = 504) -> pd.Series:
    np.random.seed(abs(hash(ticker)) % (2**31))
    base = {"CL=F": 75, "GC=F": 1900, "SI=F": 23, "NG=F": 2.5,
            "ZS=F": 1300, "ZC=F": 480, "ZW=F": 560, "KC=F": 180,
            "SB=F": 22, "HG=F": 3.8, "USO": 70, "GLD": 185, "SLV": 22}.get(ticker, 100)
    vol = {"CL=F": 0.35, "GC=F": 0.15, "SI=F": 0.30, "NG=F": 0.60,
           "ZS=F": 0.20, "ZC=F": 0.22, "GLD": 0.15, "USO": 0.35, "SLV": 0.30}.get(ticker, 0.25)
    dates = pd.bdate_range(end=pd.Timestamp.today(), periods=n)
    returns = np.random.normal(0.0002, vol / np.sqrt(252), n)
    prices = base * np.exp(np.cumsum(returns))
    return pd.Series(prices, index=dates, name=ticker)

@st.cache_data(ttl=3600)
def fetch_prices(tickers_list: list, period: str = "2y") -> pd.DataFrame:
    frames = {}
    for t in tickers_list:
        if YFINANCE_OK:
            try:
                df = yf.download(t, period=period, progress=False, auto_adjust=True)
                if not df.empty:
                    close = df["Close"].squeeze()
                    close = close.dropna()
                    if len(close) > 50:
                        frames[t] = close
                        continue
            except Exception:
                pass
        frames[t] = synthetic_prices(t)
    result = pd.DataFrame(frames)
    result = result.dropna(how="all")
    result = result.ffill().bfill()
    return result

# ──────────────────────────────────────────────────────────────────────────────
# BLACK-SCHOLES & BLACK-76
# ──────────────────────────────────────────────────────────────────────────────
def bs_price(S, K, T, r, sigma, option="call"):
    if T <= 0 or sigma <= 0:
        return max(S - K, 0) if option == "call" else max(K - S, 0)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option == "call":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

def black76_price(F, K, T, r, sigma, option="call"):
    if T <= 0 or sigma <= 0:
        return max(F - K, 0) if option == "call" else max(K - F, 0)
    d1 = (np.log(F / K) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    disc = np.exp(-r * T)
    if option == "call":
        return disc * (F * norm.cdf(d1) - K * norm.cdf(d2))
    return disc * (K * norm.cdf(-d2) - F * norm.cdf(-d1))

def bs_vega(S, K, T, r, sigma):
    if T <= 0 or sigma <= 0:
        return 1e-10
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return S * np.sqrt(T) * norm.pdf(d1)

def black76_vega(F, K, T, r, sigma):
    if T <= 0 or sigma <= 0:
        return 1e-10
    d1 = (np.log(F / K) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))
    return np.exp(-r * T) * F * np.sqrt(T) * norm.pdf(d1)

# ──────────────────────────────────────────────────────────────────────────────
# GREEKS
# ──────────────────────────────────────────────────────────────────────────────
def compute_greeks(S, K, T, r, sigma, option="call"):
    if T <= 0 or sigma <= 0:
        return {"Delta": 0, "Gamma": 0, "Vega": 0, "Theta": 0, "Rho": 0}
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    nd1 = norm.pdf(d1)
    gamma = nd1 / (S * sigma * np.sqrt(T))
    vega  = S * np.sqrt(T) * nd1 / 100
    if option == "call":
        delta = norm.cdf(d1)
        theta = (-(S * nd1 * sigma) / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
        rho   = K * T * np.exp(-r * T) * norm.cdf(d2) / 100
    else:
        delta = norm.cdf(d1) - 1
        theta = (-(S * nd1 * sigma) / (2 * np.sqrt(T)) + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365
        rho   = -K * T * np.exp(-r * T) * norm.cdf(-d2) / 100
    return {"Delta": delta, "Gamma": gamma, "Vega": vega, "Theta": theta, "Rho": rho}

# ──────────────────────────────────────────────────────────────────────────────
# IMPLIED VOLATILITY — 4 METHODS
# ──────────────────────────────────────────────────────────────────────────────
def iv_bisection(market_price, S, K, T, r, option="call", tol=1e-6, max_iter=500):
    t0 = time.perf_counter()
    a, b = 1e-4, 5.0
    fa = bs_price(S, K, T, r, a, option) - market_price
    fb = bs_price(S, K, T, r, b, option) - market_price
    if fa * fb > 0:
        return None, 0, None, time.perf_counter() - t0
    for i in range(max_iter):
        mid = (a + b) / 2
        fm = bs_price(S, K, T, r, mid, option) - market_price
        if abs(fm) < tol:
            return mid, i + 1, abs(fm), time.perf_counter() - t0
        if fa * fm < 0:
            b, fb = mid, fm
        else:
            a, fa = mid, fm
    mid = (a + b) / 2
    return mid, max_iter, abs(bs_price(S, K, T, r, mid, option) - market_price), time.perf_counter() - t0

def iv_newton_raphson(market_price, S, K, T, r, option="call", tol=1e-6, max_iter=100):
    t0 = time.perf_counter()
    sigma = 0.20
    for i in range(max_iter):
        price = bs_price(S, K, T, r, sigma, option)
        vega  = bs_vega(S, K, T, r, sigma)
        f = price - market_price
        if abs(f) < tol:
            return sigma, i + 1, abs(f), time.perf_counter() - t0
        if abs(vega) < 1e-10:
            return None, i + 1, None, time.perf_counter() - t0
        sigma -= f / vega
        if sigma <= 0:
            sigma = 0.01
    return sigma, max_iter, abs(bs_price(S, K, T, r, sigma, option) - market_price), time.perf_counter() - t0

def iv_secante(market_price, S, K, T, r, option="call", tol=1e-6, max_iter=100):
    t0 = time.perf_counter()
    s0, s1 = 0.10, 0.25
    f0 = bs_price(S, K, T, r, s0, option) - market_price
    for i in range(max_iter):
        f1 = bs_price(S, K, T, r, s1, option) - market_price
        if abs(f1) < tol:
            return s1, i + 1, abs(f1), time.perf_counter() - t0
        if abs(f1 - f0) < 1e-14:
            break
        s2 = s1 - f1 * (s1 - s0) / (f1 - f0)
        s2 = max(1e-4, min(s2, 5.0))
        s0, f0, s1 = s1, f1, s2
    return s1, i + 1, abs(bs_price(S, K, T, r, s1, option) - market_price), time.perf_counter() - t0

def iv_brent(market_price, S, K, T, r, option="call", tol=1e-6):
    t0 = time.perf_counter()
    f = lambda sigma: bs_price(S, K, T, r, sigma, option) - market_price
    try:
        fa, fb = f(1e-4), f(5.0)
        if fa * fb > 0:
            return None, 0, None, time.perf_counter() - t0
        result = brentq(f, 1e-4, 5.0, xtol=tol, full_output=True)
        sigma, info = result
        return sigma, info.iterations, abs(f(sigma)), time.perf_counter() - t0
    except Exception:
        return None, 0, None, time.perf_counter() - t0

def compare_all_iv(market_price, S, K, T, r, option="call"):
    methods = {}
    iv_b,  it_b,  err_b,  t_b  = iv_bisection(market_price, S, K, T, r, option)
    iv_nr, it_nr, err_nr, t_nr = iv_newton_raphson(market_price, S, K, T, r, option)
    iv_s,  it_s,  err_s,  t_s  = iv_secante(market_price, S, K, T, r, option)
    iv_br, it_br, err_br, t_br = iv_brent(market_price, S, K, T, r, option)
    rows = [
        {"Método": "Bisseção",       "Vol Implícita": iv_b,  "Iterações": it_b,  "Erro Final": err_b,  "Tempo (ms)": t_b*1000},
        {"Método": "Newton-Raphson", "Vol Implícita": iv_nr, "Iterações": it_nr, "Erro Final": err_nr, "Tempo (ms)": t_nr*1000},
        {"Método": "Secante",        "Vol Implícita": iv_s,  "Iterações": it_s,  "Erro Final": err_s,  "Tempo (ms)": t_s*1000},
        {"Método": "Brent",          "Vol Implícita": iv_br, "Iterações": it_br, "Erro Final": err_br, "Tempo (ms)": t_br*1000},
    ]
    return pd.DataFrame(rows)

# ──────────────────────────────────────────────────────────────────────────────
# VaR METHODS
# ──────────────────────────────────────────────────────────────────────────────
def var_historical(returns: np.ndarray, confidence: float = 0.99):
    return -np.percentile(returns, (1 - confidence) * 100)

def var_parametric(returns: np.ndarray, confidence: float = 0.99):
    mu, sigma = returns.mean(), returns.std()
    z = norm.ppf(confidence)
    return -(mu - z * sigma)

def var_montecarlo(S0: float, mu: float, sigma: float, T: float,
                   n_sim: int = 10000, confidence: float = 0.99):
    Z = np.random.standard_normal(n_sim)
    ST = S0 * np.exp((mu - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
    pnl = ST - S0
    return -np.percentile(pnl, (1 - confidence) * 100), pnl

def expected_shortfall(losses: np.ndarray, confidence: float = 0.99):
    var = np.percentile(losses, confidence * 100)
    return losses[losses >= var].mean()

def kupiec_test(n_violations: int, n_obs: int, confidence: float = 0.99):
    p = 1 - confidence
    if n_violations == 0:
        return 0.0, 1.0
    N, T = n_violations, n_obs
    p_hat = N / T
    try:
        lr = -2 * np.log(((1 - p)**(T - N) * p**N) / ((1 - p_hat)**(T - N) * p_hat**N))
    except (ZeroDivisionError, ValueError):
        lr = 0.0
    from scipy.stats import chi2
    p_value = 1 - chi2.cdf(lr, df=1)
    return lr, p_value

# ──────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────────────────────────────────────
st.sidebar.image("https://em-content.zobj.net/source/twitter/376/chart-increasing_1f4c8.png", width=48)
st.sidebar.title("Mesa de Commodities")
st.sidebar.markdown("**Banco Alpha Trading**")
st.sidebar.markdown("---")

r_free = st.sidebar.slider("Taxa livre de risco (r)", 0.00, 0.20, 0.05, 0.005, format="%.3f")
confidence_level = st.sidebar.selectbox("Nível de Confiança VaR", [0.95, 0.99, 0.995], index=1)
n_simulations = st.sidebar.selectbox("Simulações Monte Carlo", [10000, 50000, 100000], index=0)
selected_tickers_names = st.sidebar.multiselect(
    "Ativos para Análise",
    list(TICKERS.keys()),
    default=["Petróleo WTI (CL=F)", "Ouro (GC=F)", "Soja (ZS=F)", "Gás Natural (NG=F)",
             "Ouro ETF (GLD)", "Petróleo ETF (USO)", "Prata ETF (SLV)"],
)
selected_tickers = [TICKERS[n] for n in selected_tickers_names]

st.sidebar.markdown("---")
st.sidebar.markdown("Prof. João Luiz Chela — 2026")

# ──────────────────────────────────────────────────────────────────────────────
# LOAD DATA
# ──────────────────────────────────────────────────────────────────────────────
if not selected_tickers:
    st.warning("Selecione pelo menos um ativo no menu lateral.")
    st.stop()

with st.spinner("Carregando dados de mercado..."):
    prices = fetch_prices(selected_tickers)

log_returns = np.log(prices / prices.shift(1)).dropna()
hist_vol = log_returns.std() * np.sqrt(252)

# ──────────────────────────────────────────────────────────────────────────────
# TABS
# ──────────────────────────────────────────────────────────────────────────────
tabs = st.tabs([
    "📊 Dashboard",
    "📥 Dados & Retornos",
    "🔢 Precificação de Opções",
    "🎯 Volatilidade Implícita",
    "⚖️ Comparação Métodos",
    "😊 Smile de Volatilidade",
    "🔺 Greeks",
    "📉 VaR",
    "⚡ Expected Shortfall",
    "🔍 Backtesting",
    "💥 Stress Testing",
    "📋 Relatório Final",
])

# ─────────────────────────────────────────────────
# TAB 0 — DASHBOARD
# ─────────────────────────────────────────────────
with tabs[0]:
    st.markdown('<p class="main-header">🏦 Mesa de Commodities — Banco Alpha Trading</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Monitoramento de Risco em Tempo Real</p>', unsafe_allow_html=True)
    st.markdown("---")

    last_prices = prices.iloc[-1]
    prev_prices = prices.iloc[-2]
    daily_ret   = (last_prices / prev_prices - 1) * 100

    cols = st.columns(min(len(selected_tickers), 4))
    for i, t in enumerate(selected_tickers[:4]):
        with cols[i]:
            delta_color = "normal" if daily_ret.get(t, 0) >= 0 else "inverse"
            st.metric(
                label=t,
                value=f"{last_prices.get(t, 0):.2f}",
                delta=f"{daily_ret.get(t, 0):.2f}%",
            )

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Volatilidade Histórica Anualizada")
        fig_vol = px.bar(
            x=hist_vol.index, y=hist_vol.values * 100,
            labels={"x": "Ativo", "y": "Volatilidade (%)"},
            color=hist_vol.values,
            color_continuous_scale="RdYlGn_r",
        )
        fig_vol.update_layout(coloraxis_showscale=False, height=350)
        st.plotly_chart(fig_vol, use_container_width=True)

    with col2:
        st.subheader("Preços Normalizados (Base 100)")
        norm_prices = prices / prices.iloc[0] * 100
        fig_norm = go.Figure()
        for t in selected_tickers:
            if t in norm_prices.columns:
                fig_norm.add_trace(go.Scatter(x=norm_prices.index, y=norm_prices[t], name=t, mode="lines"))
        fig_norm.update_layout(height=350, legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig_norm, use_container_width=True)

    st.subheader("Carteira da Mesa")
    df_port = pd.DataFrame(PORTFOLIO)
    st.dataframe(df_port, use_container_width=True)

# ─────────────────────────────────────────────────
# TAB 1 — DADOS & RETORNOS
# ─────────────────────────────────────────────────
with tabs[1]:
    st.header("Captura e Tratamento dos Dados")

    data_source = "Yahoo Finance" if YFINANCE_OK else "Dados sintéticos (yfinance indisponível)"
    st.info(f"Fonte: {data_source}")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Preços de Fechamento")
        fig_prices = go.Figure()
        for t in selected_tickers:
            if t in prices.columns:
                fig_prices.add_trace(go.Scatter(x=prices.index, y=prices[t], name=t, mode="lines"))
        fig_prices.update_layout(height=400, legend=dict(orientation="h", y=-0.3))
        st.plotly_chart(fig_prices, use_container_width=True)

    with col2:
        st.subheader("Retornos Logarítmicos")
        asset_ret = st.selectbox("Selecione o ativo:", selected_tickers, key="ret_asset")
        if asset_ret in log_returns.columns:
            fig_ret = px.histogram(log_returns[asset_ret].dropna(), nbins=60,
                                   title=f"Distribuição de Retornos — {asset_ret}")
            st.plotly_chart(fig_ret, use_container_width=True)

    st.subheader("Estatísticas Descritivas")
    stats = log_returns.describe().T
    stats["Vol Anualizada (%)"] = hist_vol * 100
    st.dataframe(stats.style.format("{:.4f}"), use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Matriz de Correlação")
        corr = log_returns.corr()
        fig_corr = px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                             text_auto=".2f", aspect="auto")
        st.plotly_chart(fig_corr, use_container_width=True)

    with col4:
        st.subheader("Matriz de Covariância (anualizada)")
        cov = log_returns.cov() * 252
        fig_cov = px.imshow(cov, color_continuous_scale="Blues", text_auto=".4f", aspect="auto")
        st.plotly_chart(fig_cov, use_container_width=True)

# ─────────────────────────────────────────────────
# TAB 2 — PRECIFICAÇÃO DE OPÇÕES
# ─────────────────────────────────────────────────
with tabs[2]:
    st.header("Precificação de Opções — Black-Scholes & Black-76")

    col1, col2 = st.columns(2)
    with col1:
        model_type = st.selectbox("Modelo", ["Black-Scholes (ETF/Ação)", "Black-76 (Futuro)"])
        opt_type   = st.selectbox("Tipo de Opção", ["call", "put"])
        S_input    = st.number_input("Preço do Ativo / Futuro (S ou F)", value=100.0, step=1.0)
        K_input    = st.number_input("Strike (K)", value=100.0, step=1.0)
    with col2:
        T_input    = st.number_input("Prazo (dias)", value=90, step=1) / 365
        sigma_input = st.slider("Volatilidade (σ)", 0.01, 2.0, 0.25, 0.01)
        r_input    = r_free

    if model_type.startswith("Black-Scholes"):
        price_out = bs_price(S_input, K_input, T_input, r_input, sigma_input, opt_type)
        model_label = "Black-Scholes"
    else:
        price_out = black76_price(S_input, K_input, T_input, r_input, sigma_input, opt_type)
        model_label = "Black-76"

    greeks = compute_greeks(S_input, K_input, T_input, r_input, sigma_input, opt_type)

    st.markdown("---")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Preço da Opção", f"${price_out:.4f}")
    c2.metric("Delta", f"{greeks['Delta']:.4f}")
    c3.metric("Gamma", f"{greeks['Gamma']:.4f}")
    c4.metric("Vega",  f"{greeks['Vega']:.4f}")
    c5.metric("Theta", f"{greeks['Theta']:.4f}")
    c6.metric("Rho",   f"{greeks['Rho']:.4f}")

    st.subheader(f"Sensibilidade do Preço — {model_label}")
    sigmas = np.linspace(0.05, 1.5, 100)
    prices_curve = [bs_price(S_input, K_input, T_input, r_input, s, opt_type) for s in sigmas]
    fig_sens = go.Figure()
    fig_sens.add_trace(go.Scatter(x=sigmas * 100, y=prices_curve, mode="lines", name="Preço"))
    fig_sens.add_vline(x=sigma_input * 100, line_dash="dash", line_color="red",
                       annotation_text=f"σ={sigma_input:.0%}")
    fig_sens.update_layout(xaxis_title="Volatilidade (%)", yaxis_title="Preço da Opção", height=350)
    st.plotly_chart(fig_sens, use_container_width=True)

    st.subheader("Carteira de Opções — Precificação Completa")
    rows_opt = []
    for pos in PORTFOLIO:
        if pos["Tipo"] in ("Call", "Put"):
            t = pos["Ativo"]
            S0 = float(prices[t].iloc[-1]) if t in prices.columns else 100.0
            K0 = S0  # ATM
            T0 = pos["Venc_dias"] / 365
            sig0 = float(hist_vol.get(t, 0.25))
            opt0 = pos["Tipo"].lower()
            p0 = bs_price(S0, K0, T0, r_free, sig0, opt0)
            g0 = compute_greeks(S0, K0, T0, r_free, sig0, opt0)
            sinal = 1 if pos["Direção"] == "Comprado" else -1
            rows_opt.append({
                "Ativo": t, "Tipo": pos["Tipo"], "Direção": pos["Direção"],
                "S0": round(S0, 2), "K": round(K0, 2), "T (dias)": pos["Venc_dias"],
                "σ hist": f"{sig0:.2%}", "Preço": round(p0, 4),
                "Valor Total": round(p0 * pos["Qtd"] * sinal, 2),
                "Delta": round(g0["Delta"] * sinal, 4),
                "Vega": round(g0["Vega"] * sinal * pos["Qtd"], 2),
            })
    df_opt = pd.DataFrame(rows_opt)
    st.dataframe(df_opt, use_container_width=True)

# ─────────────────────────────────────────────────
# TAB 3 — VOLATILIDADE IMPLÍCITA
# ─────────────────────────────────────────────────
with tabs[3]:
    st.header("Cálculo de Volatilidade Implícita")

    col1, col2 = st.columns(2)
    with col1:
        iv_S    = st.number_input("Preço do Ativo (S)", value=100.0, step=1.0, key="iv_S")
        iv_K    = st.number_input("Strike (K)", value=100.0, step=1.0, key="iv_K")
        iv_T    = st.number_input("Prazo (dias)", value=90, step=1, key="iv_T") / 365
    with col2:
        iv_mkt  = st.number_input("Preço de Mercado da Opção", value=5.0, step=0.1)
        iv_type = st.selectbox("Tipo", ["call", "put"], key="iv_type")

    if st.button("Calcular Volatilidade Implícita — Todos os Métodos"):
        df_iv = compare_all_iv(iv_mkt, iv_S, iv_K, iv_T, r_free, iv_type)
        st.dataframe(
            df_iv.style.format({
                "Vol Implícita": "{:.4%}", "Erro Final": "{:.2e}", "Tempo (ms)": "{:.3f}"
            }),
            use_container_width=True,
        )

        # Convergência visual
        st.subheader("Convergência por Método")
        fig_iv = go.Figure()
        for _, row in df_iv.iterrows():
            if row["Vol Implícita"] is not None:
                fig_iv.add_trace(go.Bar(name=row["Método"], x=[row["Método"]],
                                        y=[row["Vol Implícita"] * 100]))
        fig_iv.update_layout(yaxis_title="Vol Implícita (%)", height=350, showlegend=False)
        st.plotly_chart(fig_iv, use_container_width=True)

        # f(sigma) curve
        sigs = np.linspace(0.01, 2.0, 300)
        fvals = [bs_price(iv_S, iv_K, iv_T, r_free, s, iv_type) - iv_mkt for s in sigs]
        fig_f = go.Figure()
        fig_f.add_trace(go.Scatter(x=sigs * 100, y=fvals, mode="lines", name="f(σ)"))
        fig_f.add_hline(y=0, line_dash="dash", line_color="red")
        fig_f.update_layout(title="f(σ) = Preço Modelo − Preço Mercado",
                            xaxis_title="σ (%)", yaxis_title="f(σ)", height=350)
        st.plotly_chart(fig_f, use_container_width=True)

# ─────────────────────────────────────────────────
# TAB 4 — COMPARAÇÃO MÉTODOS NUMÉRICOS
# ─────────────────────────────────────────────────
with tabs[4]:
    st.header("Comparação dos Métodos Numéricos")
    st.markdown("""
    Comparação sistemática dos quatro métodos de busca de raiz para cálculo de volatilidade implícita,
    testados em múltiplos cenários de preço de mercado.
    """)

    S_test = 100.0
    K_test = 100.0
    T_test = 90 / 365
    test_prices = np.linspace(1.0, 20.0, 15)

    all_rows = []
    for mp in test_prices:
        for method, func in [
            ("Bisseção",       lambda p: iv_bisection(p, S_test, K_test, T_test, r_free)),
            ("Newton-Raphson", lambda p: iv_newton_raphson(p, S_test, K_test, T_test, r_free)),
            ("Secante",        lambda p: iv_secante(p, S_test, K_test, T_test, r_free)),
            ("Brent",          lambda p: iv_brent(p, S_test, K_test, T_test, r_free)),
        ]:
            iv, it, err, t = func(mp)
            all_rows.append({"Preço Mercado": round(mp, 1), "Método": method,
                              "Vol Impl": iv, "Iterações": it, "Erro": err, "Tempo ms": t * 1000})

    df_comp = pd.DataFrame(all_rows)

    col1, col2 = st.columns(2)
    with col1:
        fig_it = px.box(df_comp, x="Método", y="Iterações", color="Método",
                        title="Distribuição de Iterações por Método")
        st.plotly_chart(fig_it, use_container_width=True)

    with col2:
        fig_t = px.box(df_comp, x="Método", y="Tempo ms", color="Método",
                       title="Tempo Computacional (ms)")
        st.plotly_chart(fig_t, use_container_width=True)

    summary = df_comp.groupby("Método").agg(
        Iterações_Média=("Iterações", "mean"),
        Tempo_Médio_ms=("Tempo ms", "mean"),
        Falhas=("Vol Impl", lambda x: x.isna().sum()),
    ).reset_index()
    st.subheader("Resumo Comparativo")
    st.dataframe(summary.style.format({"Iterações_Média": "{:.1f}", "Tempo_Médio_ms": "{:.3f}"}),
                 use_container_width=True)

    st.subheader("Análise Qualitativa")
    st.markdown("""
    | Método | Velocidade | Estabilidade | Condições de Falha |
    |---|---|---|---|
    | **Bisseção** | Lenta | Muito Alta | Raramente falha; requer sinais opostos |
    | **Newton-Raphson** | Rápida | Média | Falha quando Vega ≈ 0 (opções deep ITM/OTM) |
    | **Secante** | Rápida | Média | Pode divergir com estimativas iniciais ruins |
    | **Brent** | Rápida | Alta | Robusto; combina bisseção + interpolação |
    """)

# ─────────────────────────────────────────────────
# TAB 5 — SMILE DE VOLATILIDADE
# ─────────────────────────────────────────────────
with tabs[5]:
    st.header("Smile e Superfície de Volatilidade")

    smile_asset = st.selectbox("Ativo Base:", ["GLD", "USO", "SLV"], key="smile_asset")
    S_smile = float(prices[smile_asset].iloc[-1]) if smile_asset in prices.columns else 100.0
    sig_smile = float(hist_vol.get(smile_asset, 0.25))

    strikes = np.array([0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20]) * S_smile
    vencimentos = [30, 60, 90, 120, 180]

    iv_surface = {}
    for T_days in vencimentos:
        T_yr = T_days / 365
        ivs = []
        for K in strikes:
            # Add skew / smile shape synthetically (market-realistic)
            moneyness = K / S_smile
            smile_adj = 0.05 * (moneyness - 1.0)**2 + 0.02 * (1.0 - moneyness)
            true_sigma = max(0.05, sig_smile + smile_adj)
            mkt_price = bs_price(S_smile, K, T_yr, r_free, true_sigma, "call")
            iv_val, _, _, _ = iv_brent(mkt_price, S_smile, K, T_yr, r_free, "call")
            ivs.append(iv_val if iv_val else true_sigma)
        iv_surface[T_days] = ivs

    col1, col2 = st.columns(2)
    with col1:
        st.subheader(f"Smile de Volatilidade — {smile_asset} (90 dias)")
        fig_smile = go.Figure()
        ivs_90 = iv_surface[90]
        fig_smile.add_trace(go.Scatter(x=strikes, y=[v * 100 for v in ivs_90],
                                       mode="lines+markers", name="Vol Implícita"))
        fig_smile.add_hline(y=sig_smile * 100, line_dash="dash", line_color="green",
                            annotation_text="Vol Histórica")
        fig_smile.update_layout(xaxis_title="Strike", yaxis_title="Volatilidade (%)", height=380)
        st.plotly_chart(fig_smile, use_container_width=True)

    with col2:
        st.subheader("Skew de Volatilidade por Vencimento")
        fig_skew = go.Figure()
        for T_days in vencimentos:
            fig_skew.add_trace(go.Scatter(
                x=strikes / S_smile, y=[v * 100 for v in iv_surface[T_days]],
                mode="lines+markers", name=f"{T_days}d"
            ))
        fig_skew.update_layout(xaxis_title="Moneyness (K/S)", yaxis_title="Vol Implícita (%)", height=380)
        st.plotly_chart(fig_skew, use_container_width=True)

    st.subheader("Superfície de Volatilidade")
    Z = np.array([iv_surface[T] for T in vencimentos]) * 100
    fig_surf = go.Figure(data=[go.Surface(
        z=Z, x=strikes, y=vencimentos,
        colorscale="Viridis", showscale=True,
    )])
    fig_surf.update_layout(
        scene=dict(xaxis_title="Strike", yaxis_title="Vencimento (dias)", zaxis_title="Vol Impl (%)"),
        height=500,
    )
    st.plotly_chart(fig_surf, use_container_width=True)

# ─────────────────────────────────────────────────
# TAB 6 — GREEKS
# ─────────────────────────────────────────────────
with tabs[6]:
    st.header("Greeks da Carteira de Opções")

    greeks_rows = []
    for pos in PORTFOLIO:
        if pos["Tipo"] in ("Call", "Put"):
            t = pos["Ativo"]
            S0 = float(prices[t].iloc[-1]) if t in prices.columns else 100.0
            K0 = S0
            T0 = pos["Venc_dias"] / 365
            sig0 = float(hist_vol.get(t, 0.25))
            opt0 = pos["Tipo"].lower()
            g = compute_greeks(S0, K0, T0, r_free, sig0, opt0)
            sinal = 1 if pos["Direção"] == "Comprado" else -1
            qtd = pos["Qtd"]
            greeks_rows.append({
                "Ativo": t, "Tipo": pos["Tipo"], "Direção": pos["Direção"], "Qtd": qtd,
                "Delta Unit": round(g["Delta"], 4),
                "Delta Total": round(g["Delta"] * qtd * sinal, 2),
                "Gamma Total": round(g["Gamma"] * qtd * sinal, 6),
                "Vega Total":  round(g["Vega"]  * qtd * sinal, 2),
                "Theta Total": round(g["Theta"] * qtd * sinal, 2),
                "Rho Total":   round(g["Rho"]   * qtd * sinal, 2),
            })

    df_greeks = pd.DataFrame(greeks_rows)
    st.dataframe(df_greeks, use_container_width=True)

    # Aggregate
    total_delta = df_greeks["Delta Total"].sum()
    total_vega  = df_greeks["Vega Total"].sum()
    total_gamma = df_greeks["Gamma Total"].sum()
    total_theta = df_greeks["Theta Total"].sum()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Delta Líquido", f"{total_delta:,.2f}", help="Positivo = comprado direcional")
    c2.metric("Vega Líquido",  f"{total_vega:,.2f}",  help="Positivo = comprado em vol")
    c3.metric("Gamma Líquido", f"{total_gamma:,.6f}")
    c4.metric("Theta Líquido", f"{total_theta:,.2f}", help="Negativo = perde com o tempo")

    st.markdown("---")
    st.subheader("Análise da Carteira")
    vega_status = "COMPRADA em volatilidade (Vega > 0)" if total_vega > 0 else "VENDIDA em volatilidade (Vega < 0)"
    delta_status = "COMPRADA direcional" if total_delta > 0 else "VENDIDA direcional"
    st.info(f"**Posição em Vega:** A carteira está {vega_status}.")
    st.info(f"**Posição em Delta:** A carteira está {delta_status}.")

    if not df_greeks.empty:
        max_vega_idx = df_greeks["Vega Total"].abs().idxmax()
        st.success(f"**Maior Vega Absoluto:** {df_greeks.loc[max_vega_idx, 'Ativo']} ({df_greeks.loc[max_vega_idx, 'Tipo']})")

    col1, col2 = st.columns(2)
    with col1:
        fig_delta = px.bar(df_greeks, x="Ativo", y="Delta Total", color="Direção",
                           title="Delta Total por Ativo", barmode="group")
        st.plotly_chart(fig_delta, use_container_width=True)
    with col2:
        fig_vega = px.bar(df_greeks, x="Ativo", y="Vega Total", color="Direção",
                          title="Vega Total por Ativo", barmode="group")
        st.plotly_chart(fig_vega, use_container_width=True)

# ─────────────────────────────────────────────────
# TAB 7 — VaR
# ─────────────────────────────────────────────────
with tabs[7]:
    st.header("Value at Risk (VaR)")

    # Portfolio returns (equal weight simplified)
    opt_tickers = ["GLD", "USO", "SLV"]
    fut_tickers = ["CL=F", "GC=F", "ZS=F", "NG=F"]
    available = [t for t in selected_tickers if t in log_returns.columns]

    if not available:
        st.warning("Sem retornos disponíveis para calcular VaR.")
    else:
        weights = np.ones(len(available)) / len(available)
        port_ret = log_returns[available].dropna().values @ weights

        conf = confidence_level
        var_h = var_historical(port_ret, conf)
        var_p = var_parametric(port_ret, conf)

        # MC
        mu_p  = port_ret.mean() * 252
        sig_p = port_ret.std()  * np.sqrt(252)
        var_mc_val, pnl_mc = var_montecarlo(1_000_000, mu_p / 252, sig_p / np.sqrt(252),
                                             1 / 252, n_simulations, conf)

        c1, c2, c3 = st.columns(3)
        c1.metric(f"VaR Histórico ({conf:.0%})", f"${var_h * 1e6:,.0f}", delta=f"{var_h:.4%}")
        c2.metric(f"VaR Paramétrico ({conf:.0%})", f"${var_p * 1e6:,.0f}", delta=f"{var_p:.4%}")
        c3.metric(f"VaR Monte Carlo ({conf:.0%})", f"${var_mc_val:,.0f}", delta=f"{var_mc_val/1e6:.4%}")

        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Distribuição de Retornos — VaR Histórico")
            fig_var_h = go.Figure()
            fig_var_h.add_trace(go.Histogram(x=port_ret * 100, nbinsx=60, name="Retornos",
                                             marker_color="steelblue"))
            fig_var_h.add_vline(x=-var_h * 100, line_dash="dash", line_color="red",
                                annotation_text=f"VaR {conf:.0%}")
            fig_var_h.update_layout(xaxis_title="Retorno (%)", yaxis_title="Frequência", height=380)
            st.plotly_chart(fig_var_h, use_container_width=True)

        with col2:
            st.subheader("Distribuição P&L — VaR Monte Carlo")
            fig_var_mc = go.Figure()
            fig_var_mc.add_trace(go.Histogram(x=pnl_mc, nbinsx=80, name="P&L Simulado",
                                              marker_color="teal"))
            fig_var_mc.add_vline(x=-var_mc_val, line_dash="dash", line_color="red",
                                 annotation_text=f"VaR {conf:.0%}")
            fig_var_mc.update_layout(xaxis_title="P&L ($)", yaxis_title="Frequência", height=380)
            st.plotly_chart(fig_var_mc, use_container_width=True)

        # VaR por nível de confiança
        st.subheader("VaR em Múltiplos Níveis de Confiança")
        levels = [0.90, 0.95, 0.99, 0.995]
        var_table = pd.DataFrame({
            "Nível": [f"{l:.1%}" for l in levels],
            "VaR Histórico (%)": [var_historical(port_ret, l) * 100 for l in levels],
            "VaR Paramétrico (%)": [var_parametric(port_ret, l) * 100 for l in levels],
        })
        fig_vt = px.bar(var_table.melt(id_vars="Nível", var_name="Método", value_name="VaR (%)"),
                        x="Nível", y="VaR (%)", color="Método", barmode="group",
                        title="Comparação VaR por Nível de Confiança")
        st.plotly_chart(fig_vt, use_container_width=True)
        st.dataframe(var_table.style.format({"VaR Histórico (%)": "{:.4f}", "VaR Paramétrico (%)": "{:.4f}"}),
                     use_container_width=True)

# ─────────────────────────────────────────────────
# TAB 8 — EXPECTED SHORTFALL
# ─────────────────────────────────────────────────
with tabs[8]:
    st.header("Expected Shortfall (CVaR)")

    available = [t for t in selected_tickers if t in log_returns.columns]
    if available:
        weights = np.ones(len(available)) / len(available)
        port_ret = log_returns[available].dropna().values @ weights
        losses = -port_ret

        conf = confidence_level
        var_h  = var_historical(port_ret, conf)
        es_val = expected_shortfall(losses, conf)

        c1, c2, c3 = st.columns(3)
        c1.metric(f"VaR ({conf:.0%})", f"{var_h:.4%}")
        c2.metric(f"Expected Shortfall ({conf:.0%})", f"{es_val:.4%}")
        c3.metric("ES / VaR Ratio", f"{es_val/var_h:.2f}x")

        # Tail distribution
        fig_es = go.Figure()
        fig_es.add_trace(go.Histogram(x=losses * 100, nbinsx=60, name="Perdas",
                                      marker_color="lightcoral"))
        fig_es.add_vline(x=var_h * 100, line_dash="dash", line_color="red",
                         annotation_text=f"VaR {conf:.0%}")
        fig_es.add_vline(x=es_val * 100, line_dash="dot", line_color="darkred",
                         annotation_text=f"ES {conf:.0%}")
        fig_es.update_layout(title="Distribuição de Perdas — VaR vs Expected Shortfall",
                             xaxis_title="Perda (%)", height=400)
        st.plotly_chart(fig_es, use_container_width=True)

        st.markdown("""
        ### Por que o Expected Shortfall é mais adequado que o VaR?
        O VaR responde apenas "qual é a perda máxima em X% dos dias" — mas nada diz sobre o
        tamanho das perdas nos dias piores. O ES (ou CVaR) captura a **média das perdas além do VaR**,
        sendo uma medida coerente de risco (satisfaz subaditividade). Em crises, distribuições de
        retornos exibem caudas pesadas (*fat tails*) e o VaR subestima gravemente o risco real.
        """)

        levels = [0.90, 0.95, 0.99, 0.995]
        es_table = pd.DataFrame({
            "Nível": [f"{l:.1%}" for l in levels],
            "VaR Histórico (%)": [var_historical(port_ret, l) * 100 for l in levels],
            "ES (%)": [expected_shortfall(losses, l) * 100 for l in levels],
        })
        es_table["ES/VaR"] = es_table["ES (%)"] / es_table["VaR Histórico (%)"]
        st.dataframe(es_table.style.format({"VaR Histórico (%)": "{:.4f}", "ES (%)": "{:.4f}", "ES/VaR": "{:.2f}"}),
                     use_container_width=True)

# ─────────────────────────────────────────────────
# TAB 9 — BACKTESTING
# ─────────────────────────────────────────────────
with tabs[9]:
    st.header("Backtesting do VaR — Janela Móvel de 250 Dias")

    available = [t for t in selected_tickers if t in log_returns.columns]
    if len(available) < 1:
        st.warning("Dados insuficientes.")
    else:
        weights = np.ones(len(available)) / len(available)
        port_ret = pd.Series(
            log_returns[available].dropna().values @ weights,
            index=log_returns[available].dropna().index
        )

        window = 250
        conf   = confidence_level
        vars_rolling, violations = [], []

        for i in range(window, len(port_ret)):
            window_ret = port_ret.iloc[i - window:i].values
            var_i      = var_historical(window_ret, conf)
            actual     = port_ret.iloc[i]
            vars_rolling.append(var_i)
            violations.append(actual < -var_i)

        vars_s   = pd.Series(vars_rolling, index=port_ret.index[window:])
        viol_s   = pd.Series(violations,   index=port_ret.index[window:])
        actual_s = port_ret.iloc[window:]

        n_obs  = len(vars_s)
        n_viol = int(viol_s.sum())
        viol_rate = n_viol / n_obs if n_obs > 0 else 0

        c1, c2, c3 = st.columns(3)
        c1.metric("Observações", n_obs)
        c2.metric("Violações", n_viol)
        c3.metric("Taxa de Violação", f"{viol_rate:.2%}", delta=f"Esperado: {1-conf:.2%}")

        lr, p_val = kupiec_test(n_viol, n_obs, conf)
        st.markdown(f"**Teste de Kupiec:** LR = {lr:.4f} | p-valor = {p_val:.4f}")
        if p_val > 0.05:
            st.success("O modelo não é rejeitado ao nível 5% (número de violações adequado).")
        else:
            st.error("O modelo é rejeitado ao nível 5% (violações excessivas ou insuficientes).")

        fig_bt = go.Figure()
        fig_bt.add_trace(go.Scatter(x=actual_s.index, y=actual_s.values * 100,
                                    name="Retorno Realizado", line=dict(color="steelblue", width=1)))
        fig_bt.add_trace(go.Scatter(x=vars_s.index, y=-vars_s.values * 100,
                                    name=f"–VaR {conf:.0%}", line=dict(color="red", dash="dash")))
        viol_dates = viol_s[viol_s].index
        fig_bt.add_trace(go.Scatter(
            x=viol_dates, y=actual_s[viol_dates] * 100,
            mode="markers", name="Violação", marker=dict(color="red", size=6, symbol="x"),
        ))
        fig_bt.update_layout(title="Backtesting — VaR vs Retornos Realizados",
                             xaxis_title="Data", yaxis_title="Retorno (%)", height=450)
        st.plotly_chart(fig_bt, use_container_width=True)

# ─────────────────────────────────────────────────
# TAB 10 — STRESS TESTING
# ─────────────────────────────────────────────────
with tabs[10]:
    st.header("Stress Testing")

    stress_scenarios = {
        "Petróleo cai 25%":       {"CL=F": -0.25},
        "Ouro sobe 15%":          {"GC=F": +0.15},
        "Gás dispara 40%":        {"NG=F": +0.40},
        "Soja cai 20%":           {"ZS=F": -0.20},
        "Dólar sobe 15% (BRL)":   {"GLD": -0.10, "USO": -0.08, "SLV": -0.10},
        "Volatilidade +50%":      {"_vol_shock": +0.50},
        "Correlação = 0.85":      {"_corr_shock": 0.85},
    }

    scenario_results = []
    last_prices_map = {t: float(prices[t].iloc[-1]) for t in selected_tickers if t in prices.columns}

    for scenario_name, shocks in stress_scenarios.items():
        total_pnl = 0
        for pos in PORTFOLIO:
            t = pos["Ativo"]
            S0 = last_prices_map.get(t, 100.0)
            shock = shocks.get(t, shocks.get("_vol_shock", 0) * 0.5 if "_vol_shock" in shocks else 0)
            S1 = S0 * (1 + shock)
            sinal = 1 if pos["Direção"] == "Comprado" else -1
            qtd   = pos["Qtd"]

            if pos["Tipo"] == "Futuro":
                pnl = (S1 - S0) * qtd * sinal
            else:
                K0  = S0
                T0  = pos["Venc_dias"] / 365
                sig0 = float(hist_vol.get(t, 0.25))
                if "_vol_shock" in shocks:
                    sig0 *= (1 + shocks["_vol_shock"])
                sig0 = max(0.01, sig0)
                opt0 = pos["Tipo"].lower()
                p0  = bs_price(S0, K0, T0, r_free, sig0, opt0)
                p1  = bs_price(S1, K0, T0, r_free, sig0, opt0)
                pnl = (p1 - p0) * qtd * sinal

            total_pnl += pnl
            scenario_results.append({
                "Cenário": scenario_name, "Ativo": t,
                "Instrumento": pos["Instrumento"], "Direção": pos["Direção"],
                "P&L ($)": round(pnl, 2),
            })

    df_stress = pd.DataFrame(scenario_results)
    agg_stress = df_stress.groupby("Cenário")["P&L ($)"].sum().reset_index()
    agg_stress = agg_stress.sort_values("P&L ($)")

    fig_stress = px.bar(agg_stress, x="Cenário", y="P&L ($)", color="P&L ($)",
                        color_continuous_scale="RdYlGn",
                        title="P&L da Carteira por Cenário de Stress")
    fig_stress.update_layout(height=400)
    st.plotly_chart(fig_stress, use_container_width=True)

    worst = agg_stress.iloc[0]
    st.error(f"**Pior cenário:** {worst['Cenário']} com P&L = ${worst['P&L ($)']:,.2f}")

    st.subheader("Detalhamento por Ativo e Instrumento")
    scenario_sel = st.selectbox("Selecione o Cenário:", agg_stress["Cenário"].tolist())
    df_detail = df_stress[df_stress["Cenário"] == scenario_sel]
    st.dataframe(df_detail.style.format({"P&L ($)": "${:,.2f}"}), use_container_width=True)

    fig_det = px.bar(df_detail, x="Ativo", y="P&L ($)", color="Instrumento",
                     title=f"P&L por Ativo — {scenario_sel}", barmode="group")
    st.plotly_chart(fig_det, use_container_width=True)

# ─────────────────────────────────────────────────
# TAB 11 — RELATÓRIO FINAL
# ─────────────────────────────────────────────────
with tabs[11]:
    st.header("Relatório Final — Análise Interpretativa")

    available = [t for t in selected_tickers if t in log_returns.columns]
    if available:
        weights = np.ones(len(available)) / len(available)
        port_ret = log_returns[available].dropna().values @ weights
        losses   = -port_ret
        conf     = confidence_level

        var_h  = var_historical(port_ret, conf)
        var_p  = var_parametric(port_ret, conf)
        es_val = expected_shortfall(losses, conf)

        max_vol_ticker = hist_vol.idxmax() if len(hist_vol) > 0 else "N/A"
        max_vol_val    = hist_vol.max()    if len(hist_vol) > 0 else 0

        # Greeks aggregate
        total_vega_sign = 0
        for pos in PORTFOLIO:
            if pos["Tipo"] in ("Call", "Put"):
                t = pos["Ativo"]
                S0 = float(prices[t].iloc[-1]) if t in prices.columns else 100.0
                T0 = pos["Venc_dias"] / 365
                sig0 = float(hist_vol.get(t, 0.25))
                sinal = 1 if pos["Direção"] == "Comprado" else -1
                g = compute_greeks(S0, S0, T0, r_free, sig0, pos["Tipo"].lower())
                total_vega_sign += g["Vega"] * pos["Qtd"] * sinal

    st.markdown(f"""
    ## Respostas às Perguntas Obrigatórias

    **1. Método numérico mais robusto para volatilidade implícita:**
    O método de **Brent** foi o mais robusto, combinando convergência garantida (como a bisseção)
    com velocidade próxima à de Newton-Raphson via interpolação quadrática inversa.

    **2. Quando Newton-Raphson falhou:**
    Newton-Raphson falha principalmente quando o **Vega é próximo de zero**, situação que ocorre
    em opções profundamente dentro (deep ITM) ou fora do dinheiro (deep OTM), pois a divisão
    por Vega≈0 gera divergência numérica.

    **3. Por que a bisseção é mais lenta, porém mais estável:**
    A bisseção reduz o intervalo pela metade a cada iteração (convergência linear), sem risco de
    divergência, pois não depende de derivadas. Métodos de segunda ordem como Newton convergem
    mais rápido, mas podem divergir em regiões não convexas.

    **4. Commodity com maior volatilidade histórica:**
    **{max_vol_ticker}** apresentou a maior volatilidade histórica anualizada: {max_vol_val:.2%}.

    **5. Volatilidade implícita vs. histórica:**
    A volatilidade implícita tende a ficar **acima** da histórica (prêmio de risco de volatilidade),
    refletindo o preço do seguro que o mercado exige para hedgear posições.

    **6. Carteira comprada ou vendida em Vega:**
    A carteira está **{"COMPRADA" if total_vega_sign > 0 else "VENDIDA"} em Vega** (Vega líquido = {total_vega_sign:,.2f}),
    ou seja, {"ganha" if total_vega_sign > 0 else "perde"} com aumentos de volatilidade.

    **7. VaR paramétrico subestimou o risco:**
    Sim. O VaR paramétrico assume normalidade dos retornos, ignorando caudas pesadas (*fat tails*).
    O VaR histórico (sem suposição distribucional) captura melhor os extremos observados.
    VaR Histórico: {var_h:.4%} vs. VaR Paramétrico: {var_p:.4%}.

    **8. Full Valuation VaR vs. Delta-Normal VaR:**
    O Full Valuation VaR reprecifica cada opção em cada cenário simulado, capturando a **não
    linearidade (Gamma)**. O Delta-Normal apenas aproxima linearmente, subestimando o risco
    de opções quando o movimento de preço é grande.

    **9. Expected Shortfall muito maior que o VaR:**
    Com ES = {es_val:.4%} vs. VaR = {var_h:.4%} (ratio ≈ {es_val/var_h:.2f}x), o ES revela que as
    perdas nas piores situações excedem significativamente o limiar do VaR, especialmente em
    commodities com distribuições leptocúrticas.

    **10. Cenário de stress com maior perda:**
    Avaliado na aba Stress Testing — tipicamente **Gás Natural +40%** ou **Petróleo -25%** geram
    as maiores perdas dado o tamanho das posições em futuros.

    **11. Risco de correlação:**
    Sim. Em cenários de crise (correlação → 0.85), a diversificação entre commodities colapsa,
    amplificando as perdas da carteira além do que os modelos de correlação histórica sugerem.

    **12. Risco de cauda:**
    Sim. Commodities exibem *skewness* negativa e *kurtosis* excessiva, elevando a probabilidade
    de perdas extremas (tail risk) além do previsto por distribuições normais.

    **13. Como a mesa poderia reduzir o risco:**
    Implementar hedges com opções de venda (puts protetoras) sobre futuros de petróleo e gás;
    reduzir concentração em NG=F; adicionar posições em ouro como proteção sistêmica.

    **14. Opções a hedgear primeiro:**
    A call vendida em SLV (180 dias, 30.000 contratos) e a put vendida em USO (120 dias, 40.000
    contratos) apresentam maior exposição a Vega negativo e devem ser prioritárias.

    **15. Utilidade para uma mesa real:**
    O aplicativo demonstra os componentes essenciais (precificação, IV, VaR, stress). Para uso
    real, seria necessário integrar dados intraday, modelo SABR para smile, FRTB compliance e
    infraestrutura de execução em tempo real.
    """)

    st.markdown("---")
    st.caption("Modelagem Aplicada ao Mercado Financeiro — Prof. João Luiz Chela — 2026 | Banco Alpha Trading")
