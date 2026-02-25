"""Phase 2: Drtar + Dr2 peak analysis + X plot."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.analysis import compute_drtar, compute_x_per_tenv

_TENV_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]


def render():
    st.header("Phase 2: Drtar + Dr2分析")

    p1 = st.session_state.phase1_result
    if p1 is None:
        st.warning("先にPhase 1を完了してください。")
        return

    data_source = st.session_state.cleansed_data
    if data_source is None:
        data_source = st.session_state.filtered_data
    if data_source is None:
        st.warning("データがありません。")
        return

    col_config = st.session_state.col_config
    ton_col = col_config["ton"]
    vp_col = col_config["vp"]
    Whm_col = col_config["Whm"]
    Tenv_col = col_config["Tenv"]
    mecha_col = col_config.get("mecha", "mecha")
    quality_Dr2 = col_config["quality_Dr2"]
    multiplier = st.session_state.quality_multiplier

    # Filter to TYP data
    df_typ = data_source.copy()
    if mecha_col in df_typ.columns:
        df_typ = df_typ[df_typ[mecha_col] == "TYP"]

    if len(df_typ) == 0:
        st.error("TYPデータがありません。")
        return

    # Convert numeric
    for c in [ton_col, vp_col, Whm_col, Tenv_col]:
        df_typ[c] = pd.to_numeric(df_typ[c], errors="coerce")
    if quality_Dr2 and quality_Dr2 in df_typ.columns:
        df_typ[quality_Dr2] = pd.to_numeric(df_typ[quality_Dr2], errors="coerce")
    df_typ = df_typ.dropna(subset=[ton_col, vp_col, Whm_col, Tenv_col])

    # --- Section 1: Filter Settings ---
    st.subheader("フィルタ設定")

    vp_unique = sorted(df_typ[vp_col].dropna().unique())
    Whm_unique = sorted(df_typ[Whm_col].dropna().unique())

    fc1, fc2 = st.columns(2)
    with fc1:
        sel_vp = st.selectbox("vp (速度)", vp_unique)
    with fc2:
        sel_Whm = st.selectbox("Whm (熱エネルギー)", Whm_unique)

    # Prepare TYP data arrays
    typ_data = {
        "ton": df_typ[ton_col].values.astype(float),
        "Whm": df_typ[Whm_col].values.astype(float),
        "Tenv": df_typ[Tenv_col].values.astype(float),
        "vp": df_typ[vp_col].values.astype(float),
    }

    # Dr2 data array
    if quality_Dr2 and quality_Dr2 in df_typ.columns:
        dr2_col_data = df_typ[quality_Dr2].values.astype(float) * multiplier
    else:
        dr2_col_data = np.zeros(len(df_typ))

    if st.button("分析実行", type="primary", use_container_width=True):
        _run_analysis(typ_data, dr2_col_data, p1, sel_vp, sel_Whm, multiplier, col_config)

    # Show previous analysis results
    analysis = st.session_state.analysis_result
    if analysis is not None:
        _show_analysis(analysis, col_config)


def _run_analysis(typ_data, dr2_col_data, p1, sel_vp, sel_Whm, multiplier, col_config):
    """Run Drtar + Dr2 peak + X computation."""
    fitted_params = {
        "Ca": p1["Ca"], "Cb": p1["Cb"],
        "Ttar1": p1["Ttar1"], "Ttar2": p1["Ttar2"],
        "a": p1["a"], "Ch": p1["Ch"], "vmin": p1["vmin"],
        "u_typ": p1["u_typ"],
    }

    with st.spinner("分析中..."):
        x_result = compute_x_per_tenv(
            typ_data, fitted_params,
            vp_filter=sel_vp,
            Whm_filter=sel_Whm,
            dr2_col_data=dr2_col_data,
            multiplier=multiplier,
        )

    st.session_state.analysis_result = {
        "x_result": x_result,
        "vp": sel_vp,
        "Whm": sel_Whm,
    }
    st.session_state.phase_completed[2] = True


def _show_analysis(analysis, col_config):
    """Display analysis results."""
    x_result = analysis["x_result"]
    drtar = x_result["drtar"]
    drtar_details = x_result.get("drtar_details", [])
    results = x_result["results"]

    st.divider()

    # --- Section 2: Drtar ---
    st.subheader("Drtar")
    st.caption(f"vp={analysis['vp']}, Whm={analysis['Whm']}")

    if drtar is not None:
        st.metric("Drtar (Tenv平均D2)", f"{drtar:.6f}")

        if drtar_details:
            detail_data = []
            for d in drtar_details:
                detail_data.append({
                    "Tenv": d["Tenv"],
                    "max(D2-D1)": f"{d['max_Dr']:.6f}",
                    "D2 at max": f"{d['D2_at_max']:.6f}",
                    "ton at max": f"{d['ton_at_max']:.2f}",
                })
            st.dataframe(pd.DataFrame(detail_data), use_container_width=True)
    else:
        st.warning("Drtarを計算できませんでした (データなし)")

    if not results:
        st.warning("Tenv条件のデータが不足しています。")
        return

    st.divider()

    # --- Section 3: ton vs Dr2 per Tenv ---
    st.subheader("ton vs Dr2 (Tenv別)")

    fig_dr2 = go.Figure()
    for i, r in enumerate(results):
        color = _TENV_COLORS[i % len(_TENV_COLORS)]
        tenv_label = f"Tenv={r['Tenv']}"

        # Scatter: raw data
        fig_dr2.add_trace(go.Scatter(
            x=r["ton_data"], y=r["dr2_data"],
            mode="markers", name=f"{tenv_label} (実測)",
            marker=dict(color=color, size=6),
            legendgroup=tenv_label,
        ))

        # Line: spline smooth
        if len(r["ton_smooth"]) > 1:
            fig_dr2.add_trace(go.Scatter(
                x=r["ton_smooth"], y=r["dr2_smooth"],
                mode="lines", name=f"{tenv_label} (近似)",
                line=dict(color=color, dash="dash"),
                legendgroup=tenv_label, showlegend=False,
            ))

        # Peak marker
        fig_dr2.add_trace(go.Scatter(
            x=[r["ton_peak"]], y=[r["dr2_peak"]],
            mode="markers", name=f"{tenv_label} ピーク",
            marker=dict(color=color, size=12, symbol="star"),
            legendgroup=tenv_label, showlegend=False,
        ))

    fig_dr2.update_layout(
        title="ton vs Dr2 (Tenv別、スプライン近似)",
        xaxis_title="ton",
        yaxis_title="Dr2",
        height=450,
        margin=dict(l=40, r=20, t=40, b=40),
    )
    st.plotly_chart(fig_dr2, use_container_width=True)

    st.divider()

    # --- Section 4: Tenv vs X ---
    st.subheader("Tenv vs X (ton差分)")

    tenv_vals = []
    x_vals = []
    ton_drtar_vals = []
    ton_peak_vals = []

    table_data = []
    for r in results:
        tenv_vals.append(r["Tenv"])
        x_vals.append(r["X"])
        ton_drtar_vals.append(r["ton_Drtar"])
        ton_peak_vals.append(r["ton_peak"])

        table_data.append({
            "Tenv": r["Tenv"],
            "ton_Drtar": f"{r['ton_Drtar']:.4f}" if r["ton_Drtar"] is not None else "N/A",
            "ton_peak": f"{r['ton_peak']:.4f}",
            "Dr2_peak": f"{r['dr2_peak']:.6f}",
            "X": f"{r['X']:.4f}" if r["X"] is not None else "N/A",
        })

    # Table
    st.dataframe(pd.DataFrame(table_data), use_container_width=True)

    # Plot Tenv vs X
    valid_x = [(t, x) for t, x in zip(tenv_vals, x_vals) if x is not None]
    if valid_x:
        t_arr = [v[0] for v in valid_x]
        x_arr = [v[1] for v in valid_x]

        fig_x = go.Figure()
        fig_x.add_trace(go.Scatter(
            x=t_arr, y=x_arr,
            mode="lines+markers",
            name="X = ton_peak - ton_Drtar",
            marker=dict(color="#1f77b4", size=10),
            line=dict(color="#1f77b4"),
        ))
        fig_x.update_layout(
            title="Tenv vs X",
            xaxis_title="Tenv",
            yaxis_title="X (ton差分)",
            height=400,
            margin=dict(l=40, r=20, t=40, b=40),
        )
        st.plotly_chart(fig_x, use_container_width=True)

    # Also plot ton_Drtar and ton_peak per Tenv
    valid_tons = [(t, td, tp) for t, td, tp in zip(tenv_vals, ton_drtar_vals, ton_peak_vals)
                  if td is not None]
    if valid_tons:
        fig_tons = go.Figure()
        fig_tons.add_trace(go.Scatter(
            x=[v[0] for v in valid_tons],
            y=[v[1] for v in valid_tons],
            mode="lines+markers", name="ton_Drtar",
            marker=dict(color="#ff7f0e", size=8),
        ))
        fig_tons.add_trace(go.Scatter(
            x=[v[0] for v in valid_tons],
            y=[v[2] for v in valid_tons],
            mode="lines+markers", name="ton_peak (Dr2)",
            marker=dict(color="#2ca02c", size=8),
        ))
        fig_tons.update_layout(
            title="Tenv vs ton_Drtar / ton_peak",
            xaxis_title="Tenv",
            yaxis_title="ton",
            height=400,
            margin=dict(l=40, r=20, t=40, b=40),
        )
        st.plotly_chart(fig_tons, use_container_width=True)
