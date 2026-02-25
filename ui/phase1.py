"""Phase 1: Dual-Ttar parameter identification (shared params + per-mecha u)."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.optimizer import optimize_dual_ttar

_COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5",
]


def _make_color_list(n: int) -> list[str]:
    return [_COLORS[i % len(_COLORS)] for i in range(n)]


def render():
    st.header("Phase 1: Dual-Ttar パラメータ同定")

    data_source = st.session_state.cleansed_data
    if data_source is None:
        data_source = st.session_state.filtered_data
    if data_source is None:
        st.warning("先にPhase 0 / 0.5を完了してください。")
        return

    col_config = st.session_state.col_config
    ton_col = col_config["ton"]
    vp_col = col_config["vp"]
    Whm_col = col_config["Whm"]
    Tenv_col = col_config["Tenv"]
    mecha_col = col_config.get("mecha", "mecha")
    quality_Db1 = col_config["quality_Db1"]
    quality_Dr1 = col_config["quality_Dr1"]

    multiplier = st.session_state.quality_multiplier

    st.info(
        f"品質乗数={multiplier:.4f}, "
        f"Db1={quality_Db1}, Dr1={quality_Dr1}"
    )

    # Build per-mecha data
    mecha_targets = ["TYP", "ツブレ", "カスレ"]
    mecha_data = {}
    mecha_dfs = {}

    for mecha_state in mecha_targets:
        df = data_source.copy()
        if mecha_col in df.columns:
            df = df[df[mecha_col] == mecha_state]
        if len(df) == 0:
            continue

        for qcol in [quality_Db1, quality_Dr1]:
            if qcol and qcol in df.columns:
                df[qcol] = pd.to_numeric(df[qcol], errors="coerce")

        required_cols = [quality_Db1, quality_Dr1, ton_col, Whm_col, Tenv_col, vp_col]
        required_cols = [c for c in required_cols if c and c in df.columns]
        df_valid = df.dropna(subset=required_cols)

        if len(df_valid) < 2:
            st.warning(f"{mecha_state}: データ不足 ({len(df_valid)}行)")
            continue

        data = {
            "ton": df_valid[ton_col].values.astype(float),
            "Whm": df_valid[Whm_col].values.astype(float),
            "Tenv": df_valid[Tenv_col].values.astype(float),
            "Db1": df_valid[quality_Db1].values.astype(float),
            "Dr1": df_valid[quality_Dr1].values.astype(float),
            "vp": df_valid[vp_col].values.astype(float),
        }

        mecha_data[mecha_state] = data
        mecha_dfs[mecha_state] = df_valid

    if not mecha_data:
        st.error("有効なメカ状態データがありません。")
        return

    # Show data summary
    st.subheader("データサマリ")
    for mname, data in mecha_data.items():
        n = len(data["ton"])
        speeds = sorted(np.unique(data["vp"]))
        st.write(f"**{mname}**: {n}行, 速度={speeds}")

    # Show current parameter fix settings
    param_fix = st.session_state.param_fix
    with st.expander("パラメータ固定設定"):
        for name in ["Ca", "Cb", "Ttar1", "Ttar2", "a", "u", "Ch", "vmin"]:
            mode = param_fix[name]["mode"]
            val = param_fix[name]["value"]
            if mode == "fixed":
                st.text(f"  {name}: 固定 = {val}")
            else:
                st.text(f"  {name}: 最適化")

    # Run optimization
    if st.button("Dual-Ttar最適化を実行", type="primary", use_container_width=True):
        n_mecha = len(mecha_data)
        n_params = 7 + n_mecha  # Ca,Cb,Ttar1,Ttar2,a,Ch,vmin + per-mecha u
        with st.spinner(f"Dual-Ttar最適化中 ({n_params}パラメータ, {n_mecha}メカ状態)..."):
            result = optimize_dual_ttar(
                mecha_data, param_fix,
                multiplier=multiplier,
            )

        st.session_state.phase1_result = result

        _show_result(result, mecha_data, mecha_dfs, col_config)
        st.session_state.phase_completed[1] = True

    # Show previous results if available
    if st.session_state.phase1_result and not st.session_state.phase_completed.get(1):
        _show_previous_result()

    # Proceed button
    if st.session_state.phase_completed.get(1):
        st.divider()
        if st.button("Phase 2 へ進む", use_container_width=True):
            st.session_state.current_phase = 2
            st.rerun()


def _show_result(result, mecha_data, mecha_dfs, col_config):
    """Display optimization results with dual fitting plots."""
    st.subheader("共有パラメータ")
    res_cols = st.columns(4)
    with res_cols[0]:
        st.metric("Ca", f"{result['Ca']}")
        st.metric("Cb", f"{result['Cb']}")
    with res_cols[1]:
        st.metric("Ttar1", f"{result['Ttar1']}")
        st.metric("Ttar2", f"{result['Ttar2']}")
    with res_cols[2]:
        st.metric("a", f"{result['a']}")
        st.metric("Ch", f"{result['Ch']}")
    with res_cols[3]:
        st.metric("vmin", f"{result['vmin']}")

    # Per-mecha u and R²
    st.subheader("メカ状態別 u と R²")
    u_cols = st.columns(len(mecha_data))
    mecha_key_map = {"TYP": "u_typ", "ツブレ": "u_tsubure", "カスレ": "u_kasure"}
    r2_b_per = result.get("r_squared_b_per_mecha", {})
    r2_r_per = result.get("r_squared_r_per_mecha", {})

    for i, mname in enumerate(mecha_data.keys()):
        u_key = mecha_key_map.get(mname, f"u_{mname}")
        with u_cols[i]:
            st.metric(f"u ({mname})", f"{result.get(u_key, '?')}")
            r2_b = r2_b_per.get(mname)
            if r2_b is not None:
                st.metric(f"R²_Db1 ({mname})", f"{r2_b:.6f}")
            r2_r = r2_r_per.get(mname)
            if r2_r is not None:
                st.metric(f"R²_Dr1 ({mname})", f"{r2_r:.6f}")

    mc1, mc2 = st.columns(2)
    with mc1:
        st.metric("R²_Db1 (全体)", f"{result['r_squared_b']:.6f}")
    with mc2:
        st.metric("R²_Dr1 (全体)", f"{result['r_squared_r']:.6f}")

    # Per-mecha fitting plots
    D1_per = result.get("D1_per_mecha", {})
    Db1_per = result.get("Db1_per_mecha", {})
    Dr_calc_per = result.get("Dr_calc_per_mecha", {})
    Dr1_per = result.get("Dr1_per_mecha", {})

    st.divider()
    st.subheader("Db1 フィッティング (ton vs D1 vs Db1)")

    for mname in mecha_data.keys():
        D1_calc = D1_per.get(mname)
        Db1 = Db1_per.get(mname)
        if D1_calc is None or Db1 is None:
            continue

        ton_arr = mecha_data[mname]["ton"]
        vp_arr = mecha_data[mname]["vp"]
        speeds = sorted(np.unique(vp_arr))
        speed_colors = _make_color_list(len(speeds))

        u_key = mecha_key_map.get(mname, f"u_{mname}")
        r2_val = r2_b_per.get(mname, 0)

        # Fitting + Residual side by side
        fig_fit = go.Figure()
        for si_idx, sp in enumerate(speeds):
            mask = vp_arr == sp
            sort_idx = np.argsort(ton_arr[mask])
            fig_fit.add_trace(go.Scatter(
                x=ton_arr[mask][sort_idx], y=Db1[mask][sort_idx],
                mode="markers", name=f"Db1 vp={sp}",
                marker=dict(color=speed_colors[si_idx], size=6),
                legendgroup=f"vp{sp}",
            ))
            fig_fit.add_trace(go.Scatter(
                x=ton_arr[mask][sort_idx], y=D1_calc[mask][sort_idx],
                mode="lines", name=f"D1 vp={sp}",
                line=dict(color=speed_colors[si_idx], dash="dash"),
                legendgroup=f"vp{sp}", showlegend=False,
            ))
        fig_fit.update_layout(
            title=f"Db1 {mname} (u={result.get(u_key, '?')}, R²={r2_val:.4f})",
            xaxis_title="ton", yaxis_title="Db1",
            height=350, margin=dict(l=40, r=20, t=40, b=40),
        )

        residuals = D1_calc - Db1
        fig_res = go.Figure()
        for si_idx, sp in enumerate(speeds):
            mask = vp_arr == sp
            fig_res.add_trace(go.Scatter(
                x=ton_arr[mask], y=residuals[mask],
                mode="markers", name=f"vp={sp}",
                marker=dict(color=speed_colors[si_idx], size=6),
            ))
        fig_res.add_hline(y=0, line_dash="dash", line_color="gray")
        fig_res.update_layout(
            title=f"残差 Db1 ({mname})",
            xaxis_title="ton", yaxis_title="残差 (D1 - Db1)",
            height=350, margin=dict(l=40, r=20, t=40, b=40),
        )

        pc1, pc2 = st.columns(2)
        with pc1:
            st.plotly_chart(fig_fit, use_container_width=True)
        with pc2:
            st.plotly_chart(fig_res, use_container_width=True)

    st.divider()
    st.subheader("Dr1 フィッティング (ton vs (D2-D1) vs Dr1)")

    for mname in mecha_data.keys():
        Dr_calc = Dr_calc_per.get(mname)
        Dr1 = Dr1_per.get(mname)
        if Dr_calc is None or Dr1 is None:
            continue

        ton_arr = mecha_data[mname]["ton"]
        vp_arr = mecha_data[mname]["vp"]
        speeds = sorted(np.unique(vp_arr))
        speed_colors = _make_color_list(len(speeds))

        u_key = mecha_key_map.get(mname, f"u_{mname}")
        r2_val = r2_r_per.get(mname, 0)

        fig_fit = go.Figure()
        for si_idx, sp in enumerate(speeds):
            mask = vp_arr == sp
            sort_idx = np.argsort(ton_arr[mask])
            fig_fit.add_trace(go.Scatter(
                x=ton_arr[mask][sort_idx], y=Dr1[mask][sort_idx],
                mode="markers", name=f"Dr1 vp={sp}",
                marker=dict(color=speed_colors[si_idx], size=6),
                legendgroup=f"vp{sp}",
            ))
            fig_fit.add_trace(go.Scatter(
                x=ton_arr[mask][sort_idx], y=Dr_calc[mask][sort_idx],
                mode="lines", name=f"D2-D1 vp={sp}",
                line=dict(color=speed_colors[si_idx], dash="dash"),
                legendgroup=f"vp{sp}", showlegend=False,
            ))
        fig_fit.update_layout(
            title=f"Dr1 {mname} (u={result.get(u_key, '?')}, R²={r2_val:.4f})",
            xaxis_title="ton", yaxis_title="Dr1",
            height=350, margin=dict(l=40, r=20, t=40, b=40),
        )

        residuals = Dr_calc - Dr1
        fig_res = go.Figure()
        for si_idx, sp in enumerate(speeds):
            mask = vp_arr == sp
            fig_res.add_trace(go.Scatter(
                x=ton_arr[mask], y=residuals[mask],
                mode="markers", name=f"vp={sp}",
                marker=dict(color=speed_colors[si_idx], size=6),
            ))
        fig_res.add_hline(y=0, line_dash="dash", line_color="gray")
        fig_res.update_layout(
            title=f"残差 Dr1 ({mname})",
            xaxis_title="ton", yaxis_title="残差 (D2-D1 - Dr1)",
            height=350, margin=dict(l=40, r=20, t=40, b=40),
        )

        pc1, pc2 = st.columns(2)
        with pc1:
            st.plotly_chart(fig_fit, use_container_width=True)
        with pc2:
            st.plotly_chart(fig_res, use_container_width=True)


def _show_previous_result():
    """Show previously computed results."""
    result = st.session_state.phase1_result
    st.subheader("前回の結果")
    for k in ["Ca", "Cb", "Ttar1", "Ttar2", "a", "u_typ", "u_tsubure", "u_kasure",
              "Ch", "vmin", "r_squared_b", "r_squared_r"]:
        if k in result:
            val = result[k]
            if isinstance(val, float):
                st.text(f"  {k}: {val:.6f}")
            else:
                st.text(f"  {k}: {val}")
    r2_b_per = result.get("r_squared_b_per_mecha", {})
    r2_r_per = result.get("r_squared_r_per_mecha", {})
    for mname in r2_b_per:
        st.text(f"  R²_Db1({mname}): {r2_b_per[mname]:.6f}")
    for mname in r2_r_per:
        st.text(f"  R²_Dr1({mname}): {r2_r_per[mname]:.6f}")
