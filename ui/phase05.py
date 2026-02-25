"""Phase 0.5: Outlier cleansing with MAD-based detection."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.cleansing import cleanse_unique_dataset
from ui.components import format_unique_key


def render():
    st.header("Phase 0.5: 外れ値クレンジング")

    filtered = st.session_state.filtered_data
    if filtered is None:
        st.warning("先にPhase 0を完了してください。")
        return

    col_config = st.session_state.col_config
    ton_col = col_config["ton"]
    quality_Db1 = col_config["quality_Db1"]
    unique_keys = col_config.get("unique_keys", [])
    unique_keys = [k for k in unique_keys if k in filtered.columns and k != ton_col]

    if quality_Db1 is None or quality_Db1 not in filtered.columns:
        st.error("品質カラムDb1が未設定またはデータに存在しません。")
        return

    # Convert quality_Db1 to numeric
    df = filtered.copy()
    df[quality_Db1] = pd.to_numeric(df[quality_Db1], errors="coerce")

    # Outlier threshold slider
    k = st.slider("外れ値閾値 (k x MAD)", 1.0, 10.0,
                   st.session_state.outlier_k, 0.1)
    st.session_state.outlier_k = k

    # Run cleansing (based on Db1)
    cleansed = cleanse_unique_dataset(df, ton_col, quality_Db1, unique_keys, k)

    # Build group list with formatted labels
    if unique_keys:
        groups_raw = list(cleansed.groupby(unique_keys, sort=False))
    else:
        groups_raw = [("all", cleansed)]

    group_list = [(format_unique_key(name, unique_keys), gdf) for name, gdf in groups_raw]

    total_outliers = cleansed["is_outlier"].sum()
    st.info(f"{len(group_list)} ユニークデータセット中、{total_outliers} 件の外れ値を検出")

    # --- Plot all unique datasets in 2-column grid ---
    st.subheader("ユニーク別プロット一覧")
    N_COLS = 2
    for row_start in range(0, len(group_list), N_COLS):
        cols = st.columns(N_COLS)
        for col_idx in range(N_COLS):
            gi = row_start + col_idx
            if gi >= len(group_list):
                break
            uid, gdf = group_list[gi]

            valid_mask = gdf[quality_Db1].notna()
            gdf_valid = gdf[valid_mask].sort_values(ton_col)

            with cols[col_idx]:
                if len(gdf_valid) == 0:
                    st.text(f"{uid}: 有効データなし")
                    continue

                fig = go.Figure()
                normal = gdf_valid[~gdf_valid["is_outlier"]]
                fig.add_trace(go.Scatter(
                    x=normal[ton_col], y=normal[quality_Db1],
                    mode="markers+lines", name="正常",
                    marker=dict(color="blue", size=5),
                ))
                outliers = gdf_valid[gdf_valid["is_outlier"]]
                if len(outliers) > 0:
                    fig.add_trace(go.Scatter(
                        x=outliers[ton_col], y=outliers[quality_Db1],
                        mode="markers", name="外れ値",
                        marker=dict(color="red", size=8, symbol="x"),
                    ))
                fig.update_layout(
                    title=uid,
                    xaxis_title=ton_col,
                    yaxis_title=quality_Db1,
                    height=300,
                    margin=dict(l=40, r=20, t=40, b=40),
                    showlegend=False,
                )
                st.plotly_chart(fig, use_container_width=True)

    # --- Manual toggle per unique dataset ---
    st.divider()
    st.subheader("手動除外/復帰")
    uid_options = [uid for uid, _ in group_list]
    selected_uid = st.selectbox("ユニークデータセットを選択", uid_options)

    for uid, gdf in group_list:
        if uid != selected_uid:
            continue

        valid_mask = gdf[quality_Db1].notna()
        gdf_valid = gdf[valid_mask].sort_values(ton_col)

        if len(gdf_valid) > 0:
            for idx, row in gdf_valid.iterrows():
                is_out = cleansed.loc[idx, "is_outlier"]
                label = f"ton={row[ton_col]}, Db1={row[quality_Db1]:.4f}"
                new_val = st.checkbox(
                    f"除外: {label}",
                    value=bool(is_out),
                    key=f"manual_{idx}",
                )
                cleansed.loc[idx, "is_outlier"] = new_val
        break

    st.divider()
    if st.button("クレンジング適用して次へ進む", type="primary", use_container_width=True):
        # Remove outliers
        clean_data = cleansed[~cleansed["is_outlier"]].drop(columns=["is_outlier"])
        st.session_state.cleansed_data = clean_data.reset_index(drop=True)

        # Rebuild unique datasets from cleansed data
        unique_datasets = {}
        if unique_keys:
            for name, group in clean_data.groupby(unique_keys, sort=False):
                uid = format_unique_key(name, unique_keys)
                unique_datasets[uid] = group.reset_index(drop=True)
        else:
            unique_datasets["all"] = clean_data.reset_index(drop=True)
        st.session_state.unique_datasets = unique_datasets

        removed = cleansed["is_outlier"].sum()
        st.session_state.phase_completed[0.5] = True
        st.success(f"クレンジング完了: {removed} 件除外、残り {len(clean_data)} 行")
        st.session_state.current_phase = 1
        st.rerun()
