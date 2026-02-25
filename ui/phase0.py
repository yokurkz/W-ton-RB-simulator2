"""Phase 0: Data preparation - column mapping, filtering, unique key definition."""

import numpy as np
import pandas as pd
import streamlit as st

from ui.components import format_unique_key

# Expected column names for auto-mapping
AUTO_MAP_COLS = {
    "ton": "ton",
    "vp": "vp",
    "Whm": "Whm",
    "Tenv": "Tenv",
    "model": "model",
    "media": "media",
    "mecha": "mecha",
}


def render():
    st.header("Phase 0: データ準備")

    df = st.session_state.raw_data
    if df is None:
        st.warning("サイドバーからCSVファイルをアップロードしてください。")
        return

    st.write(f"データサイズ: {df.shape[0]} 行 x {df.shape[1]} 列")
    all_cols = list(df.columns)
    numeric_cols = list(df.select_dtypes(include="number").columns)

    # --- Model / Media Selection ---
    st.subheader("機種・媒体選択")

    col_config = st.session_state.col_config

    # Auto-map column names
    for key, default_name in AUTO_MAP_COLS.items():
        if default_name in all_cols:
            col_config[key] = default_name

    c1, c2 = st.columns(2)

    model_col = col_config.get("model", "model")
    if model_col in df.columns:
        models = sorted(df[model_col].dropna().unique())
        with c1:
            sel_model = st.selectbox(
                "機種 (model)", models,
                index=models.index(st.session_state.selected_model)
                if st.session_state.selected_model in models else 0,
            )
            st.session_state.selected_model = sel_model

    media_col = col_config.get("media", "media")
    if media_col in df.columns:
        medias = sorted(df[media_col].dropna().unique())
        with c2:
            sel_media = st.selectbox(
                "媒体 (media)", medias,
                index=medias.index(st.session_state.selected_media)
                if st.session_state.selected_media in medias else 0,
            )
            st.session_state.selected_media = sel_media

    # --- Column Mapping ---
    st.subheader("カラムマッピング")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        col_config["ton"] = st.selectbox(
            "ton (加熱時間)", all_cols,
            index=all_cols.index(col_config["ton"]) if col_config["ton"] in all_cols else 0,
        )
    with col2:
        col_config["vp"] = st.selectbox(
            "vp (速度)", all_cols,
            index=all_cols.index(col_config["vp"]) if col_config["vp"] in all_cols else 0,
        )
    with col3:
        col_config["Whm"] = st.selectbox(
            "Whm (熱エネルギー)", all_cols,
            index=all_cols.index(col_config["Whm"]) if col_config["Whm"] in all_cols else 0,
        )
    with col4:
        col_config["Tenv"] = st.selectbox(
            "Tenv (環境温度)", all_cols,
            index=all_cols.index(col_config["Tenv"]) if col_config["Tenv"] in all_cols else 0,
        )

    # --- Quality Columns: Db1, Dr1, Dr2 ---
    st.subheader("品質カラム設定 (3カラム)")
    qcol1, qcol2, qcol3 = st.columns(3)
    with qcol1:
        st.selectbox(
            "Db1 (ベタ1品質)",
            numeric_cols,
            key="quality_Db1_select",
            index=numeric_cols.index(col_config["quality_Db1"])
            if col_config["quality_Db1"] in numeric_cols else 0,
        )
        col_config["quality_Db1"] = st.session_state.quality_Db1_select
    with qcol2:
        st.selectbox(
            "Dr1 (ランク1品質)",
            numeric_cols,
            key="quality_Dr1_select",
            index=numeric_cols.index(col_config["quality_Dr1"])
            if col_config["quality_Dr1"] in numeric_cols else 0,
        )
        col_config["quality_Dr1"] = st.session_state.quality_Dr1_select
    with qcol3:
        st.selectbox(
            "Dr2 (ランク2品質)",
            numeric_cols,
            key="quality_Dr2_select",
            index=numeric_cols.index(col_config["quality_Dr2"])
            if col_config["quality_Dr2"] in numeric_cols else 0,
        )
        col_config["quality_Dr2"] = st.session_state.quality_Dr2_select

    # Quality multiplier
    st.number_input(
        "品質乗数 (桁合わせ用: Db1/Dr1 値 × N)",
        value=st.session_state.quality_multiplier,
        min_value=0.0001,
        format="%.4f",
        step=1.0,
        key="quality_multiplier_input",
        help="Db1/Dr1の値にこの倍率を掛けて桁を合わせます",
    )
    st.session_state.quality_multiplier = st.session_state.quality_multiplier_input

    # Unique key columns
    non_ton_cols = [c for c in all_cols if c != col_config["ton"]]
    default_unique = col_config.get("unique_keys", [])
    valid_default = [c for c in default_unique if c in non_ton_cols]

    st.multiselect(
        "ユニークキーカラム (ton以外)",
        non_ton_cols,
        default=valid_default,
        key="unique_keys_select",
    )
    col_config["unique_keys"] = st.session_state.unique_keys_select

    # --- Db1 Filter (足切り) ---
    st.subheader("Db1 足切り")
    st.caption("Db1がこの範囲外の行をデータから除外 (空欄=制限なし)")

    dtar_filter = st.session_state.get("dtar_filter", {"lower": None, "upper": None})
    fc1, fc2 = st.columns(2)
    with fc1:
        flo_str = st.text_input(
            "Db1 足切り下限",
            value=str(dtar_filter["lower"]) if dtar_filter.get("lower") is not None else "",
            key="dtar_filter_lower_input",
            placeholder="下限 (空欄=制限なし)",
        )
        dtar_filter["lower"] = float(flo_str) if flo_str.strip() else None
    with fc2:
        fhi_str = st.text_input(
            "Db1 足切り上限",
            value=str(dtar_filter["upper"]) if dtar_filter.get("upper") is not None else "",
            key="dtar_filter_upper_input",
            placeholder="上限 (空欄=制限なし)",
        )
        dtar_filter["upper"] = float(fhi_str) if fhi_str.strip() else None
    st.session_state.dtar_filter = dtar_filter

    # --- Parameter Fix Settings ---
    st.subheader("パラメータ固定設定")

    param_fix = st.session_state.param_fix
    param_names = ["Ca", "Cb", "Ttar1", "Ttar2", "a", "u", "Ch", "vmin"]

    cols_header = st.columns([1, 1.2, 1.2, 0.8, 0.8])
    with cols_header[0]:
        st.markdown("**パラメータ**")
    with cols_header[1]:
        st.markdown("**モード**")
    with cols_header[2]:
        st.markdown("**固定値**")
    with cols_header[3]:
        st.markdown("**下限**")
    with cols_header[4]:
        st.markdown("**上限**")

    MODE_OPTIONS = ["最適化", "固定"]
    MODE_MAP = {"最適化": "optimize", "固定": "fixed"}
    MODE_MAP_REV = {"optimize": "最適化", "fixed": "固定"}

    for pname in param_names:
        cols = st.columns([1, 1.2, 1.2, 0.8, 0.8])
        with cols[0]:
            st.text(pname)
        with cols[1]:
            current_label = MODE_MAP_REV.get(param_fix[pname]["mode"], "最適化")
            mode_label = st.selectbox(
                f"{pname} のモード",
                MODE_OPTIONS,
                index=MODE_OPTIONS.index(current_label),
                key=f"pfix_mode_{pname}",
                label_visibility="collapsed",
            )
            param_fix[pname]["mode"] = MODE_MAP[mode_label]
        with cols[2]:
            if param_fix[pname]["mode"] == "fixed":
                val = st.number_input(
                    f"{pname} の値",
                    value=param_fix[pname]["value"] or 0.0,
                    key=f"pfix_val_{pname}",
                    label_visibility="collapsed",
                    format="%.6f",
                )
                param_fix[pname]["value"] = val
            else:
                param_fix[pname]["value"] = None
                st.text("-")
        with cols[3]:
            lo = st.number_input(
                f"{pname} 下限",
                value=int(param_fix[pname].get("lower", 1)),
                min_value=1, step=1,
                key=f"pfix_lo_{pname}",
                label_visibility="collapsed",
            )
            param_fix[pname]["lower"] = lo
        with cols[4]:
            hi = st.number_input(
                f"{pname} 上限",
                value=int(param_fix[pname].get("upper", 1000)),
                min_value=1, step=1,
                key=f"pfix_hi_{pname}",
                label_visibility="collapsed",
            )
            param_fix[pname]["upper"] = hi

    st.session_state.col_config = col_config
    st.session_state.param_fix = param_fix

    # --- Confirm & Process ---
    st.divider()
    if st.button("確定して次へ進む", type="primary", use_container_width=True):
        _process_phase0(df, col_config)


def _process_phase0(df: pd.DataFrame, col_config: dict):
    """Filter data and identify unique datasets."""
    model_col = col_config.get("model", "model")
    media_col = col_config.get("media", "media")

    filtered = df.copy()

    # Filter by model/media
    if st.session_state.selected_model and model_col in filtered.columns:
        filtered = filtered[filtered[model_col] == st.session_state.selected_model]
    if st.session_state.selected_media and media_col in filtered.columns:
        filtered = filtered[filtered[media_col] == st.session_state.selected_media]

    # Filter ERROR == 0 if column exists
    if "ERROR" in filtered.columns:
        filtered = filtered[filtered["ERROR"] == 0]

    # Convert numeric columns
    for c in [col_config["ton"], col_config["vp"], col_config["Whm"], col_config["Tenv"]]:
        if c in filtered.columns:
            filtered[c] = pd.to_numeric(filtered[c], errors="coerce")

    # Convert quality columns
    for qcol in ["quality_Db1", "quality_Dr1", "quality_Dr2"]:
        cname = col_config.get(qcol)
        if cname and cname in filtered.columns:
            filtered[cname] = pd.to_numeric(filtered[cname], errors="coerce")

    # Drop rows with NaN in essential columns
    essential = [col_config["ton"], col_config["Whm"], col_config["Tenv"], col_config["vp"]]
    essential = [c for c in essential if c in filtered.columns]
    filtered = filtered.dropna(subset=essential)

    # --- Db1 filter (足切り) ---
    dtar_filter = st.session_state.get("dtar_filter", {})
    filter_lo = dtar_filter.get("lower")
    filter_hi = dtar_filter.get("upper")

    if filter_lo is not None or filter_hi is not None:
        db1_col = col_config["quality_Db1"]
        if db1_col and db1_col in filtered.columns:
            multiplier = st.session_state.quality_multiplier
            db1_vals = filtered[db1_col].values.astype(float) * multiplier

            n_before = len(filtered)
            mask = np.ones(len(filtered), dtype=bool)
            if filter_lo is not None:
                mask &= (db1_vals >= filter_lo) | np.isnan(db1_vals)
            if filter_hi is not None:
                mask &= (db1_vals <= filter_hi) | np.isnan(db1_vals)
            filtered = filtered[mask]
            n_removed = n_before - len(filtered)
            if n_removed > 0:
                st.info(f"Db1 足切り: {n_removed} 行を除外 (範囲外)")

    filtered = filtered.reset_index(drop=True)
    st.session_state.filtered_data = filtered

    # Build unique datasets
    unique_keys = col_config.get("unique_keys", [])
    unique_keys = [k for k in unique_keys if k in filtered.columns and k != col_config["ton"]]

    unique_datasets = {}
    if unique_keys:
        for name, group in filtered.groupby(unique_keys, sort=False):
            uid = format_unique_key(name, unique_keys)
            unique_datasets[uid] = group.reset_index(drop=True)
    else:
        unique_datasets["all"] = filtered.reset_index(drop=True)

    st.session_state.unique_datasets = unique_datasets
    st.session_state.phase_completed[0] = True

    st.success(f"フィルタ完了: {len(filtered)} 行, {len(unique_datasets)} ユニークデータセット")
    st.session_state.current_phase = 0.5
    st.rerun()
