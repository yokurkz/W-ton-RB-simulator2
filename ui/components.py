"""Shared UI components for simulator2."""

import json

import numpy as np
import pandas as pd
import streamlit as st


def format_unique_key(name, unique_keys: list[str]) -> str:
    """Format groupby key as 'col1:val1, col2:val2, ...'."""
    if isinstance(name, tuple):
        return ", ".join(f"{k}:{v}" for k, v in zip(unique_keys, name))
    if unique_keys:
        return f"{unique_keys[0]}:{name}"
    return str(name)


def init_session_state():
    """Initialize all session state keys with defaults."""
    defaults = {
        "raw_data": None,
        "filtered_data": None,
        "cleansed_data": None,
        "unique_datasets": None,
        "col_config": {
            "model": "model",
            "media": "media",
            "mecha": "mecha",
            "vp": "vp",
            "ton": "ton",
            "Whm": "Whm",
            "Tenv": "Tenv",
            "quality_Db1": None,
            "quality_Dr1": None,
            "quality_Dr2": None,
            "unique_keys": [],
        },
        "quality_multiplier": 1.0,
        "param_fix": {
            "Ca": {"mode": "optimize", "value": None, "lower": 1, "upper": 100},
            "Cb": {"mode": "optimize", "value": None, "lower": 1, "upper": 10},
            "Ttar1": {"mode": "optimize", "value": None, "lower": 1, "upper": 300},
            "Ttar2": {"mode": "optimize", "value": None, "lower": 1, "upper": 300},
            "a": {"mode": "optimize", "value": None, "lower": 1, "upper": 100},
            "u": {"mode": "optimize", "value": None, "lower": 1, "upper": 10},
            "Ch": {"mode": "optimize", "value": None, "lower": 1, "upper": 1000000},
            "vmin": {"mode": "optimize", "value": None, "lower": 63, "upper": 1000},
        },
        "phase1_result": None,
        "analysis_result": None,
        "current_phase": 0,
        "phase_completed": {0: False, 0.5: False, 1: False, 2: False},
        "selected_model": None,
        "selected_media": None,
        "vp_fixed_value": None,
        "outlier_k": 3.0,
        "manual_exclusions": set(),
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def render_sidebar():
    """Render sidebar with navigation and progress."""
    with st.sidebar:
        st.title("シミュレーター2")

        # CSV Upload
        uploaded = st.file_uploader("CSVアップロード", type=["csv"])
        if uploaded is not None and st.session_state.raw_data is None:
            df = pd.read_csv(uploaded, na_values=["#N/A", "#VALUE!", "#DIV/0!"])
            st.session_state.raw_data = df
            st.rerun()

        st.divider()

        # Navigation
        st.subheader("ナビゲーション")
        phases = [
            ("Phase 0: データ準備", 0),
            ("Phase 0.5: 外れ値クレンジング", 0.5),
            ("Phase 1: Dual-Ttar パラメータ同定", 1),
            ("Phase 2: Drtar + Dr2分析", 2),
        ]
        for label, phase_num in phases:
            completed = st.session_state.phase_completed.get(phase_num, False)
            icon = "+" if completed else "-"
            if st.button(f"[{icon}] {label}", key=f"nav_{phase_num}", use_container_width=True):
                st.session_state.current_phase = phase_num
                st.rerun()

        st.divider()

        # Active parameters
        st.subheader("現在のパラメータ値")
        _show_active_params()

        st.divider()

        # Export/Import
        st.subheader("プロジェクト保存/読込")
        if st.button("JSONエクスポート", use_container_width=True):
            _export_project()
        import_file = st.file_uploader("JSONインポート", type=["json"], key="import_json")
        if import_file is not None:
            _import_project(import_file)


def _show_active_params():
    """Display current parameter values in sidebar."""
    p1 = st.session_state.phase1_result

    params = {}
    if p1:
        for k in ["Ca", "Cb", "Ttar1", "Ttar2", "a"]:
            if k in p1:
                params[k] = p1[k]
        if "u_typ" in p1:
            params["u(TYP)"] = p1["u_typ"]
        if "u_tsubure" in p1:
            params["u(ツブレ)"] = p1["u_tsubure"]
        if "u_kasure" in p1:
            params["u(カスレ)"] = p1["u_kasure"]
        for k in ["Ch", "vmin"]:
            if k in p1:
                params[k] = p1[k]

    if params:
        for k, v in params.items():
            st.text(f"{k}: {v:.6f}")
    else:
        st.text("未同定")


def _export_project():
    """Export session state to JSON."""
    export = {}
    for key in ["col_config", "param_fix",
                 "selected_model", "selected_media", "vp_fixed_value", "outlier_k"]:
        val = st.session_state.get(key)
        if val is not None:
            export[key] = val

    val = st.session_state.get("phase1_result")
    if val is not None:
        clean = {k: v for k, v in val.items()
                 if not isinstance(v, (np.ndarray, dict)) or isinstance(v, dict) and all(
                     not isinstance(vv, np.ndarray) for vv in v.values()
                 )}
        # Remove ndarray-containing dicts
        clean = {k: v for k, v in clean.items()
                 if k not in ("D1_per_mecha", "D2_per_mecha", "Dr_calc_per_mecha",
                              "Db1_per_mecha", "Dr1_per_mecha")}
        export["phase1_result"] = clean

    json_str = json.dumps(export, indent=2, ensure_ascii=False, default=str)
    st.download_button("ダウンロード", json_str, "project_sim2.json", "application/json")


def _import_project(file):
    """Import session state from JSON."""
    try:
        data = json.load(file)
        for key, val in data.items():
            if key in st.session_state:
                st.session_state[key] = val
        st.success("プロジェクトを読み込みました")
        st.rerun()
    except Exception as e:
        st.error(f"インポート失敗: {e}")
