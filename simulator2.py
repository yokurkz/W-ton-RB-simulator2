"""Simulator 2 - Dual-Ttar Parameter Model Simulator."""

import logging
import sys
from pathlib import Path

import streamlit as st

# Add current dir to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ui.components import init_session_state, render_sidebar
from ui import phase0, phase05, phase1, phase2

logging.basicConfig(level=logging.INFO)

st.set_page_config(
    page_title="シミュレーター2",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main():
    init_session_state()
    render_sidebar()

    phase = st.session_state.current_phase

    if phase == 0:
        phase0.render()
    elif phase == 0.5:
        phase05.render()
    elif phase == 1:
        phase1.render()
    elif phase == 2:
        phase2.render()
    else:
        phase0.render()


if __name__ == "__main__":
    main()
