"""Entry point: `streamlit run app/streamlit_app.py`."""
import sys
from pathlib import Path

# Ensures `import src...` / `import app...` resolve regardless of the
# working directory streamlit was launched from.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

st.set_page_config(page_title="Freudz", page_icon="🧠", layout="wide")

pages = [
    st.Page("pages/dashboard.py", title="Dashboard", default=True),
    st.Page("pages/tuning.py", title="Run Algorithm"),
    st.Page("pages/analyze.py", title="Le divan (analyser un avis)"),
]
st.navigation(pages).run()
