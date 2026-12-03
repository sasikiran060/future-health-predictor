import math
from pathlib import Path

import streamlit as st
from streamlit.components.v1 import declare_component

DIST = Path(__file__).resolve().parent / "anatomy_frontend" / "dist"
MODULES = ("Heart", "Brain", "Lungs", "Liver", "Kidney", "Diabetes")
CHEST_OPTIONS = ("Asymptomatic", "Typical Angina", "Atypical Angina", "Non-Anginal")
VITALS = {"bp": (80, 200, 120), "hr": (40, 200, 75), "chol": (100, 400, 210)}
_component = declare_component("anatomy_studio", path=str(DIST)) if (DIST / "index.html").is_file() else None


def _navigate(key):
    event = st.session_state.get(key)
    if isinstance(event, dict) and event.get("module") in MODULES:
        st.session_state["navigation"] = "Educational simulations"
        st.session_state["health_module"] = event["module"]


def anatomy_view(module=None):
    if _component is None:
        st.info("Use the sidebar to select an educational module. The 3D build is unavailable.")
        return
    key = f"atlas-{module or 'overview'}"
    _component(mode="studio", module_name=module, key=key, on_change=lambda: _navigate(key))


def validated_vitals(event):
    if not isinstance(event, dict) or event.get("cp") not in CHEST_OPTIONS:
        return None
    valid = {"cp": event["cp"]}
    for name, (low, high, _) in VITALS.items():
        value = event.get(name)
        if type(value) not in (int, float) or not low <= value <= high or not math.isfinite(value):
            return None
        if int(value) != value:
            return None
        valid[name] = int(value)
    return valid


def _apply_vitals():
    values = validated_vitals(st.session_state.get("cardiac-controls"))
    if values is not None:
        for name, value in values.items():
            st.session_state[f"worksheet_{name}"] = value


def heart_controls():
    if _component is None:
        return
    values = {
        name: st.session_state.get(f"worksheet_{name}", limits[2]) for name, limits in VITALS.items()
    }
    values["cp"] = st.session_state.get("worksheet_cp", CHEST_OPTIONS[0])
    _component(mode="vitals", values=values, key="cardiac-controls", on_change=_apply_vitals)
