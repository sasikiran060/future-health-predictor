import streamlit as st

from dashboard import interoperability_page, population_page, research_page, status_page
from simulations import simulation_page

st.set_page_config(page_title="Future Health Predictor 2.0", layout="wide")
st.title("Future Health Predictor 2.0")
st.caption("Educational and research use only. The app cannot assess symptoms or guide medical care.")

pages = {
    "Population health": population_page,
    "Pipeline status": status_page,
    "Model evaluation": research_page,
    "Educational simulations": simulation_page,
    "FHIR sandbox": interoperability_page,
}
page = st.sidebar.radio("Navigation", list(pages))
pages[page]()
