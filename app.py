import streamlit as st

from academic_dashboard import academic_page
from anatomy_component import anatomy_view
from dashboard import interoperability_page, population_page, research_page, status_page
from simulations import simulation_page

st.set_page_config(page_title="Future Health Predictor 2.0", layout="wide")
st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: radial-gradient(ellipse at 56% 0%, #142b41 0%, #081523 46%); }
[data-testid="stSidebar"] { border-right: 1px solid #243b50; }
[data-testid="stMetric"] { border: 1px solid #294359; border-radius: 14px; padding: 14px; background: #152b3dbb; }
[data-testid="stForm"] { background: #10223699; border-color: #294359; border-radius: 14px; }
[data-testid="stDataFrame"] { border: 1px solid #294359; border-radius: 12px; }
[data-testid="stMainBlockContainer"] { max-width: 1310px; padding-top: 3.2rem; }
h1 { letter-spacing: -.05em; }
@media (max-width: 600px) { [data-testid="stMainBlockContainer"] {padding-top: 3.2rem;} }
</style>
""", unsafe_allow_html=True)
st.title("Future Health Predictor 2.0")
st.caption("Educational and research use only. The app cannot assess symptoms or guide medical care.")

pages = {
    "Population health": population_page,
    "Pipeline status": status_page,
    "Model evaluation": research_page,
    "CSC 533 data mining": academic_page,
    "Educational simulations": simulation_page,
    "FHIR sandbox": interoperability_page,
}
page = st.sidebar.radio("Navigation", list(pages), key="navigation")
if page == "Population health":
    st.subheader("Human anatomy studio")
    anatomy_view()
    st.divider()
pages[page]()
