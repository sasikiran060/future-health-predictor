FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd --create-home --uid 10001 dashboard
COPY app.py academic_dashboard.py anatomy_component.py dashboard.py dashboard_data.py public_data_bundle.py fhir_sandbox.py health_data.py reports.py research.py simulations.py ./
COPY .streamlit/ ./.streamlit/
COPY anatomy_frontend/dist/ ./anatomy_frontend/dist/
COPY public_data/ ./public_data/
COPY academic/__init__.py academic/study.py ./academic/
COPY academic/results/ ./academic/results/
USER dashboard
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address", "0.0.0.0"]
