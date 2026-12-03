FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd --create-home --uid 10001 dashboard
COPY app.py dashboard.py fhir_sandbox.py health_data.py reports.py research.py simulations.py ./
RUN mkdir health_snapshots research_output && chown dashboard:dashboard health_snapshots research_output
USER dashboard
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address", "0.0.0.0"]
