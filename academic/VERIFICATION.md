# Verification record · December 8, 2026

| Check | Result |
| --- | --- |
| Baseline Python | 18 discovered with a local HTTP socket failure and PostgreSQL skipped in the restricted sandbox. |
| Python and PostgreSQL | 20 passed after enabling local sockets and starting a temporary PostgreSQL instance. |
| Academic run | Cleaned 303 records, generated aggregate JSON, classification CSV, and four figures. |
| Spark and Hive | Spark 3.5.2 with the embedded Hive catalog wrote three managed tables and evaluated all eight SQL queries. No standalone Hive server was used. |
| Pattern correctness | Small known-count fixture passed. Spark FP-Growth and Apriori returned the same 87 itemset counts. |
| Notebooks | Seven module notebooks and the consolidated notebook executed in fresh kernels. Saved outputs are included. |
| Vite | Production build passed. |
| Python dependency audit | `pip-audit -r requirements.txt` reported no known vulnerabilities. |
| Frontend dependency audit | `npm audit --audit-level=low` reported zero vulnerabilities. |
| Secrets | Gitleaks reported no leaks in the existing Git history or academic directory. |
| Docker | Compose build attempted. Access to the Docker socket was denied. |
| Playwright | Desktop organ selection, camera, worksheet, editable labels, pressure control, expanded view and academic navigation passed. WebGL and fallback passed at 390 and 768 pixels. Chromium 159.0.8154.6 reported model readiness at 5.01 seconds on the local run. |
| Streamlit | Local HTTP health endpoint responded and AppTest rendered all seven academic modules. |

Screenshots from the same browser run show the [academic page](screenshots/academic.png), [desktop illustrations](screenshots/anatomy-illustrations.png), [mobile WebGL](screenshots/webgl-390.png), and [mobile fallback](screenshots/fallback-390.png). [Browser measurements](screenshots/measurements.json).
