# Pillow dependency review

Baseline: development commit `0f33682d3bedfae387ab0b23a62e3fa465dbbaf3` and [Actions run 47221221864](https://github.com/sasikiran060/future-health-predictor/actions/runs/47221221864). The dependency audit flagged 42 advisories for Pillow 12.3.0 and listed 13.0.0 as the fix for each. The report included 19 PYSEC entries, 22 CVE entries and [GHSA-78g4-xqwv-q3g8](https://github.com/python-pillow/Pillow/security/advisories/GHSA-78g4-xqwv-q3g8). These are audit entries, so the count can include advisories that describe related defects. The baseline PostgreSQL, public-data, Docker and secret-scan steps passed.

## Supported remediation

Streamlit 1.65.0 caps Pillow below 13. Official PyPI metadata for Streamlit 1.68.0 declares Python 3.11 or later and `pillow>=9.2.0,<14`. Pillow 13.0.0 also requires Python 3.11 or later. fpdf2 2.8.9 accepts Pillow 13. The project already targets Python 3.11 in Docker and CI. Older local Python interpreters filter out the patched versions in index results. The new requirements pin the patched pair and the audit evaluates the complete resolved application dependency graph. [Streamlit 1.68.0 metadata](https://pypi.org/pypi/streamlit/1.68.0/json) · [Pillow 13.0.0 metadata](https://pypi.org/pypi/pillow/13.0.0/json) · [Pillow 13 security release notes](https://pillow.readthedocs.io/en/stable/releasenotes/13.0.0.html#security)

## Application reachability

| Pillow surface | Observed project call path |
| --- | --- |
| File decoding, including JPEG 2000, EPS/Ghostscript and other legacy formats | Forms accept fixed selections and numbers. Population and research views render typed tables and charts from local JSON. FHIR reads a fixed local set of fictional JSON resources. None of these paths hands an uploaded or externally fetched image to Pillow. |
| Encoding, conversion, ICC/metadata, image buffers and libraries called by format plugins | The project renders charts through Streamlit/Altair and emits text PDFs with fpdf2. It does not request image transcoding, ICC transforms or Arrow image export. |
| Existing PDF parsing and append | Worksheets create a fresh document in memory with built-in Helvetica. They do not supply existing PDFs, image attachments or arbitrary fonts. |
| Framework and dependency image APIs | Streamlit and fpdf2 carry image APIs that can call Pillow. Application tests instrument `PIL.Image.open` and `PIL.Image.Image.save` while navigating the pages, submitting all six forms and generating their worksheets. This establishes coverage of exercised paths. Future image inputs, exports or plugins require a new reachability review. |

Reachability evidence informs the review. The supported upgrade addresses the advisories without audit exceptions.
