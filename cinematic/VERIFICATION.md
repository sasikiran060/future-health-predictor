# Cinematic verification

| Check | Result |
| --- | --- |
| Academic regression | 20 Python tests passed against the preserved application, including a temporary PostgreSQL integration instance. |
| Release data and asset parity | Both primary research JSON files and the compressed anatomical GLB matched their academic baseline files byte for byte. |
| Frontend unit tests | Three cases passed for cycle duration, rate changes, pause behavior and association-rule thresholds. |
| Build | Vite production build passed. |
| Browser | Chromium exercised actual rendered geometry, organ selection, camera controls, layer visibility, editable anatomy labels, rate updates, the seven academic modules, reduced motion and disabled WebGL. Responsive checks used 390 and 768 pixel viewports. A separate touch walkthrough exercised organ selection and respiratory-rate editing on the narrow mobile view. |
| Security | npm audit reported zero known vulnerabilities. Gitleaks found no secrets in the publication payload. |
| Visual review | The desktop and mobile introductions, heart and arterial close-ups were viewed. The final design softened contextual organs, repositioned the motion control, framed the arterial cutaway with more space, and adapted canvas resolution on slow frames. |

The test scripts save real screenshots, recording clips and measurements to `cinematic/evidence/` in the workspace. The desktop benchmark measures the JavaScript heap of the page rather than total process or GPU memory. It uses headless Chromium with SwiftShader. GPU-accelerated laptop performance was outside the measurement environment.

The recorded desktop release run reached rendered geometry in 1.56 seconds. The artery sample reported 19.3 FPS, 36,376 rendered triangles and approximately 17.1 MB of page JavaScript heap in that run. These are local software-renderer measurements, and capture overhead can affect the frame rate.

## Anatomy refinement checks

Five frontend assertions passed, including Meshopt plate integrity, asset hashes and preservation of separate cardiac and respiratory structures. The 20-test academic suite passed with temporary PostgreSQL. The rebuilt research aggregates matched the baseline byte for byte. The production build passed, npm audit found no known vulnerabilities, and the intro, heart, and research views had no automated axe-core violations under the WCAG 2.0/2.1 A and AA rule tags. Automated scans cover a subset of accessibility requirements.

Before-and-after screenshots and browser recordings are saved locally under `cinematic/evidence/`. The refinement benchmark is software-rendered Chromium. It provides no evidence of the requested hardware performance targets.
