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
