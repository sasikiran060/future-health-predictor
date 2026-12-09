# Future Health · Explore the Human Within

A standalone cinematic documentary and CSC 533 research lab, based on academic commit `8aef821ec5427015d58daba76671327aa85b6f83`.

## Launch locally

From the repository root with Node 24 and npm:

```bash
npm --prefix cinematic ci
npm --prefix cinematic run dev -- --host 127.0.0.1
```

Open the address printed by Vite. In a separate terminal with the academic application's Python requirements installed, run `streamlit run app.py` to use the live research lab link. The static laboratory does not require Streamlit.

```bash
npm --prefix cinematic test
npm --prefix cinematic run build
python3 -m http.server 18415 --bind 127.0.0.1 --directory cinematic/dist
```

From another terminal, in an environment with Playwright installed, run `python -m playwright install chromium` and `CINEMATIC_EVIDENCE=cinematic/evidence python cinematic/tests/browser.py`. The Playwright script exercises desktop, tablet, narrow mobile and disabled WebGL. It writes screenshots, a browser recording and measured values to the requested evidence directory.
Run `CINEMATIC_EVIDENCE=cinematic/evidence python cinematic/tests/measure.py` for an unrecorded desktop benchmark and a short mobile recording.

## Architecture

React renders the documentary sections and semantic controls. Vite splits the initial UI, Three.js renderer, anatomy and research modules. A sticky React Three Fiber stage changes composition at section boundaries. Orbit controls handle direct rotation, buttons and keyboard shortcuts provide accessible camera movement, and the introductory camera adds bounded pointer parallax. Reduced-motion mode keeps camera changes immediate and pauses the physiology. The canvas is removed when the academic lab is active.

A phase integrator advances the cardiac mesh at exactly `60 / BPM` seconds per cycle and the lungs at `60 / respiratory rate`. Changing either rate changes the cycle speed without resetting the phase. 3D landmarks project to editable screen-space annotations. The arterial cutaway uses one instanced mesh for red cell silhouettes, a shader-driven pressure wave and fewer instances on touch-sized screens. Pressure and rates are fictional educational controls. Cholesterol and chest pain are worksheet inputs and do not drive diagnostic conclusions.

The build copies the baseline’s aggregate evidence, plots, notebooks, and report into the static output. The lab verifies that the study and warehouse files share the same cohort hash. OLAP results, model metrics, association thresholds, cluster views, and outlier counts use the original outputs. The conventional Streamlit app, model binaries, raw research inputs and pipelines stay in the academic application.

## Assets and limitations

BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International. The reused asset is the existing normalized, simplified and Meshopt-compressed BodyParts3D 4.0 GLB. Its [manifest](../anatomy_frontend/public/models/manifest.json) records source terms, triangle counts and source hashes. [Official license](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html).

The atlas is one adult anatomy reconstruction. Some grouped surfaces are coarse, transparent layers can reveal overlaps, and the six focus areas provide gross morphology. The outflow paths, arterial cutaway, blood cells and mesh displacement are procedural educational illustrations. They are unsuitable for anatomical measurement, computational fluid dynamics or patient-specific prediction. Z-Anatomy and the Human Reference Atlas were considered. Their alternative geometry would require registration and resolution of per-asset licensing or model coverage. Reusing the licensed registered asset kept the organs in context and the model download near 0.53 MiB. No texture assets or generated images were added to the geometry.

## Deployment options

Publish `cinematic/dist` to a static host or serve it from an existing web server. Build with `VITE_STREAMLIT_URL=https://<your-research-app>/ npm --prefix cinematic run build` to set the hosted research destination. With no setting, the desktop development link points to `http://localhost:8501/`. Static output includes the public aggregate files and allows notebook downloads. There is no API, identity system, paid dependency, or required hosting provider.

The links in the original brief were unavailable to the browsing tool, so composition followed the written specification. The walkthrough and verification evidence are local. The application and verified academic baseline are preserved on their existing branches.
