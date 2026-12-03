# Anatomy studio

The Streamlit app serves a locally built React component using Streamlit’s supported iframe component API. React Three Fiber drives Three.js, loads the mesh with GLTFLoader and the meshopt decoder, and renders only while the scene changes. A user can drag, scroll, select and isolate an organ, or use the organ and camera buttons. Arrow keys rotate the focused stage, plus and minus zoom, and Home resets. Reduced-motion mode uses immediate camera transitions. A text-based organ list and the standard worksheet controls remain available when WebGL is unavailable.

The cardiovascular component sends only fictional worksheet inputs to Python on Apply. Python accepts integral values within the worksheet’s existing ranges and an allowed chest-pain category. The ECG is a drawn teaching waveform, and the same schematic chest drawing provides orientation on every card. There is no pain-location-to-angina mapping and no physiology model.

## Asset attribution

**BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International.**

- [Official BodyParts3D download](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/download.html)
- [Official database license](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html)
- [CC BY 4.0 legal terms](https://creativecommons.org/licenses/by/4.0/)

The source was the official BodyParts3D 4.0 PART-OF mesh ZIP and PART-OF definition table. The asset groups skin, skeleton, brain, heart, lungs, liver, kidneys and pancreas using the table’s FMA identifiers. Meshes were combined by group, simplified, reoriented, uniformly scaled, and converted to glTF. The browser supplies colors and lighting. The packaged manifest lists upstream SHA-256 values, sources, groups and pre-compression triangle counts. The GLB is meshopt-compressed. The model represents one reference anatomy and selected organs. It is unsuitable for clinical anatomy interpretation or surgical planning.

## Build and verify

Use Python 3.11 and Node.js 24 for development. From the repo, run `cd anatomy_frontend && npm ci && npm run build`. The checked-in `dist/` files are served directly. Community Cloud does not need Node.js or an external CDN. The model is lazy-loaded with the WebGL scene. The optional conversion tool in `ops/build_anatomy.py` uses trimesh and fast-simplification, followed by glTF Transform’s `meshopt` command. It runs only when refreshing the anatomy release.

Start Streamlit locally, then run `python tests/browser_anatomy.py` with Playwright Chromium installed. The test writes desktop screenshots for the landing page and all six modules, responsive fallback evidence, and a measured first-render time to `browser-evidence/`. GitHub Actions archives the files. Synthetic inputs only.
