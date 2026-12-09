# Future Health cinematic implementation

Baseline `8aef821ec5427015d58daba76671327aa85b6f83`. Development branch `future-health-cinematic`.

| Milestone | Implementation | Verification |
| --- | --- | --- |
| Isolation | Standalone Vite site in `cinematic/` | Branch and academic regression checks |
| Introduction and anatomy | BodyParts3D, full-viewport chapters, orbit and layers | Desktop and mobile browser checks |
| Heart, circulation and respiration | Rate-driven meshes, schematic flow and instanced vessel | Unit and browser timing checks |
| Research lab | Static verified aggregates plus notebooks and Streamlit | Data parity and interactive charts |
| Evidence and publishing | Screenshots, recording, audits and branch verification | See cinematic documentation |

The site reuses the verified anatomy GLB and academic outputs through its build script. New tracked files live under `cinematic/` plus this tracker. Generated builds, screenshots, videos and local environment files are excluded from the publication payload.

See the [launch, architecture and attribution guide](cinematic/README.md) and the [verification record](cinematic/VERIFICATION.md).


## Anatomy refinement

| Milestone | Output |
| --- | --- |
| Mesh integrity and LOD | Registered, compressed overview and six detail plates. Per-structure normals, counts and digests are recorded in the [asset guide](cinematic/ANATOMY.md). |
| Full-frame scene | Shared atlas projection, phase-driven ECG/deformation, editable projected labels, and vessel interior/cutaway. |
| Academic preservation | Changes are isolated to the cinematic project and this tracker. |
| Verification | [Cinematic checks and measurements](cinematic/VERIFICATION.md). |
