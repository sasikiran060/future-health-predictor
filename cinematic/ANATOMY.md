# Anatomical plates

BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International. [Source downloads](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/download.html) · [Official license](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html)

The previous grouping used broad PART-OF terms and simplified each concatenated organ as one mesh. In this archive the lung group includes airways and pulmonary vessels. It does not provide continuous outer surfaces. The heart group includes valves, vessels, and chamber walls under one triangle budget. The aggregate rendering also treated multiple structures as one material and made overlapping context transparent, producing prominent internal outlines. The source pieces use a common coordinate system.

The new converter selects the chamber walls, coronary arteries and proximal aorta separately. It selects the cerebral cortices and cerebellum, liver segments, paired renal surfaces, and pancreatic parenchyma. It welds coincident vertices, removes degenerate and duplicate faces, repairs winding and normals, and allocates detail per part before combining meshes. The transform retains registration against the original skin measurements. The cardiovascular exterior is a smoothed continuity envelope derived from the registered chamber-wall extents. The original detailed wall sections are selectable in the same scene. The envelope does not preserve every surface sulcus or chamber boundary. The two smooth lung envelopes are schematic reconstructions from the extents of registered pulmonary anatomy, with the original tracheobronchial branches drawn separately. They do not describe patient lobar morphology.

The [manifest](assets/anatomy/manifest.json) lists selected terms, source digests, mesh topology and compressed output hashes. Open structures and inter-part seams can remain in the source. The liver is segmented, the brain plate is cortical and cerebellar surface anatomy, and distal vessels are simplified. The artery interior, ECG, cardiac deformation, chest-region callout and physiology control values are educational illustrations.

## Rebuilding the plates

Install Python packages `trimesh`, `numpy`, `scipy`, `networkx`, and `fast-simplification` in an isolated environment and install the glTF Transform CLI. Download the corresponding BodyParts3D 4.0 PART-OF archive and term mapping from the official source, then run:

```bash
python cinematic/scripts/build_anatomy.py partof_BP3D_4.0_obj_99.zip partof_element_parts.txt cinematic/assets/anatomy
```

Regular frontend builds consume the committed GLBs and require neither the source archive nor the Python converter.
