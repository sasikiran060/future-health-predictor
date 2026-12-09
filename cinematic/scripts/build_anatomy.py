"""Build registered, per-substructure plates from BodyParts3D 4.0 PART-OF."""
import argparse
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import fast_simplification
import numpy as np
import trimesh

PLATES = {
    "Heart": {"Heart": ("9457 9531 9533 9556", 20000),
              "Coronary": ("50039 50040", 10000), "Aorta": ("3736 3768", 5500)},
    "Lungs": {"Lungs": ("7309 7310", 4800), "Bronchi": ("7393", 13000)},
    "Brain": {"Brain": ("242180 242182 67944", 25000)},
    "Liver": {"Liver": ("13365 15739 15741 15742 15743 15744 15745 15746", 22000)},
    "Kidney": {"Kidney": ("7204 7205", 13000)},
    "Diabetes": {"Diabetes": ("63120", 10000)},
}
OVERVIEW = {"Skin": 12500, "Heart": 4600, "Coronary": 1100, "Aorta": 1000,
            "Lungs": 2500, "Bronchi": 1800, "Brain": 5500, "Liver": 5600,
            "Kidney": 3200, "Diabetes": 2100}


def clean(mesh):
    mesh.merge_vertices(merge_norm=True, merge_tex=True)
    mesh.update_faces(mesh.nondegenerate_faces() & mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(mesh, multibody=True)
    return mesh


def simplify(mesh, budget):
    if len(mesh.faces) <= budget:
        return mesh.copy()
    vertices, faces = fast_simplification.simplify(
        mesh.vertices.copy(), mesh.faces.copy(), target_count=budget)
    return clean(trimesh.Trimesh(vertices, faces, process=False))


def envelope(parts):
    hull = trimesh.convex.convex_hull(trimesh.util.concatenate(parts).vertices)
    for _ in range(2):
        hull = hull.subdivide()
    return trimesh.smoothing.filter_taubin(hull, iterations=16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("mapping", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--compressor", default="gltf-transform")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    terms = defaultdict(set)
    for row in args.mapping.read_text(encoding="utf-8-sig").splitlines()[1:]:
        term, _, part = row.split("\t")[:3]
        terms[term.removeprefix("FMA")].add(part)

    manifest = {
        "source": "https://dbarchive.biosciencedbc.jp/en/bodyparts3d/download.html",
        "license": "https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html",
        "archive_sha256": hashlib.sha256(args.archive.read_bytes()).hexdigest(),
        "mapping_sha256": hashlib.sha256(args.mapping.read_bytes()).hexdigest(),
        "plates": {},
    }
    with ZipFile(args.archive) as archive, TemporaryDirectory() as scratch:
        names = {Path(name).stem: name for name in archive.namelist() if name.endswith(".obj")}

        def load(term):
            return [clean(trimesh.load(io.BytesIO(archive.read(names[part])), file_type="obj",
                                       force="mesh", process=False)) for part in sorted(terms[term])]

        skin, = load("7163")
        center = skin.bounds.mean(axis=0)
        scale = 1.65 / skin.extents[2]

        def export(name, meshes):
            scene = trimesh.Scene()
            stats = {}
            for key, mesh in meshes.items():
                mesh = mesh.copy()
                xyz = (mesh.vertices - center) * scale
                mesh.vertices = xyz[:, [0, 2, 1]] * [1, 1, -1]
                scene.add_geometry(mesh, node_name=key, geom_name=key)
                stats[key] = {"triangles": len(mesh.faces), "watertight": bool(mesh.is_watertight)}
            raw = Path(scratch) / f"{name}.glb"
            raw.write_bytes(trimesh.exchange.gltf.export_glb(scene, include_normals=True))
            result = args.output / raw.name
            subprocess.run([args.compressor, "meshopt", str(raw), str(result), "--level", "medium"], check=True)
            manifest["plates"][name] = {"meshes": stats, "bytes": result.stat().st_size,
                                        "sha256": hashlib.sha256(result.read_bytes()).hexdigest()}

        overview = {"Skin": simplify(skin, OVERVIEW["Skin"]),
                    "Skeleton": simplify(trimesh.util.concatenate(load("23881")), 9500)}
        for name, structures in PLATES.items():
            detail = {}
            for key, (selection, budget) in structures.items():
                if key == "Lungs":
                    # PART-OF supplies branching anatomy rather than closed lobe surfaces.
                    # The smoothed registered envelopes are educational silhouettes.
                    parts = []
                    for term in selection.split():
                        parts.append(envelope(load(term)))
                else:
                    ids = set.union(*(terms[term] for term in selection.split()))
                    parts = [clean(trimesh.load(io.BytesIO(archive.read(names[part])), file_type="obj",
                                                force="mesh", process=False)) for part in sorted(ids)]
                # Allocate per part so small surfaces and branches survive independently.
                total = sum(len(part.faces) for part in parts)
                mesh = trimesh.util.concatenate([
                    simplify(part, max(48, round(budget * len(part.faces) / total))) for part in parts
                ])
                if key == "Heart":
                    # Segmented wall volumes do not make a closed external shell.
                    # Keep the source sections and generate an optional continuity surface.
                    detail["Chambers"] = mesh
                    mesh = simplify(envelope(parts), budget)
                detail[key] = mesh
                overview[key] = simplify(mesh, OVERVIEW[key])
            export(name.lower(), detail)
        export("atlas", overview)
    manifest["terms"] = PLATES
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
