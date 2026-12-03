"""Derive browser anatomy meshes from the official BodyParts3D 4.0 PART-OF archive."""

import argparse
import hashlib
import io
import json
import re
from pathlib import Path
from zipfile import ZipFile

import fast_simplification
import numpy as np
import trimesh

GROUPS = {
    "Skin": (("FMA7163",), 4500),
    "Skeleton": (("FMA23881",), 5800),
    "Heart": (("FMA7088",), 3100),
    "Brain": (("FMA50801",), 4600),
    "Lungs": (("FMA7309", "FMA7310"), 4500),
    "Liver": (("FMA7197",), 2500),
    "Kidney": (("FMA7204", "FMA7205"), 2100),
    "Diabetes": (("FMA7198",), 2000),
}
SOURCE = "https://dbarchive.biosciencedbc.jp/en/bodyparts3d/download.html"
LICENSE = "https://creativecommons.org/licenses/by/4.0/"


def mesh_groups(archive_path, mapping_path):
    mapping = {}
    for line in mapping_path.read_text(encoding="utf-8-sig").splitlines()[1:]:
        term, _, part = line.split("\t")[:3]
        mapping.setdefault(term, set()).add(part)
    with ZipFile(archive_path) as archive:
        names = {}
        for path in archive.namelist():
            entry = re.search(r"(FJ\d+M?)\.obj$", path)
            if entry:
                names[entry[1]] = path
        for label, (terms, limit) in GROUPS.items():
            identifiers = sorted(set.union(*(mapping[term] for term in terms)))
            parts = []
            for part in identifiers:
                geometry = trimesh.load(io.BytesIO(archive.read(names[part])),
                                        file_type="obj", force="mesh", process=False)
                if len(geometry.faces):
                    parts.append(trimesh.Trimesh(geometry.vertices, geometry.faces, process=False))
            mesh = trimesh.util.concatenate(parts)
            if len(mesh.faces) > limit:
                points, faces = fast_simplification.simplify(
                    mesh.vertices.copy(), mesh.faces.copy(), target_count=limit,
                )
                mesh = trimesh.Trimesh(points, faces, process=False)
            yield label, terms, identifiers, mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("mapping", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    scene = trimesh.Scene()
    manifest = {"source": SOURCE, "license": LICENSE, "groups": {},
                "archive_sha256": hashlib.sha256(args.archive.read_bytes()).hexdigest(),
                "mapping_sha256": hashlib.sha256(args.mapping.read_bytes()).hexdigest()}
    for label, terms, identifiers, mesh in mesh_groups(args.archive, args.mapping):
        if label == "Skin":
            center = mesh.bounds.mean(axis=0)
            scale = 1.65 / mesh.extents[2]
        vertices = (mesh.vertices - center) * scale
        mesh.vertices = vertices[:, [0, 2, 1]] * [1, 1, -1]
        scene.add_geometry(mesh, geom_name=label, node_name=label)
        manifest["groups"][label] = {"terms": terms, "parts": len(identifiers), "triangles": len(mesh.faces)}
    args.output.write_bytes(trimesh.exchange.gltf.export_glb(scene, include_normals=True))
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
