"""openarm_drawer.cmesh (Phase 14): the OpenArm cell's links (openarm_cell.cmesh) plus the
drawer task's cabinet, its two drawers (with their handles) and the two markers, for the
viewers and cameras (forge/env/tasks/openarm_drawer.h names the bodies: cabinet, drawer1,
drawer2, marker_blue, marker_red).

The cabinet and drawers come from the CAD model's STL parts (Onshape "Part Studio 1",
meters), all triangles kept: Part 1 the cabinet, Part 4 / Part 5 the top drawer and its
handle, Part 2 / Part 3 the bottom drawer and its handle. CAD frame -> the cabinet's body
frame (x 0 at the front face, back at +0.17; y 0 at the middle; z 0 on the table):
x = y_cad + 0.0144, y = -(x_cad + 0.073), z = z_cad (a turn about z, no mirror). The
drawers' body frames are the cabinet's at opening 0. A marker: a cylinder 18 mm thick,
the body 95 mm (white or black), the cap 40 mm, 19 mm thick (blue or red), long side its x.
LOD 1 (camera images): the cabinet and drawers as their bounding boxes per part, the
markers with 8 sides.

The scene (p15n: Kartik Rana's real setup, from his recordings' camera frames): the cell's
table and its frame are left out (his robot stands at an office table, not in the OpenArm
cell); kept: the robot's body pillar. His table: white, 1 cm dark edge at the front, the
front at x = 0.273 (forge OpenArmDrawerTask::kTableFront), 3 cm thick; p15q: its back edge at
x = 0.94 and its right edge at y = -0.445 (both fitted in his head frames: straight lines on
the table once the ZED lens is taken out), the left edge past his head camera's view (y 1.0).
Colours as his: the cabinet black, the drawer fronts dark gray, the handles green; the target
marker black with a black cap and a red ring where the cap starts; the other silver with a
blue cap; the gripper fingers white (their pads stay black).

  conda activate crucible-tools
  python tools/drawer_to_cmesh.py --stl_dir ~/Downloads/drawer_stl \
      --out assets/robots/openarm/openarm_drawer.cmesh
"""
import argparse
import os
import struct
import zlib

import numpy as np

from cmesh import write_cmesh

HERE = os.path.dirname(os.path.abspath(__file__))
CELL = os.path.join(HERE, "..", "assets", "robots", "openarm", "openarm_cell.cmesh")

CABINET = (0.08, 0.08, 0.09)  # black (p15n: as Kartik's; before light gray)
FRONT = (0.22, 0.23, 0.24)    # the drawer fronts: dark gray
HANDLE = (0.15, 0.70, 0.30)   # their handles: green
# marker: body, ring (where the cap starts, 4 mm; None: none), cap
MARKER = {"marker_blue": ((0.80, 0.82, 0.84), None, (0.10, 0.20, 0.65)),     # silver, blue cap
          "marker_red": ((0.06, 0.06, 0.07), (0.80, 0.12, 0.12), (0.06, 0.06, 0.07))}  # black, red ring, black cap
TABLE_FRONT = 0.273           # forge OpenArmDrawerTask::kTableFront
TABLE_BACK, TABLE_RIGHT, TABLE_LEFT = 0.94, -0.445, 1.0  # p15q: his table's other edges (x, y, y)
TABLE = (0.92, 0.92, 0.91)
TABLE_EDGE = (0.15, 0.15, 0.16)
PILLAR = (63, 63, 63)         # the cell link's robot body pillar (its colour in openarm_cell.cmesh)
# the fingers: white plastic, black pads (as the real v2 gripper; openarm_cell.cmesh has the body
# mid gray (127) and its trim light gray (165); the pads (62) stay)
FINGER_FROM, FINGER_TO = ((127, 127, 127), (165, 165, 165)), (235, 235, 233)


def read_stl(path):
    b = open(path, "rb").read()
    if b[:5] == b"solid" and b"facet" in b[:400]:
        raise SystemExit(f"{path}: ASCII STL, export it as binary")
    n = struct.unpack("<I", b[80:84])[0]
    a = np.frombuffer(b[84:84 + n * 50], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return a["v"].astype(np.float64).copy()


def to_cabinet(tri):
    out = np.empty_like(tri)
    out[..., 0] = tri[..., 1] + 0.0144
    out[..., 1] = -(tri[..., 0] + 0.073)
    out[..., 2] = tri[..., 2]
    return out


def read_cmesh(path):
    """flux/robot_mesh.h -> names, per LOD, per link (triangles, colors)."""
    raw = open(path, "rb").read()
    if raw[:8] != b"CRUMESH2":
        raise SystemExit(f"{path}: not a CRUMESH2 file")
    d = zlib.decompress(raw[12:])
    o = 0

    def u32():
        nonlocal o
        v = struct.unpack_from("<I", d, o)[0]
        o += 4
        return v

    names = []
    for _ in range(u32()):
        n = u32()
        names.append(d[o:o + n].decode())
        o += n
    vdt = np.dtype([("p", "<3f4"), ("n", "<3f4"), ("c", "u1", 4), ("l", "<u4")])
    lods = []
    for _ in range(u32()):
        nv, ni = u32(), u32()
        v = np.frombuffer(d, vdt, nv, o)
        o += nv * vdt.itemsize
        idx = np.frombuffer(d, "<u4", ni, o).reshape(-1, 3)
        o += ni * 4
        per = []
        for li in range(len(names)):
            t = idx[v["l"][idx[:, 0]] == li]
            per.append((v["p"][t].astype(np.float64), v["c"][t[:, 0], :3].astype(np.uint8)))
        lods.append(per)
    return names, lods


def box_tris(lo, hi):
    c = np.array([[lo[0] if i & 1 == 0 else hi[0], lo[1] if i & 2 == 0 else hi[1], lo[2] if i & 4 == 0 else hi[2]]
                  for i in range(8)])
    quads = [(0, 2, 6, 4), (1, 5, 7, 3), (0, 4, 5, 1), (2, 3, 7, 6), (0, 1, 3, 2), (4, 6, 7, 5)]
    return np.array([[c[a], c[b], c[cc]] for q in quads for a, b, cc in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))])


def cylinder(x0, x1, r, sides):
    """Along x from x0 to x1, closed ends, outward winding."""
    t = np.linspace(0.0, 2.0 * np.pi, sides + 1)[:-1]
    ring = np.stack([np.zeros(sides), r * np.cos(t), r * np.sin(t)], 1)
    a, b = ring + [x0, 0, 0], ring + [x1, 0, 0]
    tris = []
    for i in range(sides):
        j = (i + 1) % sides
        tris += [[a[i], a[j], b[j]], [a[i], b[j], b[i]]]
        tris += [[[x0, 0, 0], a[j], a[i]], [[x1, 0, 0], b[i], b[j]]]
    return np.array(tris)


def colored(tri, rgb):
    return tri, np.tile(np.round(np.array(rgb) * 255).astype(np.uint8), (len(tri), 1))


def join(*parts):
    parts = [p for p in parts if len(p[0])]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stl_dir", required=True, help="folder with 'Part Studio 1 - Part 1..5.stl'")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cell", default=CELL)
    a = ap.parse_args()

    part = {k: to_cabinet(read_stl(os.path.join(a.stl_dir, f"Part Studio 1 - Part {k}.stl"))) for k in range(1, 6)}
    names, cell = read_cmesh(a.cell)

    def lod1_box(tri, rgb):  # one bounding box per part
        return colored(box_tris(tri.reshape(-1, 3).min(0), tri.reshape(-1, 3).max(0)), rgb)

    links = {
        "cabinet": (colored(part[1], CABINET), lod1_box(part[1], CABINET)),
        "drawer1": (join(colored(part[4], FRONT), colored(part[5], HANDLE)),
                    join(lod1_box(part[4], FRONT), lod1_box(part[5], HANDLE))),
        "drawer2": (join(colored(part[2], FRONT), colored(part[3], HANDLE)),
                    join(lod1_box(part[2], FRONT), lod1_box(part[3], HANDLE))),
    }
    for name, (body, ring, cap) in MARKER.items():
        lod = []
        for sides in (24, 8):
            c0 = 0.0275 + (0.004 if ring else 0.0)
            parts = [colored(cylinder(-0.0675, 0.0275, 0.009, sides), body)]
            if ring:
                parts.append(colored(cylinder(0.0275, c0, 0.0096, sides), ring))
            parts.append(colored(cylinder(c0, 0.0675, 0.0095, sides), cap))
            lod.append(join(*parts))
        links[name] = tuple(lod)

    # the scene (p15n): the cell link keeps only the robot's body pillar; Kartik's table
    table = join(colored(box_tris(np.array([TABLE_FRONT + 0.01, TABLE_RIGHT, -0.03]),
                                  np.array([TABLE_BACK, TABLE_LEFT, 0.0])), TABLE),
                 colored(box_tris(np.array([TABLE_FRONT, TABLE_RIGHT, -0.03]),
                                  np.array([TABLE_FRONT + 0.01, TABLE_LEFT, 0.0])), TABLE_EDGE))
    ci = list(names).index("openarm_cell")
    cell_lods = []
    for lod in (0, 1):
        tri, col = cell[lod][ci]
        keep = (col == np.array(PILLAR, dtype=col.dtype)).all(1)
        if not keep.any():
            raise SystemExit(f"{a.cell}: no body pillar (colour {PILLAR}) in the cell link")
        cell_lods.append(join((tri[keep], col[keep]), table))
    cell[0][ci], cell[1][ci] = cell_lods[0], cell_lods[1]
    for i, n in enumerate(names):  # the fingers' grays -> white (p15n)
        if n.endswith("_finger"):
            for lod in (0, 1):
                tri, col = cell[lod][i]
                col = col.copy()
                for c in FINGER_FROM:
                    col[(col == np.array(c, dtype=col.dtype)).all(1)] = FINGER_TO
                cell[lod][i] = (tri, col)

    all_names = list(names) + list(links)
    per_link = [[cell[0][i], cell[1][i]] for i in range(len(names))]
    per_link += [[links[n][0], links[n][1]] for n in links]
    write_cmesh(a.out, all_names, per_link)
    n0 = sum(len(p[0][0]) for p in per_link)
    print(f"{a.out}: {len(all_names)} links ({', '.join(links)} added), LOD 0 {n0} triangles")
    for k, t in part.items():
        p = t.reshape(-1, 3)
        print(f"  Part {k}: x {p[:, 0].min():.4f}..{p[:, 0].max():.4f} y {p[:, 1].min():.4f}..{p[:, 1].max():.4f}"
              f" z {p[:, 2].min():.4f}..{p[:, 2].max():.4f}")


if __name__ == "__main__":
    main()
