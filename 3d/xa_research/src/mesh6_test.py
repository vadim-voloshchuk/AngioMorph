"""Synthetic GLB/PLY regression. Run python -B src/mesh6_test.py without -O."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import mesh6 as m


def test_mesh6():
    if not __debug__:
        raise RuntimeError("Enable assertions for exporter tests")
    # Octahedron with a known projected diamond and a periodic anisotropic motion.
    v = np.array([[2,0,0],[0,1,0],[-2,0,0],[0,-1,0],[0,0,1.5],[0,0,-1.5]], float)
    f = np.array([[i,(i+1)%4,4] for i in range(4)] +
                 [[(i+1)%4,i,5] for i in range(4)], dtype="<u4")
    t = np.arange(12) * np.pi/6
    dx = np.stack([.09*np.cos(t), .08*np.sin(t), .06*np.cos(2*t)], 1)[:,None,:] * v
    disp, amp, margin = m.safe(v, f, dx)
    assert amp == 1 and margin > .7
    # A half-turn of a flat triangle preserves both endpoint normals yet
    # collapses the face halfway through linear interpolation.
    tri = np.array([[0,0,0],[1,0,0],[0,1,0]], float)
    _, reduced, low = m.safe(tri, np.array([[0,1,2]]), np.stack([tri*0, -2*tri]))
    assert reduced == .25 and np.isclose(low, .25)

    P = np.array([[8,0,0,32.2],[0,8,0,32.2],[0,0,0,1.]])
    Q = P[:,[0,2,1,3]]
    j, y, x = np.ogrid[:12,:64,:64]
    a = (x >= 24) | (j < 6)
    b = (x >= 40) | ((x >= 24) == (j < 6))
    src = {}
    for k, masks in enumerate((a,b)):
        src["sel"+str(k)] = np.arange(12)
        src["drift"+str(k)] = np.zeros((12,2))
        src["mask"+str(k)] = np.broadcast_to(masks, (12,64,64))
    sup = m.support(v, disp, [P,Q], src)
    np.testing.assert_array_equal(sup, [[12,6,0,6,6,6],[12,12,6,12,12,12],[12,6,6,6,6,6]])
    rgb = np.array([[42,215,191],[255,200,100],[200,94,108]], "u1")[[0,1,2,1,1,1]]
    with TemporaryDirectory() as tmp:
        glb, ply = Path(tmp)/"test.glb", Path(tmp)/"test.ply"
        color = m.glb(glb, v, f, disp, sup)
        m.ply(ply, v, f, color)
        rest, faces, motion = m.reload_glb(glb)
        np.testing.assert_array_equal(faces, f)
        np.testing.assert_allclose(rest, v, atol=2e-7)
        np.testing.assert_allclose(motion, dx, atol=2e-7)
        for frame, expected in zip([rest, *(rest+motion)], [v, *(v+dx)], strict=True):
            diamond = np.abs(x[0]-32.2)/(8*expected[0,0]) + np.abs(y[0]-32.2)/(8*expected[1,1])
            assert np.array_equal(m.render_mesh(frame, faces, P, 64), diamond <= 1)

        header, data = ply.read_bytes().split(b"end_header\n", 1)
        assert b"element vertex 6\n" in header and b"element face 8\n" in header
        points = np.frombuffer(data, dtype=[("v","<f4",3),("rgb","u1",3)], count=6)
        indices = np.frombuffer(data, dtype=[("n","u1"),("f","<i4",3)], offset=points.nbytes)
        assert np.all(indices["n"] == 3) and np.array_equal(indices["f"], f)
        assert np.array_equal(points["v"], v) and np.array_equal(points["rgb"], rgb)

        raw = glb.read_bytes()
        n = int.from_bytes(raw[12:16], "little")
        g = json.loads(raw[20:20+n])
        assert g["asset"]["extras"]["calibrated_mm"] is False
        prim = g["meshes"][0]["primitives"][0]
        anim = g["animations"][0]
        assert anim["channels"] == [{"sampler":0, "target":{"node":0, "path":"weights"}}]
        sampler = anim["samplers"][0]
        assert sampler["interpolation"] == "LINEAR" and len(prim["targets"]) == 12

        def offset(i):
            acc = g["accessors"][i]
            return 28+n + g["bufferViews"][acc["bufferView"]]["byteOffset"]
        i = prim["attributes"]["COLOR_0"]
        c = g["accessors"][i]
        assert c["type"] == "VEC4" and c["componentType"] == 5121 and c["normalized"]
        rgba = np.frombuffer(raw, "u1", 24, offset(i)).reshape(6,4)
        assert np.array_equal(rgba[:,:3], rgb) and np.all(rgba[:,3] == 255)
        stamps = np.frombuffer(raw, "<f4", 13, offset(sampler["input"]))
        weights = np.frombuffer(raw, "<f4", 156, offset(sampler["output"])).reshape(13,12)
        np.testing.assert_allclose(stamps, np.arange(13)/6)
        np.testing.assert_array_equal(weights, np.eye(12)[np.arange(13)%12])
        for pos in (offset(i)+3, offset(sampler["output"])+3, 8):
            broken = bytearray(raw)
            broken[pos] ^= 1
            glb.write_bytes(broken)
            try:
                m.reload_glb(glb)
            except AssertionError:
                continue
            raise AssertionError("Corruption went undetected")


if __name__ == "__main__":
    test_mesh6()
    print("OK: GLB, PLY, silhouette, colors, 12 phases, loop, collapse guard, 3 corruptions")
