"""Numerical smoke tests using only synthetic shapes and in-memory inputs."""
import io
from zipfile import ZipFile

from core import FOLDS, K, carve2, cv, np, rot
from register import warp
from cohort import axes
from angio import geometry


def test_masks():
    m = np.zeros((96, 96), np.uint8)
    m[16:80, 48] = 1
    _, raw = cv.imencode('.png', m)
    stream = io.BytesIO()
    with ZipFile(stream, 'w') as archive:
        archive.writestr('example/X/masks/frame_0000.png', raw.tobytes())
    with ZipFile(stream) as archive:
        assert rot.frames(archive, 'example', 'X') == [0]
        assert np.array_equal(rot.mask(archive, 'example', 'X', 0), m)
    ref = rot.reference(m.astype(bool))
    for dx, dice, f1 in [(0, 1, 1), (1, 0, 1), (3, 0, 0)]:
        predicted = warp(m, [dx, 0])
        result = rot.compare(ref, predicted, rot.axis(predicted))
        assert result['dice'] == dice and result['axis_f1'] == f1
        assert rot.aggregate([result])['p95'] == dx


def test_carving():
    # Two orthogonal parallel projections sharing the vertical coordinate.
    P = np.array([[1., 0, 0, 3], [0, 1., 0, 3], [0, 0, 0, 1.]])
    Q = P.copy()
    Q[0, :3] = [0, 0, 1]
    a = np.zeros((7, 7), bool)
    b = a.copy()
    a[2:5, 1:3] = True
    b[3:5, 4:6] = True
    ids, stats = carve2(dict(x=P, z=Q), dict(x=a, z=b), np.zeros(3), side=7, pitch=1.)
    expected = [x+7*y+49*z for z in [4,5] for y in [3,4] for x in [1,2]]
    assert ids.tolist() == expected
    assert stats['cpu_checked_voxels'] == 7**3


def test_geometry():
    cams = []
    for angle in (-.38, .43):
        c, s = np.cos(angle), np.sin(angle)
        K = np.array([[190., 0, 95.5], [0, 190., 95.5], [0, 0, 1.]])
        cams.append(K @ np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 185.]]))
    t = np.linspace(-1, 1, 121)
    xyz = np.column_stack((17*np.sin(4*t), 63*t, 5*np.sin(3*t)))
    paths = [geometry.project(cam, xyz) for cam in cams]
    recovered = geometry.triangulate(cams, paths)[0]
    assert np.max(np.abs(xyz-recovered)) < 1.e-9
    masks = []
    for uv in paths:
        field = np.zeros((192, 192), np.uint8)
        cv.polylines(field, [np.rint(uv).astype(np.int32)], False, 1, 5)
        masks.append(field > 0)
    pieces = axes.solve(*masks, *cams)
    assert pieces and sum(len(q['xyz']) for q in pieces) > 20
    for q in pieces:
        for cam, field in zip(cams, masks):
            x, y = np.rint(geometry.project(cam, q['xyz'])).astype(int).T
            assert field[y, x].all()


def run():
    assert len(set(map(K, FOLDS))) == 16
    assert sum(bool(q['held']) for q in FOLDS) == 15
    assert FOLDS[-1]['held'] is None
    test_masks()
    test_carving()
    test_geometry()
    print('Synthetic mask, metric, CPU carving and axis tests passed.')


if __name__ == '__main__':
    run()
