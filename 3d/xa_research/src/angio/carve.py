"""Independent two-view visual hull, no smoothing or component selection.

The kernel and CPU evaluate the same float64 arithmetic in the same order.
One byte per candidate voxel is transferred in bounded slabs. The packed
occupancy then permits an exactly sized output allocation. Camera coordinates
are zero-based pixel centres; ties are rounded upwards.
"""
import ctypes as ct
import os
from time import perf_counter

import numpy as np

_SIDE = 400
_CHUNK = 1 << 20
_CPU_CHUNK = 1 << 17
_MAX_OUTPUT_BYTES = 96 << 20


def _projection(view):
    """Emit straight-line PTX for one independent hard-mask inclusion test."""
    parts = []
    for row in range(3):
        offset = 8 * (view*12 + row*4)
        for col in range(4):
            parts.append(f"ld.global.f64 %d{10+col}, [%rd1+{offset+8*col}];")
        parts += [
            "mul.rn.f64 %d14, %d10, %d1;",
            "mul.rn.f64 %d15, %d11, %d2;",
            "mul.rn.f64 %d16, %d12, %d3;",
            "add.rn.f64 %d14, %d14, %d15;",
            "add.rn.f64 %d14, %d14, %d16;",
            f"add.rn.f64 %d{4+row}, %d14, %d13;"
        ]
    parts += [
        "setp.le.f64 %p0, %d6, 0d0000000000000000;",
        "@%p0 bra DONE;",
        "div.rn.f64 %d4, %d4, %d6;",
        "div.rn.f64 %d5, %d5, %d6;",
        "add.rn.f64 %d4, %d4, 0d3FE0000000000000;",
        "add.rn.f64 %d5, %d5, 0d3FE0000000000000;",
        "cvt.rmi.s32.f64 %r13, %d4;",
        "cvt.rmi.s32.f64 %r14, %d5;",
        # Unsigned comparison also rejects all negative integers.
        "setp.ge.u32 %p0, %r13, %r8;",
        "@%p0 bra DONE;",
        "setp.ge.u32 %p0, %r14, %r9;",
        "@%p0 bra DONE;",
        "mad.lo.u32 %r15, %r14, %r8, %r13;",
        "cvt.u64.u32 %rd6, %r15;",
        f"add.u64 %rd6, %rd{2+view}, %rd6;",
        "ld.global.u8 %r16, [%rd6];",
        "setp.eq.u32 %p0, %r16, 0;",
        "@%p0 bra DONE;"
    ]
    return "\n".join(parts)


_PTX = ("""
.version 6.4
.target sm_60
.address_size 64
.visible .entry carve(
    .param .u64 cameras, .param .u64 maskA, .param .u64 maskB,
    .param .u64 output, .param .u32 offset, .param .u32 count,
    .param .u32 side, .param .u32 width, .param .u32 height,
    .param .f64 pitch
) {
    .reg .pred %p<2>;
    .reg .b32 %r<20>;
    .reg .b64 %rd<10>;
    .reg .f64 %d<18>;

    ld.param.u64 %rd1, [cameras];
    ld.param.u64 %rd2, [maskA];
    ld.param.u64 %rd3, [maskB];
    ld.param.u64 %rd4, [output];
    ld.param.u32 %r4, [offset];
    ld.param.u32 %r5, [count];
    ld.param.u32 %r6, [side];
    ld.param.u32 %r8, [width];
    ld.param.u32 %r9, [height];
    ld.param.f64 %d0, [pitch];
    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mad.lo.u32 %r3, %r1, %r2, %r0;
    setp.ge.u32 %p0, %r3, %r5;
    @%p0 bra EXIT;
    cvt.u64.u32 %rd5, %r3;
    add.u64 %rd5, %rd4, %rd5;
    mov.u32 %r17, 0;
    add.u32 %r7, %r4, %r3;
    rem.u32 %r10, %r7, %r6;
    div.u32 %r7, %r7, %r6;
    rem.u32 %r11, %r7, %r6;
    div.u32 %r12, %r7, %r6;
    cvt.rn.f64.u32 %d1, %r10;
    cvt.rn.f64.u32 %d2, %r11;
    cvt.rn.f64.u32 %d3, %r12;
    add.rn.f64 %d1, %d1, 0d3FE0000000000000;
    add.rn.f64 %d2, %d2, 0d3FE0000000000000;
    add.rn.f64 %d3, %d3, 0d3FE0000000000000;
    mul.rn.f64 %d1, %d1, %d0;
    mul.rn.f64 %d2, %d2, %d0;
    mul.rn.f64 %d3, %d3, %d0;
    add.rn.f64 %d1, %d1, 0dC04E000000000000;
    add.rn.f64 %d2, %d2, 0dC04E000000000000;
    add.rn.f64 %d3, %d3, 0dC04E000000000000;
""" + _projection(0) + "\n" + _projection(1) + """
    mov.u32 %r17, 1;
DONE:
    st.global.u8 [%rd5], %r17;
EXIT:
    ret;
}
""").encode("ascii")


class _Cuda:
    """Minimal CUDA Driver API binding. Owns and releases a separate context."""

    def __init__(self):
        if os.name == "nt":
            self.lib = ct.WinDLL("nvcuda.dll", winmode=0x800)
        else:
            self.lib = ct.CDLL("libcuda.so.1")
        self.ctx = ct.c_void_p()
        self.module = ct.c_void_p()
        self.alloc = []
        self.mem = 0

    def call(self, name, *args):
        rc = getattr(self.lib, name)(*args)
        if rc:
            desc = ct.c_char_p()
            self.lib.cuGetErrorString(rc, ct.byref(desc))
            raise RuntimeError(f"{name} {rc} {desc.value!r}")

    def setup(self):
        self.call("cuInit", 0)
        device = ct.c_int()
        self.call("cuDeviceGet", ct.byref(device), 0)
        name = ct.create_string_buffer(128)
        self.call("cuDeviceGetName", name, len(name), device)
        self.name = name.value.decode("ascii", "replace")
        self.call("cuCtxCreate_v2", ct.byref(self.ctx), 0, device)
        log = ct.create_string_buffer(4096)
        options = (ct.c_int * 2)(5, 6)
        values = (ct.c_void_p * 2)(ct.addressof(log), len(log))
        try:
            self.call("cuModuleLoadDataEx", ct.byref(self.module),
                      ct.c_char_p(_PTX), 2, options, values)
        except RuntimeError as err:
            raise RuntimeError(str(err) + " " + log.value.decode("ascii", "replace")) from err
        self.kernel = ct.c_void_p()
        self.call("cuModuleGetFunction", ct.byref(self.kernel), self.module, b"carve")

    def buffer(self, data, upload=True):
        dev = ct.c_uint64()
        self.call("cuMemAlloc_v2", ct.byref(dev), ct.c_size_t(data.nbytes))
        self.alloc.append(dev)
        self.mem += data.nbytes
        if upload:
            self.call("cuMemcpyHtoD_v2", dev, ct.c_void_p(data.ctypes.data), ct.c_size_t(data.nbytes))
        return dev

    def launch(self, inputs, host, offset, count, n, w, h):
        values = [*inputs, ct.c_uint(offset), ct.c_uint(count), ct.c_uint(n),
                  ct.c_uint(w), ct.c_uint(h), ct.c_double(120. / n)]
        params = (ct.c_void_p * len(values))(*(ct.addressof(x) for x in values))
        self.call("cuLaunchKernel", self.kernel, (count+255)//256, 1, 1, 256, 1, 1,
                  0, None, params, None)
        self.call("cuCtxSynchronize")
        self.call("cuMemcpyDtoH_v2", ct.c_void_p(host.ctypes.data), inputs[3], ct.c_size_t(count))

    def close(self):
        if self.ctx:
            for dev in self.alloc:
                self.lib.cuMemFree_v2(dev)
            if self.module:
                self.lib.cuModuleUnload(self.module)
            self.lib.cuCtxDestroy_v2(self.ctx)


def _coords(idxs, n):
    return [((idxs // (n**k)) % n + .5) * (120./n) - 60. for k in range(3)]


def _cpu(Ps, masks, idxs, n):
    x, y, z = _coords(idxs, n)
    h, w = masks[0].shape
    hits = np.ones(len(x), bool)
    for P, mask in zip(Ps, masks):
        u, v, d = (row[0]*x + row[1]*y + row[2]*z + row[3] for row in P)
        hits &= d > 0
        d[d <= 0] = 1.
        u = np.floor(u/d+.5)
        v = np.floor(v/d+.5)
        hits &= (u >= 0) & (v >= 0) & (u < w) & (v < h)
        idx = np.flatnonzero(hits)
        hits[idx] &= mask[v[idx].astype(int), u[idx].astype(int)] != 0
    return hits


def _run_cuda(Ps, masks, n, packed, stats):
    cuda = _Cuda()
    checked = 0
    count = 0
    try:
        cuda.setup()
        h, w = masks[0].shape
        host = np.empty(min(_CHUNK, n**3), dtype=np.uint8)
        inputs = [cuda.buffer(Ps), cuda.buffer(masks[0]), cuda.buffer(masks[1]),
                  cuda.buffer(host, upload=False)]
        for offset in range(0, n**3, _CHUNK):
            size = min(_CHUNK, n**3-offset)
            cuda.launch(inputs, host, offset, size, n, w, h)
            part = host[:size]
            hits = int(np.count_nonzero(part))
            count += hits
            if n**3 <= 65536:
                test = np.arange(size)
            else:
                test = np.arange(0, size, 509)
                if hits:
                    occupied = np.flatnonzero(part)
                    test = np.union1d(test, occupied[::max(1, hits//256)])
            exact = _cpu(Ps, masks, test+offset, n)
            checked += len(test)
            if not np.array_equal(part[test], exact):
                raise RuntimeError("CUDA/CPU disagreement")
            packed[offset//8:(offset+size+7)//8] = np.packbits(part)
        stats.update(backend="cuda_ptx", gpu=cuda.name, gpu_buffers_bytes=cuda.mem,
                     cpu_checked_voxels=checked, mismatches=0)
        return count
    finally:
        cuda.close()


def _run_cpu(Ps, masks, n, packed):
    count = 0
    for offset in range(0, n**3, _CPU_CHUNK):
        end = min(offset+_CPU_CHUNK, n**3)
        part = _cpu(Ps, masks, np.arange(offset, end), n)
        packed[offset//8:(end+7)//8] = np.packbits(part)
        count += int(np.count_nonzero(part))
    return count


def carve(views, masks, *, side=_SIDE, backend="auto"):
    """Return world XYZ of occupied voxel centres, pitch in mm and a JSON summary.

    'auto' retries on CPU if CUDA is unavailable or validation fails. 'cuda'
    explicitly requires the GPU, useful for an audit. No largest-component cut.
    """
    t0 = perf_counter()
    if len(views) != 2 or len(masks) != 2 or backend not in ("cpu", "cuda", "auto"):
        raise ValueError("Expected two views, two masks and backend auto/cpu/cuda")
    if side != int(side) or not 1 <= side <= _SIDE:
        raise ValueError("side must be an integer in [1,400]")
    n = int(side)
    Ps = np.ascontiguousarray([v["P"] for v in views], np.float64)
    if Ps.shape != (2, 3, 4) or not np.isfinite(Ps).all():
        raise ValueError("Invalid cameras")
    masks = [np.ascontiguousarray(m, np.uint8) for m in masks]
    for v, m in zip(views, masks):
        if m.shape != masks[0].shape or m.shape != (v["height"], v["width"]):
            raise ValueError("Mask shape does not match detector")
    if masks[0].size > 2048**2:
        raise ValueError("Mask exceeds buffer budget")
    pitch = 120./n
    packed = np.empty((n**3+7)//8, dtype=np.uint8)
    stats = dict(backend="cpu", gpu=None, gpu_buffers_bytes=0, cpu_checked_voxels=0,
                 grid_xyz=[n]*3, bbox_mm=[[-60.]*3, [60.]*3], origin_center_mm=[-60.+pitch*.5]*3,
                 pitch_mm=pitch, total_voxels=n**3, dtype="float64", largest_component=False,
                 occupancy_bytes=packed.nbytes, kernel="intersection", pixel_rule="floor(uv+0.5)")
    count = None
    if backend != "cpu":
        try:
            count = _run_cuda(Ps, masks, n, packed, stats)
        except (RuntimeError, OSError, AttributeError) as err:
            if backend == "cuda":
                raise
            stats["fallback_reason"] = str(err)
    if count is None:
        count = _run_cpu(Ps, masks, n, packed)
    if count * 24 > _MAX_OUTPUT_BYTES:
        raise MemoryError("Visual hull exceeds the 96 MiB XYZ budget; request a smaller side")
    xyz = np.empty((count, 3), dtype=np.float64)
    k = 0
    for offset in range(0, n**3, _CPU_CHUNK):
        end = min(offset+_CPU_CHUNK, n**3)
        bits = np.unpackbits(packed[offset//8:(end+7)//8], count=end-offset)
        idx = np.flatnonzero(bits) + offset
        if len(idx):
            for axis, value in enumerate(_coords(idx, n)):
                xyz[k:k+len(idx), axis] = value
            k += len(idx)
    if k != count:
        raise RuntimeError("Packed volume count mismatch")
    stats.update(occupied_voxels=count, output_bytes=xyz.nbytes,
                 host_buffers_bound_bytes=xyz.nbytes+packed.nbytes+sum(m.nbytes for m in masks)
                 + Ps.nbytes + 32*1024**2, elapsed_s=perf_counter()-t0)
    return xyz, pitch, stats
