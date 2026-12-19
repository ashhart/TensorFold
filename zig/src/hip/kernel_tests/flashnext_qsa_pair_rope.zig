//! Flash Next gfx12 sparse_pair with in-register Q RMS-norm + RoPE against qk_rope_q16 then sparse_pair, bit for bit.
const std = @import("std");
const qsa = @import("../launches/flashnext_qsa.zig");
const qsa_launch = @import("../launches/flashnext_qsa.zig");
const rig = @import("rig.zig");
const fx = @import("flashnext.zig");
const Rig = rig.Rig;
const gpa = rig.gpa;
const ptr = fx.ptr;

test "qsa sparse_pair fused Q norm + RoPE equals qk_rope_q16 then sparse_pair bitwise (u16 ids, open tails)" {
    const t = try Rig.open(1 << 23);
    defer t.close();
    if (!qsa_launch.qsaPrefillEligible(&t.on, t.kind(), 16, 2, 256, 4, 128, 512)) return error.SkipZigTest;
    var rng: rig.Rng = .{ .state = 0x4A61 };
    const heads = 16;
    const kv_heads = 2;
    const dims = 256;
    const cap = 2048;
    const top = 96;
    const rows = 37;
    const stride = (top + 1) / 2 + 4;
    const theta: f32 = 1.0e7;
    const eps: f32 = 1.0e-6;
    const scale: f32 = 1.0 / 16.0;

    const hk = try fx.acts(t, &rng, kv_heads * cap * dims, 1.0);
    defer gpa.free(hk);
    const hv = try fx.acts(t, &rng, kv_heads * cap * dims, 1.0);
    defer gpa.free(hv);
    const hqg = try fx.acts(t, &rng, rows * heads * 2 * dims, 2.0);
    defer gpa.free(hqg);
    const hw = try gpa.alloc(f32, dims);
    defer gpa.free(hw);
    for (hw) |*w| w.* = 0.5 + rng.unit() * 0.5;

    var hpos: [rows]i32 = undefined;
    var count: [rows]i32 = undefined;
    var sparse: [rows]i32 = undefined;
    const ids = try gpa.alloc(i32, rows * stride);
    defer gpa.free(ids);
    @memset(ids, 0);
    for (0..rows) |r| {
        hpos[r] = @intCast(1200 + r * 13);
        sparse[r] = if (r % 11 == 5) 0 else 1;
        const nb: usize = top - (r % 7) * 9;
        const tail: usize = r % 4;
        count[r] = @intCast(nb * 4 + tail);
        const row16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(ids[r * stride ..][0..stride]));
        for (0..nb) |b| row16[b] = @intCast(b * 5 + (r * 7 + b * b) % 5);
        for (0..tail) |j| ids[r * stride + (top + 1) / 2 + j] = @intCast(cap - 4 + j);
    }

    var dk = try t.upload(hk);
    defer dk.free();
    var dv = try t.upload(hv);
    defer dv.free();
    var dqg = try t.upload(hqg);
    defer dqg.free();
    var dw = try t.upload(hw);
    defer dw.free();
    var dpos = try t.upload(&hpos);
    defer dpos.free();
    var di = try t.upload(ids);
    defer di.free();
    var dc = try t.upload(&count);
    defer dc.free();
    var ds = try t.upload(&sparse);
    defer ds.free();
    var dq16 = try t.alloc(rows * heads * dims * 2);
    defer dq16.free();

    const st = t.stream.handle;
    try qsa_launch.qkRopeQ16(&t.on, ptr(?*const anyopaque, dqg), t.kind(), heads * 2 * dims, 2 * dims, ptr(?[*]const f32, dw), eps, rows, heads, dims, theta, ptr(?[*]const i32, dpos), ptr(?*anyopaque, dq16), 0, st);

    for ([_]bool{ false, true }) |gated| for ([_]c_int{ 0, 1 }) |phase| {
        const out_bytes: usize = rows * heads * dims * @as(usize, if (gated) 2 else 4);
        var want = try t.alloc(out_bytes);
        defer want.free();
        var got = try t.alloc(out_bytes);
        defer got.free();
        var pa: qsa_launch.SparsePairArgs = .{
            .q16 = ptr(?*const anyopaque, dq16),
            .k = ptr(?*const anyopaque, dk),
            .v = ptr(?*const anyopaque, dv),
            .cache_kind = t.kind(),
            .ids = ptr(?[*]const i32, di),
            .id_stride = stride,
            .count = ptr(?[*]const i32, dc),
            .sparse = ptr(?[*]const i32, ds),
            .qg = if (gated) ptr(?*const anyopaque, dqg) else null,
            .suh = null,
            .out = ptr(?*anyopaque, want),
            .rows = rows,
            .heads = heads,
            .kv_heads = kv_heads,
            .dims = dims,
            .cap = cap,
            .scale = scale,
            .top = top,
            .row_phase = phase,
            .compact = .u16,
        };
        try qsa_launch.sparsePairWmma12(&t.on, pa, st);
        pa.q16 = ptr(?*const anyopaque, dqg);
        pa.out = ptr(?*anyopaque, got);
        pa.q_norm = ptr(?[*]const f32, dw);
        pa.eps = eps;
        pa.theta = theta;
        pa.qpos = ptr(?[*]const i32, dpos);
        try qsa_launch.sparsePairWmma12(&t.on, pa, st);
        try t.stream.synchronize();
        const a = try rig.download(u8, want);
        defer gpa.free(a);
        const b = try rig.download(u8, got);
        defer gpa.free(b);
        const row_bytes = out_bytes / rows;
        for (0..rows) |r| {
            if (sparse[r] == 0) continue;
            const span = r * row_bytes;
            try rig.expect(std.mem.eql(u8, a[span..][0..row_bytes], b[span..][0..row_bytes]), "fused pair gated={} ph={d} row {d}", .{ gated, phase, r });
        }
    };
}
