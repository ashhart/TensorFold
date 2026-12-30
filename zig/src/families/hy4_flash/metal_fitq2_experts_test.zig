//! FITQ 2.0 routed experts on Metal against the format's CPU decode, plus solo-vs-batched and refusal tests.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const fitq2_codes = core.fitq2_codes;
const ours = @import("metal_fitq2_experts.zig");
const act_ref = @import("../../core/act_ref.zig");
const bf = core.quant.convert.bf16;

const Buffers = struct {
    a: std.mem.Allocator,
    d: mtl.Device,
    list: std.ArrayList(mtl.Buffer) = .empty,

    pub fn alloc(self: *Buffers, bytes: usize) !mtl.Buffer {
        const b = try self.d.buffer(bytes, mtl.ResourceOptions.shared);
        errdefer b.deinit();
        try self.list.append(self.a, b);
        return b;
    }

    fn upload(self: *Buffers, bytes: []const u8) !mtl.Buffer {
        const b = try self.alloc(bytes.len);
        @memcpy(b.contents()[0..bytes.len], bytes);
        return b;
    }

    fn clear(self: *Buffers) void {
        for (self.list.items) |b| b.deinit();
        self.list.deinit(self.a);
    }
};

const width: u32 = 128;
const inner: u32 = 256;
const count: u32 = 20;
const picks: u32 = 16;
const limit: f32 = 0.5;

fn wide(v: u16) f64 {
    return @as(f32, @bitCast(@as(u32, v) << 16));
}

fn round(v: f64) f64 {
    return wide(bf(@floatCast(v)));
}

fn matvec(x: []const f64, w_nk: []const f32, out: []f64) void {
    const k = x.len;
    for (out, 0..) |*o, r| {
        var acc: f64 = 0;
        const row = w_nk[r * k ..][0..k];
        for (x, row) |xv, wv| acc += xv * @as(f64, wv);
        o.* = acc;
    }
}

const BuiltMatrix = struct {
    w_off: u64,
    s_off: u64,
    os_off: u64,
    code: u8,
    unit: f32,
    plain: []f32,
};

fn appendAligned(buf: *std.ArrayList(u8), a: std.mem.Allocator, bytes: []const u8) !u64 {
    const pad = std.mem.alignForward(usize, buf.items.len, 16) - buf.items.len;
    try buf.appendNTimes(a, 0, pad);
    const off: u64 = @intCast(buf.items.len);
    try buf.appendSlice(a, bytes);
    return off;
}

fn buildMatrix(
    a: std.mem.Allocator,
    slab: *std.ArrayList(u8),
    rng: std.Random,
    code: u8,
    n: usize,
    k: usize,
    sign_in: []const u8,
) !BuiltMatrix {
    const c_opt: ?fitq2_codes.Code = if (code == 15) null else @fromBackingInt(@intCast(code));
    const unit: f32 = if (c_opt) |c| c.spec().unit32() else 1.0;
    const pay_len: usize = if (c_opt) |c| (k / 16) * (n / 16) * @as(usize, c.spec().W) * 4 else n * k;
    const pay = try a.alloc(u8, pay_len);
    rng.bytes(pay);

    const s_row = try a.alloc(u8, n * 4);
    for (0..n) |i| {
        const sv: f32 = if (c_opt != null)
            (if (rng.boolean()) 0.04 else 0.025)
        else
            (if (rng.boolean()) 0.0015 else 0.001);
        std.mem.writeInt(u32, s_row[i * 4 ..][0..4], @bitCast(sv), .little);
    }
    const os = try a.alloc(u8, ((n + 31) / 32) * 4);
    rng.bytes(os);

    const plain = try a.alloc(f32, n * k);
    const scratch_f64 = try a.alloc(f64, n * k);
    fitq2_codes.decodeMatrixOriginal(c_opt, pay, s_row, sign_in, os, n, k, 128, 128, unit, plain, scratch_f64);

    return .{
        .w_off = try appendAligned(slab, a, pay),
        .s_off = try appendAligned(slab, a, s_row),
        .os_off = try appendAligned(slab, a, os),
        .code = code,
        .unit = unit,
        .plain = plain,
    };
}

fn runParity(code_pattern: [4]u8, comptime most: u32, prompt_mode: bool) !void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var prng = std.Random.DefaultPrng.init(787 + @as(u64, code_pattern[0]));
    const rng = prng.random();
    var own: Buffers = .{ .a = std.testing.allocator, .d = device };
    defer own.clear();

    const gu_si = try a.alloc(u8, ((width + 31) / 32) * 4);
    const dn_si = try a.alloc(u8, ((inner + 31) / 32) * 4);
    rng.bytes(gu_si);
    rng.bytes(dn_si);

    var slab: std.ArrayList(u8) = .empty;
    const jobs_host = try a.alloc(ours.MoeJob, count);
    const plain = try a.alloc([3][]f32, count);
    var gu_mask: u16 = 0;
    var dn_mask: u16 = 0;

    for (0..count) |e| {
        const cg = code_pattern[e % 4];
        const cu = code_pattern[(e + 1) % 4];
        const cd = code_pattern[(e + 2) % 4];
        const mg = try buildMatrix(a, &slab, rng, cg, inner, width, gu_si);
        const mu = try buildMatrix(a, &slab, rng, cu, inner, width, gu_si);
        const md = try buildMatrix(a, &slab, rng, cd, width, inner, dn_si);
        plain[e] = .{ mg.plain, mu.plain, md.plain };
        gu_mask |= (@as(u16, 1) << @intCast(cg)) | (@as(u16, 1) << @intCast(cu));
        dn_mask |= @as(u16, 1) << @intCast(cd);
        jobs_host[e] = .{
            .slabs_g_u_d = 0,
            .codes_g_u_d = @as(u32, cg) | (@as(u32, cu) << 8) | (@as(u32, cd) << 16),
            .unit_g = mg.unit,
            .unit_u = mu.unit,
            .unit_d = md.unit,
            .rot_in_out = 128 | (128 << 16),
            .gate_w_off = mg.w_off,
            .gate_s_off = mg.s_off,
            .gate_os_off = mg.os_off,
            .up_w_off = mu.w_off,
            .up_s_off = mu.s_off,
            .up_os_off = mu.os_off,
            .down_w_off = md.w_off,
            .down_s_off = md.s_off,
            .down_os_off = md.os_off,
        };
    }

    const slab_buf = try own.upload(slab.items);
    const jobs_buf = try own.upload(std.mem.sliceAsBytes(jobs_host));
    const gu_si_buf = try own.upload(gu_si);
    const dn_si_buf = try own.upload(dn_si);

    var w: ours.Weights = .{
        .slab_count = 1,
        .jobs_buf = jobs_buf,
        .gu_sign_in = .{ .buffer = gu_si_buf },
        .down_sign_in = .{ .buffer = dn_si_buf },
        .rot_in_gu = 128,
        .rot_in_dn = 128,
        .rot_out = 128,
        .experts = count,
        .width = width,
        .inner = inner,
        .gu_code_mask = gu_mask,
        .dn_code_mask = dn_mask,
    };
    w.bufs[0] = slab_buf;

    var kernels = try ours.Kernels.load(device);
    defer kernels.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const scratch = try ours.Scratch.init(&own, most, picks, width, inner);

    var x: [most * width]u16 = undefined;
    for (&x) |*v| v.* = bf(rng.float(f32) * 2 - 1);
    var ids: [most * picks]u32 = undefined;
    for (0..most) |r| {
        var order: [count]u32 = undefined;
        for (&order, 0..) |*v, i| v.* = @intCast(i);
        rng.shuffle(u32, &order);
        @memcpy(ids[r * picks ..][0..picks], order[0..picks]);
    }

    const runOnce = struct {
        fn go(q: mtl.Queue, k: *const ours.Kernels, wt: ours.Weights, sc: ours.Scratch, b: *Buffers, xv: []const u16, iv: []const u32, rows: u32, pm: bool) ![]const f32 {
            const in_b = try b.upload(std.mem.sliceAsBytes(xv));
            const route_b = try b.upload(std.mem.sliceAsBytes(iv));
            const out_b = try b.alloc(iv.len * width * 4);
            const cb = q.commandBuffer();
            const e = cb.compute(.concurrent);
            try k.run(e, wt, sc, .{ .buffer = in_b }, .{ .buffer = route_b }, .{ .buffer = out_b }, .{
                .rows = rows,
                .picks = picks,
                .width = width,
                .inner = inner,
                .limit = limit,
                .prompt = pm,
            });
            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure() != null) return error.GpuFailure;
            return out_b.slice(f32, iv.len * width);
        }
    }.go;

    const got = try runOnce(queue, &kernels, w, scratch, &own, &x, &ids, most, prompt_mode);

    var clamped: usize = 0;
    var worst: f64 = 0;
    var size: f64 = 0;
    for (ids, 0..) |id, pair| {
        var row: [width]f64 = undefined;
        for (&row, x[pair / picks * width ..][0..width]) |*v, s| v.* = wide(s);
        var gate: [inner]f64 = undefined;
        var up: [inner]f64 = undefined;
        matvec(&row, plain[id][0], &gate);
        matvec(&row, plain[id][1], &up);
        for (&gate, up) |*g, u| {
            const cut = @min(round(g.*), limit);
            const held = std.math.clamp(round(u), -limit, limit);
            clamped += @intFromBool(cut != round(g.*) or held != round(u));
            g.* = round(round(cut * act_ref.sigmoid(cut)) * held);
        }
        var want: [width]f64 = undefined;
        matvec(&gate, plain[id][2], &want);
        for (want, got[pair * width ..][0..width]) |wv, gv| {
            try std.testing.expect(std.math.isFinite(gv));
            worst = @max(worst, @abs(wv - gv));
            size = @max(size, @abs(wv));
        }
    }
    try std.testing.expect(clamped > 50);
    if (worst > size / 64) {
        std.debug.print("Hy4 FITQ2 worst={d} size={d}\n", .{ worst, size });
        return error.TooFar;
    }

    if (!prompt_mode) {
        // Row-invariant decode/verify: solo row == batched row bit-for-bit.
        for ([_]usize{ 0, 3, most - 1 }) |r| {
            const solo = try runOnce(queue, &kernels, w, scratch, &own, x[r * width ..][0..width], ids[r * picks ..][0..picks], 1, false);
            try std.testing.expectEqualSlices(u32, @ptrCast(got[r * picks * width ..][0 .. picks * width]), @ptrCast(solo));
        }
    }
}

test "Hy4 FITQ2 metal: pure fq3 (code 8) matches CPU decode on decode and NAX prefill" {
    try runParity(.{ 8, 8, 8, 8 }, 8, false);
    try runParity(.{ 8, 8, 8, 8 }, 64, true);
}

test "Hy4 FITQ2 metal: pure fq2p5 (code 7) and mixed fq3/fq4/plain8 match CPU decode" {
    try runParity(.{ 7, 7, 7, 7 }, 6, false);
    try runParity(.{ 8, 15, 10, 7 }, 8, false);
    try runParity(.{ 8, 15, 10, 7 }, 64, true);
}

test "Hy4 FITQ2 metal: fail-closed validation refuses malformed shapes and short buffers" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    var own: Buffers = .{ .a = std.testing.allocator, .d = device };
    defer own.clear();

    try std.testing.expectError(error.BadHy4Fitq2Shape, ours.Scratch.init(&own, 0, picks, width, inner));
    try std.testing.expectError(error.BadHy4Fitq2Shape, ours.Scratch.init(&own, 1, 33, width, inner));
    try std.testing.expectError(error.BadHy4Fitq2Shape, ours.Scratch.init(&own, 1, picks, 64, inner));

    const sc = try ours.Scratch.init(&own, 4, picks, width, inner);
    const slab = try own.alloc(1024);
    const jobs = try own.alloc(count * @sizeOf(ours.MoeJob));
    const si_w = try own.alloc(((width + 31) / 32) * 4);
    const si_i = try own.alloc(((inner + 31) / 32) * 4);
    var wt: ours.Weights = .{
        .slab_count = 1,
        .jobs_buf = jobs,
        .gu_sign_in = .{ .buffer = si_w },
        .down_sign_in = .{ .buffer = si_i },
        .rot_in_gu = 128,
        .rot_in_dn = 128,
        .rot_out = 128,
        .experts = count,
        .width = width,
        .inner = inner,
    };
    wt.bufs[0] = slab;
    const x_b = try own.alloc(4 * width * 2);
    const p_b = try own.alloc(4 * picks * 4);
    const o_b = try own.alloc(4 * picks * width * 4);
    const good: ours.Call = .{ .rows = 2, .picks = picks, .width = width, .inner = inner, .limit = limit };

    try ours.validateCall(wt, sc, .{ .buffer = x_b }, .{ .buffer = p_b }, .{ .buffer = o_b }, good);
    // Negative / NaN limit refused.
    var bad_c = good;
    bad_c.limit = -1.0;
    try std.testing.expectError(error.BadHy4Fitq2Shape, ours.validateCall(wt, sc, .{ .buffer = x_b }, .{ .buffer = p_b }, .{ .buffer = o_b }, bad_c));
    bad_c.limit = std.math.nan(f32);
    try std.testing.expectError(error.BadHy4Fitq2Shape, ours.validateCall(wt, sc, .{ .buffer = x_b }, .{ .buffer = p_b }, .{ .buffer = o_b }, bad_c));
    // Rows exceeding scratch refused.
    bad_c = good;
    bad_c.rows = 5;
    try std.testing.expectError(error.BadHy4Fitq2Shape, ours.validateCall(wt, sc, .{ .buffer = x_b }, .{ .buffer = p_b }, .{ .buffer = o_b }, bad_c));
    // Missing sign_in when rot_in == 128 refused.
    var bad_w = wt;
    bad_w.gu_sign_in = null;
    try std.testing.expectError(error.BadHy4Fitq2Shape, ours.validateCall(bad_w, sc, .{ .buffer = x_b }, .{ .buffer = p_b }, .{ .buffer = o_b }, good));
    // Undersized output buffer refused.
    const short_o = try own.alloc(16);
    try std.testing.expectError(error.BadHy4Fitq2Buffer, ours.validateCall(wt, sc, .{ .buffer = x_b }, .{ .buffer = p_b }, .{ .buffer = short_o }, good));
}

test "Hy4 FITQ2 metal: Store.open rejects malformed rot_in, rot_out, sign_in, and out_signs" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // Minimal valid single-shard safetensors file so a valid manifest passes open().
    const hdr = "{\"w.streams\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]},\"w.s_row\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,8]}}";
    var st_buf: [8 + hdr.len + 8]u8 = @splat(0);
    std.mem.writeInt(u64, st_buf[0..8], hdr.len, .little);
    @memcpy(st_buf[8..][0..hdr.len], hdr);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = &st_buf });

    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    const bad_manifests = [_][]const u8{
        // rot_in zero, negative, float, string, unsupported value
        "{\"format\":\"FITQ\",\"version\":2,\"tensors\":{\"w\":{\"kind\":\"packed\",\"code\":\"fq3\",\"unit\":0.5,\"rot_in\":0,\"parts\":{\"streams\":\"w.streams\",\"s_row\":\"w.s_row\"}}}}",
        "{\"format\":\"FITQ\",\"version\":2,\"tensors\":{\"w\":{\"kind\":\"packed\",\"code\":\"fq3\",\"unit\":0.5,\"rot_in\":-128,\"parts\":{\"streams\":\"w.streams\",\"s_row\":\"w.s_row\"}}}}",
        "{\"format\":\"FITQ\",\"version\":2,\"tensors\":{\"w\":{\"kind\":\"packed\",\"code\":\"fq3\",\"unit\":0.5,\"rot_in\":128.5,\"parts\":{\"streams\":\"w.streams\",\"s_row\":\"w.s_row\"}}}}",
        "{\"format\":\"FITQ\",\"version\":2,\"tensors\":{\"w\":{\"kind\":\"packed\",\"code\":\"fq3\",\"unit\":0.5,\"rot_in\":\"128\",\"parts\":{\"streams\":\"w.streams\",\"s_row\":\"w.s_row\"}}}}",
        "{\"format\":\"FITQ\",\"version\":2,\"tensors\":{\"w\":{\"kind\":\"packed\",\"code\":\"fq3\",\"unit\":0.5,\"rot_in\":64,\"parts\":{\"streams\":\"w.streams\",\"s_row\":\"w.s_row\"}}}}",
        // rot_out zero, negative, float, string, unsupported value
        "{\"format\":\"FITQ\",\"version\":2,\"tensors\":{\"w\":{\"kind\":\"packed\",\"code\":\"fq3\",\"unit\":0.5,\"rot_out\":0,\"parts\":{\"streams\":\"w.streams\",\"s_row\":\"w.s_row\"}}}}",
        "{\"format\":\"FITQ\",\"version\":2,\"tensors\":{\"w\":{\"kind\":\"packed\",\"code\":\"fq3\",\"unit\":0.5,\"rot_out\":-128,\"parts\":{\"streams\":\"w.streams\",\"s_row\":\"w.s_row\"}}}}",
        "{\"format\":\"FITQ\",\"version\":2,\"tensors\":{\"w\":{\"kind\":\"packed\",\"code\":\"fq3\",\"unit\":0.5,\"rot_out\":128.5,\"parts\":{\"streams\":\"w.streams\",\"s_row\":\"w.s_row\"}}}}",
        "{\"format\":\"FITQ\",\"version\":2,\"tensors\":{\"w\":{\"kind\":\"packed\",\"code\":\"fq3\",\"unit\":0.5,\"rot_out\":\"128\",\"parts\":{\"streams\":\"w.streams\",\"s_row\":\"w.s_row\"}}}}",
        "{\"format\":\"FITQ\",\"version\":2,\"tensors\":{\"w\":{\"kind\":\"packed\",\"code\":\"fq3\",\"unit\":0.5,\"rot_out\":256,\"parts\":{\"streams\":\"w.streams\",\"s_row\":\"w.s_row\"}}}}",
        // non-string sign_in and out_signs
        "{\"format\":\"FITQ\",\"version\":2,\"tensors\":{\"w\":{\"kind\":\"packed\",\"code\":\"fq3\",\"unit\":0.5,\"sign_in\":123,\"parts\":{\"streams\":\"w.streams\",\"s_row\":\"w.s_row\"}}}}",
        "{\"format\":\"FITQ\",\"version\":2,\"tensors\":{\"w\":{\"kind\":\"packed\",\"code\":\"fq3\",\"unit\":0.5,\"sign_in\":true,\"parts\":{\"streams\":\"w.streams\",\"s_row\":\"w.s_row\"}}}}",
        "{\"format\":\"FITQ\",\"version\":2,\"tensors\":{\"w\":{\"kind\":\"packed\",\"code\":\"fq3\",\"unit\":0.5,\"parts\":{\"streams\":\"w.streams\",\"s_row\":\"w.s_row\",\"out_signs\":42}}}}",
        "{\"format\":\"FITQ\",\"version\":2,\"tensors\":{\"w\":{\"kind\":\"packed\",\"code\":\"fq3\",\"unit\":0.5,\"parts\":{\"streams\":\"w.streams\",\"s_row\":\"w.s_row\",\"out_signs\":[]}}}}",
    };

    for (bad_manifests) |json| {
        try tmp.dir.writeFile(io, .{ .sub_path = "fitq_manifest.json", .data = json });
        try std.testing.expectError(error.BadFitqManifest, ours.Store.open(a, io, dir));
    }

    // Valid manifest with null sign_in when rot_in=1 opens cleanly.
    const good_json = "{\"format\":\"FITQ\",\"version\":2,\"tensors\":{\"w\":{\"kind\":\"packed\",\"code\":\"fq3\",\"unit\":0.5,\"rot_in\":1,\"rot_out\":1,\"sign_in\":null,\"parts\":{\"streams\":\"w.streams\",\"s_row\":\"w.s_row\",\"out_signs\":null}}}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "fitq_manifest.json", .data = good_json });
    const store = try ours.Store.open(a, io, dir);
    store.deinit();
}
