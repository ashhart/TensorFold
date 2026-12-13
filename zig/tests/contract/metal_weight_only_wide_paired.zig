//! Paired byte-for-byte comparison of Metal wide vs scalar weight-only projection across Qwen4 geometry and edges.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const wo = tf.weight_only;
const wide = tf.weight_only_wide;
const common = tf.weight_only_contract;
const api = wide.Adapter(wo, mtl);
const g = contract.gates;

pub const label = "metal wide-ultra weight-only paired";

const slab_bytes = 65536;
const chunk_bytes = 32768;

const CaseOpts = struct {
    p: wo.Params,
    requested_body: wide.Body = .wide,
    x_shift: usize = 0,
    w_shift: usize = 0,
    s_shift: usize = 0,
    b_shift: usize = 0,
    expect_pick: wide.Body,
    control: api.Control = .production,
    repetition: c_int = 0,
    inject_nonfinite: bool = false,
};

fn fullBf16(rng: std.Random) u16 {
    const pick = rng.uintLessThan(u8, 64);
    if (pick == 0) return 0x0000;
    if (pick == 1) return 0x8000;
    if (pick == 2) return rng.int(u16) & 0x807f;
    return (rng.int(u16) & 0x807f) | (@as(u16, rng.intRangeAtMost(u8, 0x76, 0x84)) << 7);
}

fn fullF16(rng: std.Random) u16 {
    const sign: u16 = @as(u16, rng.int(u1)) << 15;
    const exp: u16 = @as(u16, rng.intRangeAtMost(u8, 0x0a, 0x12)) << 10;
    const mant: u16 = rng.int(u10);
    return sign | exp | mant;
}

fn fillBf16Slab(buf: []u8, rng: std.Random) void {
    for (0..buf.len / 2) |i| std.mem.writeInt(u16, buf[2 * i ..][0..2], fullBf16(rng), .little);
}

fn fillWeightSlab(buf: []u8, fmt: wo.Format, rng: std.Random) void {
    switch (fmt) {
        .bf16 => fillBf16Slab(buf, rng),
        .f16 => for (0..buf.len / 2) |i| std.mem.writeInt(u16, buf[2 * i ..][0..2], fullF16(rng), .little),
        .fp8 => for (buf) |*v| {
            var code = rng.int(u8);
            if ((code & 0x7f) == 0x7f) code ^= 1;
            v.* = code;
        },
        .nvfp4, .mlx4, .mlx8 => rng.bytes(buf),
    }
}

fn fillMetaSlab(buf: []u8, fmt: wo.Format, kind: wo.Scale, is_bias: bool, rng: std.Random) void {
    if (fmt == .nvfp4) {
        for (buf) |*v| v.* = rng.intRangeAtMost(u8, 0x20, 0x4f);
        return;
    }
    switch (kind) {
        .bf16 => for (0..buf.len / 2) |i| {
            const base: u16 = if (is_bias) 0xbe00 else 0x3c00;
            std.mem.writeInt(u16, buf[2 * i ..][0..2], base | (rng.int(u16) & 0x7f), .little);
        },
        .f16 => for (0..buf.len / 2) |i| {
            const base: u16 = if (is_bias) 0xb000 else 0x2000;
            std.mem.writeInt(u16, buf[2 * i ..][0..2], base | (rng.int(u16) & 0x3ff), .little);
        },
        .f32 => for (0..buf.len / 4) |i| {
            const val: f32 = if (is_bias) -rng.float(f32) / 4.0 else rng.float(f32) / 16.0 + 0.01;
            std.mem.writeInt(u32, buf[4 * i ..][0..4], @bitCast(val), .little);
        },
    }
}

fn tileFill(dst: []u8, slab: []const u8) void {
    var pos: usize = 0;
    var chunk: usize = 0;
    while (pos < dst.len) : (chunk += 1) {
        const take = @min(chunk_bytes, dst.len - pos);
        const off = (chunk * 17 * 16) % chunk_bytes;
        @memcpy(dst[pos..][0..take], slab[off..][0..take]);
        pos += take;
    }
}

fn viewOf(ref: rig_.Ref, shift: usize, len: usize) api.View {
    return .{ .buffer = ref.buf, .offset = ref.off + shift, .len = len };
}

fn injectSpecials(x: []u8, w: []u8, p: wo.Params, control: api.Control, nonfinite: bool) void {
    const k: usize = @intCast(p.k);
    const rows: usize = @intCast(p.rows);
    if (control == .tail) {
        for (0..rows) |row| std.mem.writeInt(u16, x[2 * (row * k + k - 1) ..][0..2], 0x4200, .little);
    }
    if (control == .nan) {
        std.mem.writeInt(u16, x[0..2], 0x7fc0, .little);
    }
    if (!nonfinite) return;
    std.mem.writeInt(u16, x[0..2], 0x7fc0, .little);
    if (rows >= 2) std.mem.writeInt(u16, x[2 * k ..][0..2], 0x7f80, .little);
    if (rows >= 3) std.mem.writeInt(u16, x[2 * 2 * k ..][0..2], 0xff80, .little);
    if (rows >= 4) {
        std.mem.writeInt(u16, x[2 * 3 * k ..][0..2], 0x7f80, .little);
        if (k > 1) std.mem.writeInt(u16, x[2 * (3 * k + 1) ..][0..2], 0xff80, .little);
    }
    if (p.format == .fp8 and w.len > 0) w[0] = 0x7f;
}

const Slabs = struct {
    x: []u8,
    w: []u8,
    s: []u8,
    b: []u8,
    fn init(a: std.mem.Allocator) !Slabs {
        const x = try a.alloc(u8, slab_bytes);
        errdefer a.free(x);
        const w = try a.alloc(u8, slab_bytes);
        errdefer a.free(w);
        const s = try a.alloc(u8, slab_bytes);
        errdefer a.free(s);
        const b = try a.alloc(u8, slab_bytes);
        errdefer a.free(b);
        return .{ .x = x, .w = w, .s = s, .b = b };
    }
    fn deinit(self: Slabs, a: std.mem.Allocator) void {
        a.free(self.b);
        a.free(self.s);
        a.free(self.w);
        a.free(self.x);
    }
};

fn checkPairedCase(
    a: std.mem.Allocator,
    r: *rig_.Rig,
    kernels: *const api.Kernels,
    slabs: Slabs,
    opt: CaseOpts,
    rng: std.Random,
) !bool {
    const sizes = try wo.validate(opt.p);
    fillBf16Slab(slabs.x, rng);
    fillWeightSlab(slabs.w, opt.p.format, rng);
    if (sizes.scales > 0) fillMetaSlab(slabs.s, opt.p.format, opt.p.scale_kind, false, rng);
    if (sizes.biases > 0) fillMetaSlab(slabs.b, opt.p.format, opt.p.scale_kind, true, rng);

    r.reset();
    const x_total = sizes.x + opt.x_shift;
    const w_total = sizes.weight + opt.w_shift;
    const s_total = @max(@as(usize, 4), sizes.scales + opt.s_shift);
    const b_total = @max(@as(usize, 4), sizes.biases + opt.b_shift);

    const rx = try r.scratch(x_total);
    const rw = try r.scratch(w_total);
    const rs = try r.scratch(s_total);
    const rb = try r.scratch(b_total);
    const out_scalar = try r.output(sizes.out);
    const out_wide = try r.output(sizes.out);

    const x_buf = r.bytes(rx, x_total);
    const w_buf = r.bytes(rw, w_total);
    const s_buf = r.bytes(rs, s_total);
    const b_buf = r.bytes(rb, b_total);
    @memset(x_buf[0..opt.x_shift], 0);
    @memset(w_buf[0..opt.w_shift], 0);
    @memset(s_buf, 0);
    @memset(b_buf, 0);
    tileFill(x_buf[opt.x_shift..][0..sizes.x], slabs.x);
    tileFill(w_buf[opt.w_shift..][0..sizes.weight], slabs.w);
    if (sizes.scales > 0) tileFill(s_buf[opt.s_shift..][0..sizes.scales], slabs.s);
    if (sizes.biases > 0) tileFill(b_buf[opt.b_shift..][0..sizes.biases], slabs.b);
    injectSpecials(x_buf[opt.x_shift..][0..sizes.x], w_buf[opt.w_shift..][0..sizes.weight], opt.p, opt.control, opt.inject_nonfinite);

    const x_before = try a.dupe(u8, x_buf);
    defer a.free(x_before);

    const xv = viewOf(rx, opt.x_shift, sizes.x);
    const wv = viewOf(rw, opt.w_shift, sizes.weight);
    const sv = viewOf(rs, opt.s_shift, sizes.scales);
    const bv = viewOf(rb, opt.b_shift, sizes.biases);
    const picked = kernels.pick(opt.requested_body, opt.p, xv, wv);
    if (picked != opt.expect_pick) {
        std.debug.print("FAIL {s} pick: fmt={t} rows={d} n={d} k={d} xs={d} ws={d} req={t} got={t} want={t}\n", .{
            label, opt.p.format, opt.p.rows, opt.p.n, opt.p.k, opt.x_shift, opt.w_shift, opt.requested_body, picked, opt.expect_pick,
        });
        return false;
    }

    const pass = r.begin();
    kernels.testEncode(pass.e, .scalar, opt.p, xv, wv, sv, bv, viewOf(out_scalar, 0, sizes.out), opt.control, opt.repetition) catch |err| {
        try r.finish(pass);
        return err;
    };
    kernels.testEncode(pass.e, opt.requested_body, opt.p, xv, wv, sv, bv, viewOf(out_wide, 0, sizes.out), opt.control, opt.repetition) catch |err| {
        try r.finish(pass);
        return err;
    };
    try r.finish(pass);

    if (!try r.intact() or !std.mem.eql(u8, x_before, r.bytes(rx, x_total))) {
        std.debug.print("FAIL {s} guard/input corruption: fmt={t} rows={d} n={d} k={d}\n", .{ label, opt.p.format, opt.p.rows, opt.p.n, opt.p.k });
        return false;
    }
    const got_scalar = r.bytes(out_scalar, sizes.out);
    const got_wide = r.bytes(out_wide, sizes.out);
    if (!std.mem.eql(u8, got_scalar, got_wide)) {
        const at = std.mem.indexOfDiff(u8, got_scalar, got_wide).?;
        const word_i = at / 2;
        const sw = std.mem.readInt(u16, got_scalar[2 * word_i ..][0..2], .little);
        const ww = std.mem.readInt(u16, got_wide[2 * word_i ..][0..2], .little);
        std.debug.print("FAIL {s} bytes: fmt={t} g{d} {t} rows={d} n={d} k={d} xs={d} ws={d} ctl={t} pick={t} word={d} scalar=0x{x:0>4} wide=0x{x:0>4}\n", .{
            label, opt.p.format, opt.p.group, opt.p.scale_kind, opt.p.rows, opt.p.n, opt.p.k, opt.x_shift, opt.w_shift, opt.control, picked, word_i, sw, ww,
        });
        return false;
    }
    if (!opt.inject_nonfinite and opt.control == .production) {
        var written = false;
        for (0..sizes.out / 2) |wi| {
            if (std.mem.readInt(u16, got_wide[2 * wi ..][0..2], .little) != 0xffff) {
                written = true;
                break;
            }
        }
        if (!written) {
            std.debug.print("FAIL {s} unwritten output: fmt={t} rows={d} n={d} k={d}\n", .{ label, opt.p.format, opt.p.rows, opt.p.n, opt.p.k });
            return false;
        }
    }
    return true;
}

fn checkPlantedControl(
    r: *rig_.Rig,
    kernels: *const api.Kernels,
    slabs: Slabs,
    p: wo.Params,
    wide_control: api.Control,
    rng: std.Random,
) !bool {
    const sizes = try wo.validate(p);
    fillBf16Slab(slabs.x, rng);
    fillWeightSlab(slabs.w, p.format, rng);
    if (sizes.scales > 0) fillMetaSlab(slabs.s, p.format, p.scale_kind, false, rng);
    if (sizes.biases > 0) fillMetaSlab(slabs.b, p.format, p.scale_kind, true, rng);

    r.reset();
    const rx = try r.scratch(sizes.x);
    const rw = try r.scratch(sizes.weight);
    const rs = try r.scratch(@max(@as(usize, 4), sizes.scales));
    const rb = try r.scratch(@max(@as(usize, 4), sizes.biases));
    const out_scalar = try r.output(sizes.out);
    const out_wide = try r.output(sizes.out);
    tileFill(r.bytes(rx, sizes.x), slabs.x);
    tileFill(r.bytes(rw, sizes.weight), slabs.w);
    if (sizes.scales > 0) tileFill(r.bytes(rs, sizes.scales), slabs.s);
    if (sizes.biases > 0) tileFill(r.bytes(rb, sizes.biases), slabs.b);
    injectSpecials(r.bytes(rx, sizes.x), r.bytes(rw, sizes.weight), p, wide_control, false);

    const xv = viewOf(rx, 0, sizes.x);
    const wv = viewOf(rw, 0, sizes.weight);
    const sv = viewOf(rs, 0, sizes.scales);
    const bv = viewOf(rb, 0, sizes.biases);
    if (kernels.pick(.wide, p, xv, wv) != .wide) return false;

    const pass = r.begin();
    try kernels.testEncode(pass.e, .scalar, p, xv, wv, sv, bv, viewOf(out_scalar, 0, sizes.out), .production, 0);
    try kernels.testEncode(pass.e, .wide, p, xv, wv, sv, bv, viewOf(out_wide, 0, sizes.out), wide_control, 0);
    try r.finish(pass);
    if (!try r.intact()) return false;
    return !std.mem.eql(u8, r.bytes(out_scalar, sizes.out), r.bytes(out_wide, sizes.out));
}

pub fn gates(
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    kernels: *const api.Kernels,
    only: ?[]const u8,
    seed: u64,
    t: *g.Tally,
) !void {
    if (only) |needle| if (std.mem.indexOf(u8, label, needle) == null) return;
    const dev_name = std.mem.span(device.name());
    const auto_body = wide.autoForDevice(dev_name);
    var ok = true;
    if (wide.resolveBody(null, dev_name) != .wide or
        wide.resolveBody(@backingInt(wide.Mode.auto), dev_name) != auto_body or
        wide.resolveBody(@backingInt(wide.Mode.scalar), dev_name) != .scalar or
        wide.resolveBody(@backingInt(wide.Mode.wide), dev_name) != .wide)
    {
        std.debug.print("FAIL {s}: projection policy mismatch on {s}\n", .{ label, dev_name });
        ok = false;
    }

    const slabs = try Slabs.init(a);
    defer slabs.deinit(a);
    var r: rig_.Rig = .{ .a = a, .device = device, .queue = queue };
    defer r.deinit();
    var prng = std.Random.DefaultPrng.init(seed ^ 0x7773_5749_4445);
    const rng = prng.random();
    var checked: usize = 0;

    // 1. Full Qwen4-35B-A3B model geometry: lm_head (248320x2048) and all 13 layer dense shapes across row edges.
    const lm_head = wide.ultra[0];
    for ([_]wo.Format{ .bf16, .nvfp4 }) |fmt| {
        for ([_]c_int{ 1, 4, 5 }) |rows| {
            const p: wo.Params = .{ .rows = rows, .n = @intCast(lm_head[0]), .k = @intCast(lm_head[1]), .format = fmt, .group = 64, .scale_kind = .bf16, .global_scale = 0.3712 };
            if (!try checkPairedCase(a, &r, kernels, slabs, .{ .p = p, .expect_pick = if (rows <= 4) .wide else .scalar }, rng)) ok = false;
            checked += 1;
        }
    }
    const core_formats = [_]wo.Format{ .bf16, .f16, .fp8, .nvfp4, .mlx4, .mlx8 };
    for (wide.ultra[1..]) |shape| {
        for (core_formats) |fmt| {
            for ([_]c_int{ 1, 2, 4, 5 }) |rows| {
                const p: wo.Params = .{ .rows = rows, .n = @intCast(shape[0]), .k = @intCast(shape[1]), .format = fmt, .group = 64, .scale_kind = .bf16, .global_scale = 0.3712 };
                if (!try checkPairedCase(a, &r, kernels, slabs, .{ .p = p, .expect_pick = if (rows <= 4) .wide else .scalar }, rng)) ok = false;
                checked += 1;
            }
        }
    }

    // 2. Row-count boundaries (1..4 wide, 5..128 scalar fallback) and whole-projection chunk tails (129..132).
    for (core_formats) |fmt| {
        for ([_]c_int{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 32, 64, 127, 128 }) |rows| {
            const p: wo.Params = .{ .rows = rows, .n = 19, .k = 256, .format = fmt, .group = 64, .scale_kind = .bf16, .global_scale = 0.3712 };
            if (!try checkPairedCase(a, &r, kernels, slabs, .{ .p = p, .expect_pick = if (rows <= 4) .wide else .scalar }, rng)) ok = false;
            checked += 1;
        }
    }
    for ([_]usize{ 129, 130, 131, 132 }) |total_rows| {
        const tail_body = wide.forRows(.wide, total_rows);
        if (tail_body != .scalar) ok = false;
        const p: wo.Params = .{ .rows = @intCast(total_rows - wo.max_rows), .n = 19, .k = 256, .format = .nvfp4, .group = 64, .scale_kind = .bf16, .global_scale = 0.3712 };
        if (!try checkPairedCase(a, &r, kernels, slabs, .{ .p = p, .requested_body = tail_body, .expect_pick = .scalar }, rng)) ok = false;
        checked += 1;
    }

    // 3. Odd/unaligned K fallback, aligned partial-group K, column tile edges, offset alignment and projectTail skips.
    for ([_]wo.Format{ .bf16, .f16, .fp8 }) |fmt| {
        for ([_]c_int{ 1, 3, 7, 13, 63, 65, 77, 129, 8, 24, 64, 72, 80, 384, 576, 2056, 2064 }) |k| {
            for ([_]c_int{ 1, 4, 5 }) |rows| {
                const expect: wide.Body = if (rows <= 4 and @mod(k, 8) == 0) .wide else .scalar;
                const p: wo.Params = .{ .rows = rows, .n = 7, .k = k, .format = fmt, .group = 64, .scale_kind = .bf16, .global_scale = 0.3712 };
                if (!try checkPairedCase(a, &r, kernels, slabs, .{ .p = p, .expect_pick = expect }, rng)) ok = false;
                checked += 1;
            }
        }
    }
    for ([_]c_int{ 16, 48, 64, 80, 2064 }) |k| {
        for ([_]c_int{ 1, 4, 5 }) |rows| {
            const p: wo.Params = .{ .rows = rows, .n = 7, .k = k, .format = .nvfp4, .group = 64, .scale_kind = .bf16, .global_scale = 0.3712 };
            if (!try checkPairedCase(a, &r, kernels, slabs, .{ .p = p, .expect_pick = if (rows <= 4) .wide else .scalar }, rng)) ok = false;
            checked += 1;
        }
    }
    for ([_]wo.Format{ .bf16, .nvfp4, .mlx4 }) |fmt| {
        for ([_]c_int{ 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17 }) |n| {
            for ([_]c_int{ 1, 4, 5 }) |rows| {
                const p: wo.Params = .{ .rows = rows, .n = n, .k = 128, .format = fmt, .group = 64, .scale_kind = .bf16, .global_scale = 0.3712 };
                if (!try checkPairedCase(a, &r, kernels, slabs, .{ .p = p, .expect_pick = if (rows <= 4) .wide else .scalar }, rng)) ok = false;
                checked += 1;
            }
        }
    }
    const shifts = [_][2]usize{ .{ 0, 0 }, .{ 16, 0 }, .{ 0, 16 }, .{ 16, 16 }, .{ 2, 0 }, .{ 8, 0 }, .{ 0, 1 }, .{ 0, 2 }, .{ 0, 8 }, .{ 2, 2 }, .{ 8, 8 } };
    for (core_formats) |fmt| {
        for (shifts) |sh| {
            const expect: wide.Body = if (sh[0] % 16 == 0 and sh[1] % 16 == 0) .wide else .scalar;
            const p: wo.Params = .{ .rows = 2, .n = 13, .k = 128, .format = fmt, .group = 64, .scale_kind = .bf16, .global_scale = 0.3712 };
            if (!try checkPairedCase(a, &r, kernels, slabs, .{ .p = p, .x_shift = sh[0], .w_shift = sh[1], .expect_pick = expect }, rng)) ok = false;
            checked += 1;
        }
    }
    // projectTail column-skip edges: nvfp4 k=80 (w_row=40, s_row=5), fp8 k=72 (w_row=72), bf16 k=72 (w_row=144).
    const tail_cases = [_]CaseOpts{
        .{ .p = .{ .rows = 2, .n = 9, .k = 80, .format = .nvfp4, .group = 64, .scale_kind = .bf16, .global_scale = 0.3712 }, .w_shift = 40, .s_shift = 5, .expect_pick = .scalar },
        .{ .p = .{ .rows = 2, .n = 9, .k = 80, .format = .nvfp4, .group = 64, .scale_kind = .bf16, .global_scale = 0.3712 }, .w_shift = 80, .s_shift = 10, .expect_pick = .wide },
        .{ .p = .{ .rows = 2, .n = 9, .k = 72, .format = .fp8, .group = 64, .scale_kind = .bf16, .global_scale = 0.3712 }, .w_shift = 72, .expect_pick = .scalar },
        .{ .p = .{ .rows = 2, .n = 9, .k = 72, .format = .fp8, .group = 64, .scale_kind = .bf16, .global_scale = 0.3712 }, .w_shift = 144, .expect_pick = .wide },
        .{ .p = .{ .rows = 2, .n = 9, .k = 72, .format = .bf16, .group = 64, .scale_kind = .bf16 }, .w_shift = 144, .expect_pick = .wide },
    };
    for (tail_cases) |tc| {
        if (!try checkPairedCase(a, &r, kernels, slabs, tc, rng)) ok = false;
        checked += 1;
    }

    // 4. All 22 weight-only format variants across controls 0..4, multi-pass group boundaries and nonfinite inputs.
    for (common.variants) |v| {
        for ([_]c_int{ 1, 4, 5 }) |rows| {
            const p: wo.Params = .{ .rows = rows, .n = 13, .k = 384, .format = v.format, .group = v.group, .scale_kind = v.scale_kind, .global_scale = 0.3712 };
            const expect: wide.Body = if (rows <= 4) .wide else .scalar;
            for (std.enums.values(api.Control)) |control| {
                const rep: c_int = if (control == .repeat) 5 else 0;
                if (!try checkPairedCase(a, &r, kernels, slabs, .{ .p = p, .expect_pick = expect, .control = control, .repetition = rep }, rng)) ok = false;
                checked += 1;
            }
            if (!try checkPairedCase(a, &r, kernels, slabs, .{ .p = p, .expect_pick = expect, .inject_nonfinite = true }, rng)) ok = false;
            checked += 1;
        }
        if ((v.format == .mlx4 or v.format == .mlx8) and v.group == 128) {
            for ([_]c_int{ 1024, 1152 }) |k| {
                const p: wo.Params = .{ .rows = 2, .n = 9, .k = k, .format = v.format, .group = 128, .scale_kind = v.scale_kind };
                if (!try checkPairedCase(a, &r, kernels, slabs, .{ .p = p, .expect_pick = .wide }, rng)) ok = false;
                checked += 1;
            }
        }
    }

    // 5. Planted negative controls proving the GPU paired byte comparator goes red on real kernel divergence.
    const ctl_a = try checkPlantedControl(&r, kernels, slabs, .{ .rows = 1, .n = 13, .k = 256, .format = .bf16, .group = 64, .scale_kind = .bf16 }, .tail, rng);
    const ctl_b = try checkPlantedControl(&r, kernels, slabs, .{ .rows = 1, .n = 13, .k = 2048, .format = .nvfp4, .group = 64, .scale_kind = .bf16, .global_scale = 0.3712 }, .sums, rng);
    t.controls += 2;
    if (ctl_a) t.caught += 1 else t.missed += 1;
    if (ctl_b) t.caught += 1 else t.missed += 1;
    std.debug.print("{s} {s}: planted wide bad_tail vs scalar production\n", .{ if (ctl_a) "CONTROL RED" else "CONTROL MISSED", label });
    std.debug.print("{s} {s}: planted wide bad_sums vs scalar production\n", .{ if (ctl_b) "CONTROL RED" else "CONTROL MISSED", label });

    t.kernels += 1;
    if (ok) t.passed += 1 else t.failed += 1;
    std.debug.print("{s} {s} on {s} (default=wide, auto={t}): {d} byte-identical GPU cases (14 Qwen4-35B-A3B shapes incl. 248320x2048 lm_head, 22 formats, rows 1..128 + chunk tails, K/offset/projectTail fallbacks, controls 0..4, nonfinite)\n", .{
        if (ok) "PASS" else "FAIL", label, dev_name, auto_body, checked,
    });
}

test "qwen4 wide paired: wide and scalar Metal bodies match byte for byte across Qwen4 geometry and edges" {
    const a = std.testing.allocator;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const scalar_text = try api.scalarSource(a, sources.core_weight_only_body, sources.core_weight_only, true);
    defer a.free(scalar_text);
    const wide_text = try api.source(a, sources.core_weight_only_body, sources.core_weight_only_wide_body, sources.core_weight_only_wide, true);
    defer a.free(wide_text);
    var kernels = try api.Kernels.load(device, scalar_text, wide_text, true);
    defer kernels.deinit();
    var tally: g.Tally = .{};
    try gates(a, device, queue, &kernels, null, 0x6b63, &tally);
    try std.testing.expectEqual(@as(usize, 0), tally.problems());
    try std.testing.expectEqual(@as(usize, 1), tally.passed);
    try std.testing.expectEqual(@as(usize, 2), tally.caught);
}
