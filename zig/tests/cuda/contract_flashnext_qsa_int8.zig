//! Flash Next / Qwen4 CUDA 0-ULP two-pass INT8-g16 QSA block selector contract, planted controls, and Gate 5 limits.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const g16 = core.contract.sym_int8_qsa.g16;

const di: usize = g16.di;
const half: usize = 32; // Qwen4/Flash Next partial RoPE (rotary = 64 -> half = 32)
const default_ratio: usize = 4;
const default_top_k: usize = 512;
const block_bytes: usize = g16.int8_block_bytes;

pub const Ctl = enum { none, zero_bound, skip_rescore };

const ctl_shapes = [_]c.Shape{
    .{ .rows = 1, .n = default_top_k, .k = 4096 },
    .{ .rows = 1, .n = default_top_k, .k = 8192 },
};

const qsa_shapes = [_]c.Shape{
    .{ .rows = 1, .n = default_top_k, .k = 1024 }, // complete <= top (dense fast-exit)
    .{ .rows = 1, .n = default_top_k, .k = 2052 }, // first sparse block (complete = top + 1)
    .{ .rows = 1, .n = default_top_k, .k = 4097 }, // odd tail token (1 tail)
    .{ .rows = 1, .n = default_top_k, .k = 16387 }, // 16K context (3 tail)
    .{ .rows = 4, .n = default_top_k, .k = 8192 }, // multi-row r8 path (partial tile)
    .{ .rows = 8, .n = default_top_k, .k = 16384 }, // full 8-row tile
    .{ .rows = 10, .n = default_top_k, .k = 8195 }, // r0 slicing across > 8 rows
    .{ .rows = 1, .n = default_top_k, .k = 49152 }, // 48K long context with partial RoPE (half=32)
};

const wide_ratio_512_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 2, .k = 1800 }, // ratio=512, top=2: complete=3, 264 tail IDs (> 256 finalize threads)
    .{ .rows = 2, .n = 2, .k = 2348 }, // ratio=512, top=2: multi-row r8 path with 299/300 tail IDs
};

const wide_ratio_1024_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 2, .k = 3800 }, // ratio=1024, top=2: complete=3, 728 tail IDs (max Qwen4 ratio)
};

const overflow_witness_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 1, .k = 8 }, // r1 path: finite BF16 intermediate FP32 FMA overflow to +Inf
    .{ .rows = 2, .n = 1, .k = 12 }, // r8 path: 2 rows with complete >= 2 > top=1
};

const mixed_mag_witness_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 1, .k = 8 }, // r1 path: mixed-magnitude BF16 query [2^61, 2^-80, 0...]
    .{ .rows = 2, .n = 1, .k = 12 }, // r8 path: mixed-magnitude BF16 query across 2 rows
};

const Fns = struct {
    pool_bf16: cuda.Function,
    scores_bf16: cuda.Function,
    select_bf16: cuda.Function,
    pool_i8: cuda.Function,
    scores_r1: cuda.Function,
    scores_r8: cuda.Function,
    scores_gen: cuda.Function,
    compact: cuda.Function,
    rescore: cuda.Function,
    finalize: cuda.Function,
    ctl_zero: cuda.Function,
    ctl_skip: cuda.Function,
};

fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7f80_0000) == 0x7f80_0000 and (bits & 0x007f_ffff) != 0) return @intCast((bits >> 16) | 0x0040);
    const lsb: u32 = (bits >> 16) & 1;
    const rounded: u32 = bits +% (0x7fff +% lsb);
    return @intCast(rounded >> 16);
}

fn cdiv(a: usize, b: usize) usize {
    return (a + b - 1) / b;
}

fn launch3d(f: cuda.Function, s: cuda.Stream, gx: u32, gy: u32, gz: u32, bx: u32, a: *cuda.Args) !void {
    try cuda.launch.launch(f, .{ .grid = .{ .x = gx, .y = gy, .z = gz }, .block = .{ .x = bx } }, s, a);
}

fn addInt(a: *cuda.Args, v: usize) void {
    a.add(@as(c_int, @intCast(v)));
}

pub const Fixture = struct {
    rig: rig_.Rig,
    fns: Fns,
    ctl: Ctl,
    ratio: usize = default_ratio,
    top_k: usize = default_top_k,
    overflow_witness: bool = false,
    mixed_mag_witness: bool = false,
    rows: usize = 0,
    seq_len: usize = 0,
    hi: usize = 4,
    nb: usize = 0,
    pos0_zero: u64 = 0,
    pos0_run: u64 = 0,
    ikc: u64 = 0,
    iq: u64 = 0,
    w: u64 = 0,
    inv: u64 = 0,
    // Auxiliary device buffers (not part of rig.outputBytes)
    scratch_bufs: [10]?cuda.DeviceBuffer = @splat(null),
    // Output buffers owned by rig (concatenated by rig.outputBytes: ids || nkr || spr)
    ids_out: u64 = 0,
    nkr_out: u64 = 0,
    spr_out: u64 = 0,
    want: []u8 = &.{},

    fn freeScratch(self: *Fixture) void {
        for (&self.scratch_bufs) |*opt| {
            if (opt.*) |*b| b.free();
            opt.* = null;
        }
    }

    pub fn deinit(self: *Fixture) void {
        self.freeScratch();
        self.rig.gpu.gpa.free(self.want);
        self.rig.deinit();
    }

    fn idw(self: *const Fixture) usize {
        return self.top_k * self.ratio + self.ratio;
    }

    pub fn kernel(self: *Fixture) g.Kernel {
        const name: []const u8 = switch (self.ctl) {
            .none => if (self.overflow_witness)
                "cuda flashnext_qsa_int8 finite BF16 FP32 FMA overflow witness"
            else if (self.mixed_mag_witness)
                "cuda flashnext_qsa_int8 mixed-magnitude BF16 query norm witness"
            else if (self.ratio == default_ratio)
                "cuda flashnext_qsa_int8 0-ULP two-pass selector (160 B/block)"
            else if (self.ratio == 512)
                "cuda flashnext_qsa_int8 wide ratio=512 tail (>256 finalize threads)"
            else
                "cuda flashnext_qsa_int8 wide ratio=1024 tail (max Qwen4 ratio)",
            .zero_bound => "control: cuda flashnext_qsa_int8 zero error bound (must fail)",
            .skip_rescore => "control: cuda flashnext_qsa_int8 skip BF16 rescore (must fail)",
        };
        return .{
            .spec = .{
                .name = name,
                .accum = .none,
                .depth = struct {
                    fn d(_: c.Shape) usize {
                        return 0;
                    }
                }.d,
                .out = .raw,
                .nan = .{ .stated = "fail-closed on non-finite query/key; output ids/nkr/spr bit-identical to BF16 fn_qsa_scores + fn_qsa_select" },
                .replaces = "fn_qsa_scores + fn_qsa_select",
                .served = if (self.ctl != .none)
                    &ctl_shapes
                else if (self.overflow_witness)
                    &overflow_witness_shapes
                else if (self.mixed_mag_witness)
                    &mixed_mag_witness_shapes
                else if (self.ratio == 512)
                    &wide_ratio_512_shapes
                else if (self.ratio == 1024)
                    &wide_ratio_1024_shapes
                else
                    &qsa_shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.ctl == .none) null else .shapes,
        };
    }

    const vt = g.hooks(Fixture);

    fn allocAux(self: *Fixture, slot: usize, bytes: usize) !u64 {
        const b = try cuda.DeviceBuffer.alloc(self.rig.gpu.d, @max(bytes, 16));
        self.scratch_bufs[slot] = b;
        return b.ptr;
    }

    pub fn prepare(self: *Fixture, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (self.ctl != .none and shape.rows != 1) return false;
        self.freeScratch();
        self.rig.reset();
        const a = self.rig.gpu.gpa;
        a.free(self.want);
        self.want = &.{};

        self.rows = shape.rows;
        self.seq_len = shape.k;
        self.hi = 4;
        self.nb = cdiv(self.seq_len, self.ratio);
        const pos0_h: i32 = @intCast(self.seq_len - self.rows);
        const zero_h: i32 = 0;

        var prng = std.Random.DefaultPrng.init(seed ^ (@as(u64, self.seq_len) << 17) ^ self.rows);
        const rng = prng.random();
        const h_ikc = try a.alloc(u16, self.seq_len * di);
        defer a.free(h_ikc);
        const h_iq = try a.alloc(u16, self.rows * self.hi * di);
        defer a.free(h_iq);
        var h_w: [di]f32 = undefined;
        var h_inv: [half]f32 = undefined;
        for (0..di) |d| h_w[d] = 0.8 + 0.4 * @as(f32, @floatFromInt(d % 7)) / 6.0;
        for (0..half) |i| h_inv[i] = std.math.pow(f32, 10000.0, -2.0 * @as(f32, @floatFromInt(i)) / 128.0);

        const tight = self.ctl == .skip_rescore;
        for (0..self.seq_len) |t_idx| {
            const b = t_idx / self.ratio;
            const amp: f32 = if (tight) 0.02 else if (b < 16 or (b % 131 == 0)) 2.4 else 0.7;
            const bias: f32 = if (tight) 1.0 else 0.0;
            for (0..di) |d| {
                const v = (rng.float(f32) * 2.0 - 1.0) * amp + bias;
                h_ikc[t_idx * di + d] = f32ToBf16(v);
            }
        }
        if (self.ctl == .zero_bound and self.nb > self.top_k + 8) {
            // Adversarial block 512: quantized score < tau16 (zero-bound prunes -> RED), exact wins #1.
            for (0..di) |d| h_w[d] = 1.0;
            for (0..half) |i| h_inv[i] = 0.0; // zero RoPE angle so pooled key keeps channel alignment
            for (0..self.seq_len) |t_idx| {
                const b = t_idx / self.ratio;
                for (0..di) |d| {
                    var v: f32 = 0.0;
                    if (b < self.top_k) {
                        v = if (d >= 16 and d < 32) 1.0 else 0.0;
                    } else if (b == self.top_k) {
                        // After RMSNorm: d=0 sets scale so d=1..15 quantize to 0; exact beats tau16.
                        v = if (d == 0) 32.0 else if (d >= 1 and d < 16) 0.12 else if (d >= 16 and d < 32) 11.0 else 0.0;
                    }
                    h_ikc[t_idx * di + d] = f32ToBf16(v);
                }
            }
        }
        if (self.ctl == .none and self.nb > self.top_k + 4 and fill == .random) {
            for (1..4) |k_dup| {
                const dst = (self.top_k - 2 + k_dup) * self.ratio * di;
                const src = (self.top_k - 2) * self.ratio * di;
                @memcpy(h_ikc[dst .. dst + self.ratio * di], h_ikc[src .. src + self.ratio * di]);
            }
        }
        for (h_iq, 0..) |*x, idx| {
            if (self.ctl == .zero_bound) {
                const d = idx % di;
                // High weight on residual channels 1..15 (quantized to 0 on block 512), 0 on ch 0, +1 on 16..31.
                x.* = f32ToBf16(if (d >= 1 and d < 16) 40.0 else if (d >= 16 and d < 32) 1.0 else 0.0);
            } else {
                const v = if (tight) (rng.float(f32) * 0.5 + 0.5) else (rng.float(f32) * 2.0 - 1.0) * 1.2;
                x.* = f32ToBf16(v);
            }
        }
        if (self.overflow_witness) {
            for (0..di) |d| h_w[d] = 1.0;
            for (0..half) |i| h_inv[i] = 0.0;
            for (0..self.seq_len) |t_idx| {
                const b = t_idx / self.ratio;
                for (0..di) |d| {
                    var v: f32 = 0.0;
                    if (b == 0) {
                        v = if (d < 2) 3.984375 else if (d == 2) 8.0 else if (d == 3) 5.6875 else 0.0;
                    } else {
                        v = if (d == 0 or (d >= 2 and d < 33)) 2.0 else 0.0;
                    }
                    h_ikc[t_idx * di + d] = f32ToBf16(v);
                }
            }
            @memset(h_iq, 0);
            for (0..self.rows) |r_i| {
                h_iq[r_i * self.hi * di + 0] = 0x7e81;
                h_iq[r_i * self.hi * di + 1] = 0xfe81;
            }
        } else if (self.mixed_mag_witness) {
            @memset(h_iq, 0);
            for (0..self.rows) |r| {
                // BF16 2^61 (0x5e00) + BF16 2^-80 (0x1780): prescale 2^-76 must round upward to avoid 0-underflow.
                h_iq[(r * self.hi + 0) * di + 0] = 0x5e00;
                h_iq[(r * self.hi + 0) * di + 1] = 0x1780;
            }
        }
        if (fill == .nonfinite) {
            h_ikc[3 * di + 7] = 0x7fc0; // NaN key
            if (self.rows > 1) h_iq[di + 5] = 0x7f80; // +Inf query
        } else if (fill == .stress) {
            for (0..di) |d| h_ikc[0 * di + d] = 0x0001; // smallest BF16 subnormal
            h_ikc[4 * di + 0] = 0x7f7f; // max finite BF16
        }

        self.pos0_zero = try self.rig.input(std.mem.asBytes(&zero_h));
        self.pos0_run = try self.rig.input(std.mem.asBytes(&pos0_h));
        self.ikc = try self.rig.input(std.mem.sliceAsBytes(h_ikc));
        self.iq = try self.rig.input(std.mem.sliceAsBytes(h_iq));
        self.w = try self.rig.input(std.mem.sliceAsBytes(&h_w));
        self.inv = try self.rig.input(std.mem.sliceAsBytes(&h_inv));

        const sub_rows: usize = @min(self.rows, 8);
        const pooled_bf16 = try self.allocAux(0, self.nb * di * 2);
        const pooled_i8 = try self.allocAux(1, self.nb * block_bytes);
        const sc_bf16 = try self.allocAux(2, self.rows * self.nb * 4);
        _ = try self.allocAux(3, self.rows * self.nb * 4); // packed_i8
        _ = try self.allocAux(4, self.rows * 4); // row_nf
        _ = try self.allocAux(5, sub_rows * self.nb * 4); // cand_ids
        _ = try self.allocAux(6, sub_rows * self.nb * 4); // cand_sc
        _ = try self.allocAux(7, sub_rows * 4); // cand_n
        const ids_base = try self.allocAux(8, self.rows * self.idw() * 4);
        const nkr_spr_base = try self.allocAux(9, self.rows * 8);

        try self.scratch_bufs[4].?.fill8(0, self.rig.s.handle);
        try self.scratch_bufs[8].?.fill8(0, self.rig.s.handle);
        try self.scratch_bufs[9].?.fill8(0, self.rig.s.handle);

        self.ids_out = try self.rig.output(self.rows * self.idw() * 4);
        self.nkr_out = try self.rig.output(self.rows * 4);
        self.spr_out = try self.rig.output(self.rows * 4);
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.ids_out, .len = self.rows * self.idw() * 4 }).fill8(0, self.rig.s.handle);

        const pool_blocks: u32 = @intCast(self.seq_len / self.ratio + 2);
        var pa: cuda.Args = .{};
        pa.add(self.ikc);
        pa.add(pooled_bf16);
        pa.add(self.pos0_zero);
        pa.add(self.w);
        pa.add(self.inv);
        pa.add(@as(f32, 1e-6));
        addInt(&pa, self.seq_len);
        addInt(&pa, di);
        addInt(&pa, half);
        addInt(&pa, self.ratio);
        try launch3d(self.fns.pool_bf16, self.rig.s, pool_blocks, 1, 1, 128, &pa);

        var pi: cuda.Args = .{};
        pi.add(self.ikc);
        pi.add(pooled_i8);
        pi.add(self.pos0_zero);
        pi.add(self.w);
        pi.add(self.inv);
        pi.add(@as(f32, 1e-6));
        addInt(&pi, self.seq_len);
        addInt(&pi, half);
        addInt(&pi, self.ratio);
        try launch3d(self.fns.pool_i8, self.rig.s, pool_blocks, 1, 1, 128, &pi);

        // Run exact BF16 reference oracle on GPU (fn_qsa_scores + fn_qsa_select)
        var sa: cuda.Args = .{};
        sa.add(self.iq);
        sa.add(pooled_bf16);
        sa.add(self.pos0_run);
        sa.add(sc_bf16);
        addInt(&sa, self.nb);
        addInt(&sa, self.hi);
        addInt(&sa, self.ratio);
        addInt(&sa, self.top_k);
        try launch3d(self.fns.scores_bf16, self.rig.s, @intCast(self.rows), @intCast(cdiv(self.nb, 64)), 1, 256, &sa);

        const nkr_base = nkr_spr_base;
        const spr_base = nkr_spr_base + self.rows * 4;
        var sla: cuda.Args = .{};
        sla.add(sc_bf16);
        sla.add(self.pos0_run);
        sla.add(ids_base);
        sla.add(nkr_base);
        sla.add(spr_base);
        addInt(&sla, self.nb);
        addInt(&sla, self.idw());
        addInt(&sla, self.top_k);
        addInt(&sla, self.ratio);
        try launch3d(self.fns.select_bf16, self.rig.s, @intCast(self.rows), 1, 1, 1024, &sla);
        try self.rig.s.synchronize();

        // Capture exact concatenated baseline bytes matching rig.outputBytes(): [ids || nkr || spr]
        const ids_bytes = self.rows * self.idw() * 4;
        const meta_bytes = self.rows * 4;
        self.want = try a.alloc(u8, ids_bytes + 2 * meta_bytes);
        try cuda.memory.download(self.rig.gpu.d, ids_base, self.want[0..ids_bytes]);
        try cuda.memory.download(self.rig.gpu.d, nkr_base, self.want[ids_bytes .. ids_bytes + meta_bytes]);
        try cuda.memory.download(self.rig.gpu.d, spr_base, self.want[ids_bytes + meta_bytes ..]);
        return true;
    }

    pub fn run(self: *Fixture) !void {
        const pooled_i8 = self.scratch_bufs[1].?.ptr;
        const packed_i8 = self.scratch_bufs[3].?.ptr;
        const row_nf = self.scratch_bufs[4].?.ptr;
        const cand_ids = self.scratch_bufs[5].?.ptr;
        const cand_sc = self.scratch_bufs[6].?.ptr;
        const cand_n = self.scratch_bufs[7].?.ptr;

        // Zero ids_out before each repeat so dense-mode unwritten slots match baseline
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.ids_out, .len = self.rows * self.idw() * 4 }).fill8(0, self.rig.s.handle);

        var sc: cuda.Args = .{};
        sc.add(self.iq);
        sc.add(pooled_i8);
        sc.add(self.pos0_run);
        sc.add(packed_i8);
        sc.add(row_nf);
        addInt(&sc, self.nb);
        addInt(&sc, self.ratio);
        addInt(&sc, self.top_k);
        addInt(&sc, self.rows);
        if (self.ctl == .zero_bound) {
            try launch3d(self.fns.ctl_zero, self.rig.s, 1, @intCast(cdiv(self.nb, 128)), 1, 256, &sc);
        } else if (self.rows == 1) {
            try launch3d(self.fns.scores_r1, self.rig.s, 1, @intCast(cdiv(self.nb, 128)), 1, 256, &sc);
        } else {
            try launch3d(self.fns.scores_r8, self.rig.s, @intCast(cdiv(self.rows, 8)), @intCast(cdiv(self.nb, 256)), 1, 256, &sc);
        }

        var r0: usize = 0;
        while (r0 < self.rows) : (r0 += 8) {
            const sm: usize = @min(8, self.rows - r0);
            var ca: cuda.Args = .{};
            ca.add(packed_i8);
            ca.add(self.pos0_run);
            ca.add(row_nf);
            ca.add(cand_ids);
            ca.add(cand_n);
            ca.add(self.nkr_out);
            ca.add(self.spr_out);
            addInt(&ca, self.nb);
            addInt(&ca, self.top_k);
            addInt(&ca, self.ratio);
            addInt(&ca, r0);
            try launch3d(self.fns.compact, self.rig.s, @intCast(sm), 1, 1, 1024, &ca);

            var ra: cuda.Args = .{};
            ra.add(self.iq);
            ra.add(self.ikc);
            ra.add(self.w);
            ra.add(self.inv);
            ra.add(@as(f32, 1e-6));
            ra.add(cand_ids);
            ra.add(cand_n);
            ra.add(cand_sc);
            addInt(&ra, self.nb);
            addInt(&ra, self.hi);
            addInt(&ra, half);
            addInt(&ra, self.ratio);
            addInt(&ra, r0);
            try launch3d(self.fns.rescore, self.rig.s, @intCast(sm), @intCast(@min(self.nb, 256)), 1, 128, &ra);

            var fa: cuda.Args = .{};
            fa.add(packed_i8);
            fa.add(cand_ids);
            fa.add(cand_sc);
            fa.add(cand_n);
            fa.add(self.pos0_run);
            fa.add(row_nf);
            fa.add(self.ids_out);
            fa.add(self.nkr_out);
            fa.add(self.spr_out);
            addInt(&fa, self.nb);
            addInt(&fa, self.idw());
            addInt(&fa, self.top_k);
            addInt(&fa, self.ratio);
            addInt(&fa, r0);
            const fin = if (self.ctl == .skip_rescore) self.fns.ctl_skip else self.fns.finalize;
            try launch3d(fin, self.rig.s, @intCast(sm), 1, 1, 256, &fa);
        }
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Fixture) usize {
        return self.want.len;
    }

    pub fn reference(self: *Fixture, want: []f64, mag: []f64) !void {
        for (want, mag, self.want) |*w, *m, byte| {
            w.* = @floatFromInt(byte);
            m.* = 0;
        }
    }

    pub fn replaced(self: *Fixture) ![]const u8 {
        return self.want;
    }

    pub fn check(self: *Fixture, _: g.Gate) !?[]const u8 {
        if (!try self.rig.intact()) return "flashnext_qsa_int8 changed a buffer guard";
        const got = try self.rig.outputBytes();
        if (got.len != self.want.len or !std.mem.eql(u8, got, self.want)) return "flashnext_qsa_int8 output differs from BF16 baseline";
        return null;
    }
};

fn checkLiveLimits(gpu: check.Gpu, mod: cuda.Module) !usize {
    const registry = core.contract.registry;
    const limits = core.contract.limits;
    const cap = try gpu.d.currentCapability();
    var problems: usize = 0;
    var checked: usize = 0;
    for (registry.all_cuda) |r| {
        if (!std.mem.eql(u8, r.launch.image, "flashnext_qsa_int8")) continue;
        checked += 1;
        const sym_z = try gpu.gpa.allocSentinel(u8, r.launch.symbol.len, 0);
        defer gpu.gpa.free(sym_z);
        @memcpy(sym_z, r.launch.symbol);
        const f = try mod.function(sym_z);
        const regs: u32 = @intCast(try f.attribute(.num_regs));
        const static_smem: u32 = @intCast(try f.attribute(.shared_size_bytes));
        const max_thr: u32 = @intCast(try f.attribute(.max_threads_per_block));
        const u: limits.Usage = .{ .regs = regs, .static = static_smem, .bound = max_thr };
        for (limits.sms, 0..) |sm, idx| {
            if (sm.sm != cap) continue;
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(gpu.gpa);
            const bad = try limits.cuda(r.launch, u, sm, &out, gpu.gpa);
            const rec = r.usage[idx];
            const match = u.regs == rec.regs and u.static == rec.static and u.bound == rec.bound;
            if (bad != 0 or !match) problems += 1;
            std.debug.print("{s} live sm_{d} {s}: regs={d} (rec {d}) smem={d} (rec {d}) bound={d}\n", .{
                if (bad == 0 and match) "PASS" else "FAIL",
                cap,
                r.launch.symbol,
                u.regs,
                rec.regs,
                u.static,
                rec.static,
                u.bound,
            });
        }
    }
    if (checked != 12) problems += 1;
    return problems;
}

/// Run flashnext_qsa_int8.cu + 2 planted fault controls through Gates 1-4 and live Gate 5 limits.
pub fn run(gpu: check.Gpu, _: []const [:0]const u8) !void {
    const a = gpu.gpa;
    const cap = try gpu.d.currentCapability();
    if (cap < 80) {
        std.debug.print("N/A  flashnext_qsa_int8: requires sm_80 or later (got sm_{d})\n", .{cap});
        return;
    }
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var attn_mod = try cuda.Module.load(gpu.d, cuda.kernels.flashnext_attn);
    defer attn_mod.unload();
    var batch_mod = try cuda.Module.load(gpu.d, cuda.kernels.flashnext_batch);
    defer batch_mod.unload();
    var i8_mod = try cuda.Module.load(gpu.d, cuda.kernels.flashnext_qsa_int8);
    defer i8_mod.unload();

    const fns: Fns = .{
        .pool_bf16 = try attn_mod.function("fn_qsa_pool"),
        .scores_bf16 = try attn_mod.function("fn_qsa_scores"),
        .select_bf16 = try batch_mod.function("fn_qsa_select"),
        .pool_i8 = try i8_mod.function("fn_qsa_pool_int8"),
        .scores_r1 = try i8_mod.function("fn_qsa_int8_scores_r1"),
        .scores_r8 = try i8_mod.function("fn_qsa_int8_scores_r8"),
        .scores_gen = try i8_mod.function("fn_qsa_int8_scores_gen"),
        .compact = try i8_mod.function("fn_qsa_int8_compact"),
        .rescore = try i8_mod.function("fn_qsa_int8_rescore"),
        .finalize = try i8_mod.function("fn_qsa_int8_finalize"),
        .ctl_zero = try i8_mod.function("fn_qsa_int8_scores_ctl_zero"),
        .ctl_skip = try i8_mod.function("fn_qsa_int8_finalize_ctl_skip"),
    };

    var fixtures = [_]Fixture{
        .{ .rig = .{ .gpu = gpu, .s = s }, .fns = fns, .ctl = .none },
        .{ .rig = .{ .gpu = gpu, .s = s }, .fns = fns, .ctl = .none, .ratio = 512, .top_k = 2 },
        .{ .rig = .{ .gpu = gpu, .s = s }, .fns = fns, .ctl = .none, .ratio = 1024, .top_k = 2 },
        .{ .rig = .{ .gpu = gpu, .s = s }, .fns = fns, .ctl = .none, .ratio = 4, .top_k = 1, .overflow_witness = true },
        .{ .rig = .{ .gpu = gpu, .s = s }, .fns = fns, .ctl = .none, .ratio = 4, .top_k = 1, .mixed_mag_witness = true },
        .{ .rig = .{ .gpu = gpu, .s = s }, .fns = fns, .ctl = .zero_bound },
        .{ .rig = .{ .gpu = gpu, .s = s }, .fns = fns, .ctl = .skip_rescore },
    };
    defer for (&fixtures) |*f| f.deinit();

    var list: std.ArrayList(g.Kernel) = .empty;
    defer list.deinit(a);
    for (&fixtures) |*f| try list.append(a, f.kernel());

    var t: g.Tally = .{};
    try g.runAll(a, list.items, 0x12425_001, &t);
    const live_bad = try checkLiveLimits(gpu, i8_mod);
    try check.expect(
        t.problems() == 0 and live_bad == 0,
        "flashnext-qsa-int8-contract: {d} gate failures, {d} controls missed, {d} live limit problems",
        .{ t.failed, t.missed, live_bad },
    );
    std.debug.print("PASS flashnext-qsa-int8-contract: 0 failures, 2/2 planted controls RED, 12/12 live limits PASS\n", .{});
}
