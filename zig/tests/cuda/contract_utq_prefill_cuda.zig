//! Byte comparisons against the original per-pair and full-width Tensor Core prefill launches.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const Rig = @import("contract_rig.zig").Rig;
const c = core.contract.spec;
const g = core.contract.gates;
const utq = core.utq;
const uc = cuda.utq.Backend(utq);

const mixed_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 32, .k = 128 },
    .{ .rows = 63, .n = 96, .k = 256 },
    .{ .rows = 64, .n = 128, .k = 512 },
    .{ .rows = 65, .n = 160, .k = 128 },
    .{ .rows = 128, .n = 512, .k = 2048 },
    .{ .rows = 256, .n = 2048, .k = 512 },
};
const dense_shapes = [_]c.Shape{
    .{ .rows = 64, .n = 96, .k = 128 },
    .{ .rows = 65, .n = 160, .k = 256 },
    .{ .rows = 129, .n = 512, .k = 2048 },
    .{ .rows = 64, .n = 248320, .k = 2048 },
};

fn depth(s: c.Shape) usize {
    return s.k;
}

const Case = struct {
    rig: Rig,
    kernels: *const uc.Kernels,
    lut: u64,
    mixed: bool,
    control: bool,
    w: uc.DenseWeight = undefined,
    rows: u32 = 0,
    x: u64 = 0,
    tiles: u64 = 0,
    tile_count: u32 = 0,
    ref_tiles: u64 = 0,
    ref_count: u32 = 0,
    wrong_offsets: u64 = 0,
    scratch: u64 = 0,
    capacity: usize = 0,
    out: u64 = 0,
    base: u64 = 0,
    len: usize = 0,
    padded: std.ArrayList(u8) = .empty,

    const vt = g.hooks(Case);
    const col = 3;
    const pad = 7;

    fn kernel(self: *Case) g.Kernel {
        const mixed_name = if (self.control) "control: utq_prefill_mixed_bf16 wrong offset" else "utq utq_prefill_mixed_bf16";
        const dense_name = if (self.control) "control: utq dense strips shifted column" else "utq dense prefill N strips";
        return .{
            .spec = .{
                .name = if (self.mixed) mixed_name else dense_name,
                .accum = .none,
                .depth = depth,
                .out = .raw,
                .nan = .{ .stated = "Tensor Core prefill matches the original launch byte for byte" },
                .replaces = if (self.mixed) "per-rate utq_pre_bf16" else "full-width utq_pre_bf16",
                .served = if (self.mixed) &mixed_shapes else &dense_shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        const n: u32 = @intCast(shape.n);
        const k: u32 = @intCast(shape.k);
        const experts = if (self.mixed) @as(usize, uc.valid_pairs.len + 1) else 1;
        const first = uc.valid_pairs[uc.valid_pairs.len - 1];
        self.w = .{
            .words = 0,
            .scales = 0,
            .signs = 0,
            .lut_i8 = self.lut + first.cb.offset(),
            .n = n,
            .k = k,
            .eff_n = n,
            .eff_k = k,
            .bpw_x2 = first.bpw_x2,
            .codebook = first.cb,
            .num_experts = @intCast(experts),
            .signs_shared = true,
        };
        var words_len: usize = 0;
        self.rows = 0;
        if (self.mixed) {
            var codes: [uc.valid_pairs.len + 1]u8 = undefined;
            var offsets: [codes.len]u64 = undefined;
            var schedule: std.ArrayList(uc.ExpertTile) = .empty;
            defer schedule.deinit(a);
            for (&codes, &offsets, 0..) |*code, *off, e| {
                const pair = if (e == 0) first else uc.valid_pairs[e - 1];
                code.* = (@backingInt(pair.cb) << 4) | pair.bpw_x2;
                off.* = words_len;
                words_len += (shape.n / 32) * (shape.k / 8) * utq.format.tileWords(pair.bpw_x2);
                var left = shape.rows + e % 3;
                while (left != 0) {
                    const take: u32 = @intCast(@min(left, 128));
                    try schedule.append(a, .{ .expert = @intCast(e), .m_start = self.rows, .m_cnt = take });
                    self.rows += take;
                    left -= take;
                }
            }
            // A padded tile must exit before reading its expert ID.
            try schedule.append(a, .{ .expert = 0xffffffff, .m_start = self.rows, .m_cnt = 0 });
            self.tile_count = @intCast(schedule.items.len);
            self.tiles = try self.rig.input(std.mem.sliceAsBytes(schedule.items));
            // Compare 128-row reuse against independent 64-row per-pair launches.
            var separate: std.ArrayList(uc.ExpertTile) = .empty;
            defer separate.deinit(a);
            for (schedule.items) |tile| {
                var half = tile;
                half.m_cnt = @min(64, tile.m_cnt);
                try separate.append(a, half);
                if (tile.m_cnt > 64) {
                    half.m_start += 64;
                    half.m_cnt = tile.m_cnt - 64;
                    try separate.append(a, half);
                }
            }
            self.ref_count = @intCast(separate.items.len);
            self.ref_tiles = try self.rig.input(std.mem.sliceAsBytes(separate.items));
            self.w.pair_mask = uc.supported_pair_mask;
            self.w.e_rate_cb = try self.rig.input(&codes);
            self.w.e_word_off = try self.rig.input(std.mem.asBytes(&offsets));
            if (self.control) {
                offsets[codes.len - 1] = 0;
                self.wrong_offsets = try self.rig.input(std.mem.asBytes(&offsets));
            }
            self.len = @as(usize, self.rows) * n * 4;
        } else {
            // The nonfinite gate requests eight rows. Exercise the first eligible strip batch there too.
            self.rows = @intCast(@max(64, shape.rows));
            words_len = (shape.n / 32) * (shape.k / 8) * utq.format.tileWords(first.bpw_x2);
            const strip: usize = if (n == 96) 32 else if (n == 160) 128 else if (n == 512) 96 else 8192;
            self.capacity = (strip + 1) * k * 2;
            self.scratch = try self.rig.scratch(self.capacity);
            self.len = self.rows * (shape.n + pad) * 2;
        }
        const words = try a.alloc(u32, words_len);
        defer a.free(words);
        r.bytes(std.mem.sliceAsBytes(words));
        self.w.words = try self.rig.input(std.mem.sliceAsBytes(words));
        const scales = try a.alloc(f32, experts * n);
        defer a.free(scales);
        for (scales) |*v| v.* = 0.02 + r.float(f32) * 0.04;
        self.w.scales = try self.rig.input(std.mem.sliceAsBytes(scales));
        const x = try a.alloc(u16, @as(usize, self.rows) * k);
        defer a.free(x);
        for (x) |*v| v.* = c.toBf16(r.float(f32) - 0.5);
        if (fill == .nonfinite) {
            x[0] = 0x7fc1;
            x[k] = 0x7f80;
            x[2 * k] = 0xff80;
        }
        self.x = try self.rig.input(std.mem.sliceAsBytes(x));
        self.out = try self.rig.output(self.len);
        self.base = try self.rig.scratch(self.len);
        return true;
    }

    pub fn run(self: *Case) !void {
        var w = self.w;
        if (self.mixed) {
            if (self.control) w.e_word_off = self.wrong_offsets;
            try self.kernels.launchMoePrefill(self.rig.s, w, self.x, self.tiles, self.out, self.tile_count);
        } else {
            const offset: u32 = if (self.control) col + 1 else col;
            try self.kernels.launchDenseWideStrided(self.rig.s, w, self.x, self.scratch, self.capacity, 0, self.out, self.rows, w.n + pad, offset);
        }
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *Case) ![]const u8 {
        const w = self.w;
        if (self.mixed) {
            for (uc.valid_pairs) |p| {
                try self.kernels.launchPrefillBf16(self.rig.s, p.cb, p.bpw_x2, w.words, w.scales, self.x, self.ref_tiles, self.base, self.lut + p.cb.offset(), w.n, w.k, self.ref_count, 0, 0, w.e_rate_cb, w.e_word_off);
            }
            return self.rig.bytes(self.base, self.len);
        }
        try self.kernels.launchPrefillBf16(self.rig.s, w.codebook, w.bpw_x2, w.words, w.scales, self.x, 0, 0, w.lut_i8, w.n, w.k, (self.rows + 63) / 64, self.base, self.rows, 0, 0);
        const row = w.n * 2;
        const reference_bytes = try self.rig.bytes(self.base, row * self.rows);
        try self.padded.resize(self.rig.gpu.gpa, self.len);
        @memset(self.padded.items, 0xff);
        for (0..self.rows) |m| {
            const start = m * (row + 2 * pad) + 2 * col;
            @memcpy(self.padded.items[start..][0..row], reference_bytes[m * row ..][0..row]);
        }
        return self.padded.items;
    }

    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        if (!std.mem.eql(u8, try self.rig.outputBytes(), try self.replaced())) return "prefill changed bytes";
        return null;
    }

    pub fn count(self: *Case) usize {
        return self.len;
    }

    pub fn reference(_: *Case, _: []f64, _: []f64) !void {
        return error.NoFloat64Reference;
    }
};

pub const Cases = struct {
    cases: [4]Case = undefined,

    pub fn append(self: *Cases, a: std.mem.Allocator, out: *std.ArrayList(g.Kernel), rig: Rig, kernels: *const uc.Kernels, lut: u64) !void {
        for (&self.cases, 0..) |*case, i| {
            case.* = .{ .rig = rig, .kernels = kernels, .lut = lut, .mixed = i < 2, .control = i % 2 == 1 };
            try out.append(a, case.kernel());
        }
    }

    pub fn deinit(self: *Cases) void {
        for (&self.cases) |*case| {
            case.padded.deinit(case.rig.gpu.gpa);
            case.rig.deinit();
        }
    }
};
