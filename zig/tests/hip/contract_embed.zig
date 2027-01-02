//! The unquantized embedding gather under the contract on HIP: tf_embed_dense on BF16 and fp32 tables, two controls.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const kit = @import("contract_kit.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const bf16 = core.quant.convert.bf16;

pub fn checkedHooks(comptime T: type) g.VTable {
    var hooks = g.hooks(T);
    hooks.release = null;
    return hooks;
}

/// The tables a gather reads; the controls read a BF16 table the next row down, or as fp16.
pub const Which = enum { bf16_table, f32_table, mapped_f32_table, wrong_row, wrong_kind };

const vocab = 4099;

fn none(_: c.Shape) usize {
    return 0;
}

const rule = "a NaN stays a NaN; infinities and finite values round once to the output's type, to nearest even";

pub const FailureKind = enum { candidate_output_poison, baseline_output_poison, placement_parity, table_oracle, guard_corruption, input_mutation, nonfinite };
pub const Validation = union(enum) {
    pass,
    fail: struct { kind: FailureKind, message: []const u8 },
};
pub fn failure(buffer: *[192]u8, kind: FailureKind, comptime fmt: []const u8, args: anytype) !Validation {
    return .{ .fail = .{ .kind = kind, .message = try std.fmt.bufPrint(buffer, fmt, args) } };
}

/// Retains the first output for each of two production input patterns.
pub const PatternOutputs = struct {
    storage: []u8,
    len: usize,
    seen: [2]bool = .{ false, false },

    pub fn init(a: std.mem.Allocator, len: usize) !PatternOutputs {
        return .{ .storage = try a.alloc(u8, try std.math.mul(usize, len, 2)), .len = len };
    }

    pub fn deinit(self: *PatternOutputs, a: std.mem.Allocator) void {
        a.free(self.storage);
    }

    pub fn snapshot(self: *PatternOutputs, pattern: usize) []u8 {
        return self.storage[pattern * self.len ..][0..self.len];
    }

    pub fn observe(self: *PatternOutputs, pattern: usize, output: []const u8) bool {
        if (pattern >= self.seen.len or output.len != self.len) return false;
        const first = self.snapshot(pattern);
        if (!self.seen[pattern]) {
            @memcpy(first, output);
            self.seen[pattern] = true;
            return true;
        }
        return std.mem.eql(u8, first, output);
    }
};

pub fn failedAs(result: Validation, expected: FailureKind) bool {
    return switch (result) {
        .pass => false,
        .fail => |problem| problem.kind == expected,
    };
}

/// Rows a prompt pass gathers at Clef-Flash's width: one, a fill's piece, a chunk and a prefill step; and a narrow one.
const served = [_]c.Shape{
    .{ .rows = 1, .n = 4096, .k = 0 },
    .{ .rows = 512, .n = 4096, .k = 0 },
    .{ .rows = 1024, .n = 4096, .k = 0 },
    .{ .rows = 2048, .n = 4096, .k = 0 },
    .{ .rows = 7, .n = 1024, .k = 0 },
};
const mapped_served = [_]c.Shape{ .{ .rows = 1, .n = 64, .k = 0 }, .{ .rows = 4, .n = 1024, .k = 0 } };
/// Keep repeat and non-finite gates small; the shape gate still exercises the production table width.
const mapped_production = [_]c.Shape{
    .{ .rows = 1, .n = 64, .k = 0 },
    .{ .rows = 1, .n = 1024, .k = 0 },
    .{ .rows = 4, .n = 1024, .k = 0 },
    .{ .rows = 128, .n = 1024, .k = 0 },
};

const gather_candidate_poison: u16 = 0xffff;
const gather_resident_poison: u16 = 0x7fff;
const gather_alternate_poison: u16 = gather_resident_poison;

pub fn fillWordPoison(bytes: []u8, bits: u16) void {
    for (0..bytes.len / 2) |i| std.mem.writeInt(u16, bytes[2 * i ..][0..2], bits, .little);
}

pub fn hasWordPoison(bytes: []const u8, bits: u16) bool {
    for (0..bytes.len / 2) |i| {
        if (std.mem.readInt(u16, bytes[2 * i ..][0..2], .little) == bits) return true;
    }
    return false;
}

pub fn spec(w: Which, production: bool) c.Spec {
    const name = switch (w) {
        .bf16_table => "hip tf_embed_dense (bf16 table)",
        .f32_table => "hip tf_embed_dense (fp32 table)",
        .mapped_f32_table => "hip tf_embed_dense (mapped fp32 table)",
        .wrong_row => "control: tf_embed_dense gathers the next row",
        .wrong_kind => "control: tf_embed_dense reads a bf16 table as fp16",
    };
    return .{
        .name = name,
        .accum = .none,
        .depth = none,
        .out = .raw,
        .replaces = if (w == .f32_table) "tf_embed_dense before its table kind" else null,
        .nan = .{ .stated = rule },
        .served = if (w == .mapped_f32_table) (if (production) &mapped_production else &mapped_served) else &served,
    };
}

/// shape.rows ids into a table of `vocab` rows of shape.n values: each output row a table row in the activation kind.
pub const Embed = struct {
    rig: rig_.Rig,
    l: *const hip.Launcher,
    /// The gather before its table kind, from the controls' code object: the fp32 table's baseline.
    base: hip.Function,
    which: Which,
    production: bool,
    k: kit.Kind,
    fill: g.Fill = .random,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = undefined,
    table: []f32 = &.{},
    table_vocab: usize = vocab,
    ids: []i32 = &.{},
    base_ids: []i32 = &.{},
    tab: u64 = 0,
    device_tab: u64 = 0,
    ids_dev: u64 = 0,
    next_dev: u64 = 0,
    out: u64 = 0,
    base_out: u64 = 0,
    candidate_poison: []u8 = &.{},
    resident_poison: []u8 = &.{},
    candidate_poison_bits: u16 = gather_candidate_poison,
    resident_poison_bits: u16 = gather_resident_poison,
    msg: [192]u8 = undefined,

    pub fn init(a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher, ctl: hip.Module, w: Which, production: bool) !Embed {
        const base = try ctl.function("tf_base_embed_dense");
        return .{ .rig = .{ .a = a, .r = rt, .s = s }, .l = l, .base = base, .which = w, .production = production, .k = if (production) .bf16 else kit.act(), .arena = .init(a) };
    }

    pub fn deinit(self: *Embed) void {
        self.rig.deinit();
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn deinitChecked(self: *Embed) hip.Error!void {
        try self.rig.deinitChecked();
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn kernel(self: *Embed) g.Kernel {
        const control: ?g.Gate = if (self.which == .wrong_row or self.which == .wrong_kind) .shapes else null;
        return .{ .spec = spec(self.which, self.production), .ctx = self, .vt = &vt, .control = control };
    }

    const vt = g.hooks(Embed);
    const checked_vt = checkedHooks(Embed);

    pub fn kernelCheckedCleanup(self: *Embed) g.Kernel {
        return .{ .spec = spec(self.which, self.production), .ctx = self, .vt = &checked_vt };
    }

    fn bf16Table(self: *const Embed) bool {
        return self.which != .f32_table and self.which != .mapped_f32_table;
    }

    fn outSize(self: *const Embed) usize {
        return kit.size(self.k);
    }

    fn mapped(self: *const Embed) bool {
        return self.which == .mapped_f32_table;
    }

    /// Values over forty binades, exact in the table's type; non-finite fills plant NaN, infinities and bf16's edges.
    pub fn prepare(self: *Embed, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0) return false;
        try self.rig.resetChecked();
        _ = self.arena.reset(.retain_capacity);
        self.shape = shape;
        self.fill = fill;
        const production_shape = self.which == .mapped_f32_table and self.production and shape.n == 1024;
        self.table_vocab = if (production_shape) 151936 else vocab;
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.table = try a.alloc(f32, try std.math.mul(usize, self.table_vocab, shape.n));
        for (self.table) |*v| {
            const x: f32 = @floatCast(rng.floatNorm(f64) * std.math.pow(f64, 2, @floatFromInt(rng.intRangeAtMost(i32, -20, 20))));
            v.* = if (self.bf16Table()) c.fromBf16(bf16(x)) else x;
        }
        if (production_shape) self.table[(self.table_vocab - 1) * shape.n] = 1;
        self.ids = try a.alloc(i32, shape.rows);
        for (self.ids, 0..) |*id, r| id.* = switch (r) {
            0 => @intCast(self.table_vocab - 1),
            1 => 0,
            2 => @intCast(self.table_vocab - 1),
            else => @intCast((r * 7919) % self.table_vocab),
        };
        self.base_ids = try a.dupe(i32, self.ids);
        if (fill == .nonfinite) {
            const planted = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32), 3.4e38, 1e-39 };
            const planted_n: usize = if (self.bf16Table()) 3 else planted.len;
            for (planted[0..planted_n], 0..) |v, j| {
                const row: usize = @intCast(self.ids[j % shape.rows]);
                self.table[row * shape.n + (j * 37) % shape.n] = v;
            }
        }
        const bytes = if (self.bf16Table()) blk: {
            const data = try a.alloc(u8, try std.math.mul(usize, self.table.len, 2));
            for (self.table, 0..) |v, i| kit.put(.bf16, data, i, v);
            break :blk data;
        } else std.mem.sliceAsBytes(self.table);
        self.device_tab = try self.rig.input(bytes);
        self.tab = if (self.which == .mapped_f32_table) try self.rig.mappedInput(bytes) else self.device_tab;
        self.ids_dev = try self.rig.input(std.mem.sliceAsBytes(self.ids));
        const next = try a.alloc(i32, shape.rows);
        for (next, self.ids) |*x, id| x.* = @mod(id + 1, @as(i32, @intCast(self.table_vocab)));
        self.next_dev = try self.rig.input(std.mem.sliceAsBytes(next));
        self.out = try self.rig.output(self.count());
        self.base_out = try self.rig.scratch(self.count());
        self.candidate_poison = try a.alloc(u8, self.count());
        self.resident_poison = try a.alloc(u8, self.count());
        self.candidate_poison_bits = gather_candidate_poison;
        self.resident_poison_bits = gather_resident_poison;
        fillWordPoison(self.candidate_poison, self.candidate_poison_bits);
        fillWordPoison(self.resident_poison, self.resident_poison_bits);
        return true;
    }

    pub fn run(self: *Embed) !void {
        if (self.production and self.fill == .random and self.table_vocab == 151936 and self.shape.rows == 128) {
            return self.productionRepeat();
        }
        try self.launchMapped();
        try self.rig.s.synchronize();
    }

    fn launchMapped(self: *Embed) !void {
        const s = self.shape;
        try self.rig.put(self.out, self.candidate_poison);
        const kind: c_int = switch (self.which) {
            .f32_table, .mapped_f32_table => 0,
            .wrong_kind => 1,
            else => 2,
        };
        const ids = if (self.which == .wrong_row) self.next_dev else self.ids_dev;
        try self.l.tf_embed_dense(@ptrFromInt(self.tab), kind, @ptrFromInt(ids), @intCast(s.rows), @intCast(s.n), @ptrFromInt(self.out), @backingInt(self.k), self.rig.s.handle);
    }

    /// Device-table baseline for mapped rows; otherwise the older fp32 gather.
    pub fn replaced(self: *Embed) ![]const u8 {
        const s = self.shape;
        if (self.which == .mapped_f32_table) {
            try self.rig.put(self.base_out, self.resident_poison);
            try self.l.tf_embed_dense(@ptrFromInt(self.device_tab), 0, @ptrFromInt(self.ids_dev), @intCast(s.rows), @intCast(s.n), @ptrFromInt(self.base_out), @backingInt(self.k), self.rig.s.handle);
            return self.rig.bytes(self.base_out, self.count());
        }
        var args: hip.launch.Args = .{};
        try args.add(self.tab);
        try args.add(self.ids_dev);
        try args.add(@as(c_int, @intCast(s.rows)));
        try args.add(@as(c_int, @intCast(s.n)));
        try args.add(self.base_out);
        try args.add(@as(c_int, @backingInt(self.k)));
        const total = s.rows * s.n;
        const cfg: hip.launch.Config = .{ .grid = .{ .x = @intCast((total + 255) / 256) }, .block = .{ .x = 256 } };
        try hip.launch.launch(self.base, cfg, self.rig.s, &args);
        return self.rig.bytes(self.base_out, self.count());
    }

    fn productionRepeat(self: *Embed) !void {
        var outputs = try PatternOutputs.init(self.rig.a, self.count());
        defer outputs.deinit(self.rig.a);
        for (0..5) |pass| {
            const pattern = pass % 2;
            self.candidate_poison_bits = if (pass % 2 == 0) gather_candidate_poison else gather_alternate_poison;
            self.resident_poison_bits = if (pass % 2 == 0) gather_resident_poison else gather_candidate_poison;
            fillWordPoison(self.candidate_poison, self.candidate_poison_bits);
            fillWordPoison(self.resident_poison, self.resident_poison_bits);
            for (self.ids, self.base_ids) |*id, base| {
                const delta: usize = if (pass % 2 == 0) 0 else 7919;
                id.* = @intCast((@as(usize, @intCast(base)) + delta) % self.table_vocab);
            }
            try self.rig.put(self.ids_dev, std.mem.sliceAsBytes(self.ids));
            try self.launchMapped();
            const got = try self.rig.bytes(self.out, self.count());
            if (hasWordPoison(got, self.candidate_poison_bits)) return error.ProductionGatherOutputUnwritten;
            if (!outputs.observe(pattern, got)) return error.ProductionGatherRepeatability;
            if (!self.matchesTable(got)) return error.ProductionGatherOracle;
            const want = try self.replaced();
            if (hasWordPoison(want, self.resident_poison_bits) or !std.mem.eql(u8, outputs.snapshot(pattern), want))
                return error.ProductionGatherParity;
            if (!try self.rig.deviceInputIntact(self.ids_dev, std.mem.sliceAsBytes(self.ids)))
                return error.ProductionGatherIdsModified;
        }
        @memcpy(self.ids, self.base_ids);
        try self.rig.put(self.ids_dev, std.mem.sliceAsBytes(self.ids));
        try self.productionInputsIntact();
        try self.productionControls();
        try self.launchMapped();
        try self.rig.s.synchronize();
    }

    fn productionInputsIntact(self: *Embed) !void {
        if (!self.rig.mappedInputIntact(0, std.mem.sliceAsBytes(self.table))) return error.MappedEmbeddingModified;
        if (!try self.rig.deviceInputIntact(self.device_tab, std.mem.sliceAsBytes(self.table))) return error.DeviceEmbeddingModified;
        if (!try self.rig.guardsIntact()) return error.EmbeddingGuardCorrupt;
    }

    fn expectProductionCheckFailure(self: *Embed, expected: FailureKind) !void {
        if (!failedAs(try self.validate(.shapes), expected)) return error.ProductionNegativeControlMissed;
    }

    fn productionControls(self: *Embed) !void {
        const offset = rig_.guard + @as(usize, @intCast(self.base_ids[0])) * self.shape.n * 4;
        const weight = self.rig.mapped.items[0].buf.bytes[offset..][0..4];
        const saved = [4]u8{ weight[0], weight[1], weight[2], weight[3] };
        try self.rig.s.synchronize();
        std.mem.writeInt(u32, weight, 0, .little);
        try self.launchMapped();
        try self.rig.s.synchronize();
        try self.expectProductionCheckFailure(.placement_parity);
        try self.rig.s.synchronize();
        @memcpy(weight, &saved);

        try self.rig.put(self.out, self.candidate_poison);
        try self.expectProductionCheckFailure(.candidate_output_poison);
        try self.launchMapped();

        try self.rig.s.synchronize();
        self.rig.mapped.items[0].buf.bytes[0] ^= 1;
        try self.launchMapped();
        try self.rig.s.synchronize();
        try self.expectProductionCheckFailure(.guard_corruption);
        try self.rig.s.synchronize();
        self.rig.mapped.items[0].buf.bytes[0] ^= 1;
    }

    fn matchesTable(self: *const Embed, output: []const u8) bool {
        for (self.ids, 0..) |id, row| for (0..self.shape.n) |col| {
            const value = self.table[@as(usize, @intCast(id)) * self.shape.n + col];
            const got = kit.get(self.k, output, row * self.shape.n + col);
            const want = kit.round(self.k, value);
            if (std.math.isNan(value)) {
                if (!std.math.isNan(got)) return false;
            } else if (got != want or std.math.signbit(got) != std.math.signbit(want)) return false;
        };
        return true;
    }

    pub fn count(self: *Embed) usize {
        return self.shape.rows * self.shape.n * self.outSize();
    }

    pub fn reference(_: *Embed, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    /// Every output element against its table value rounded once to the output's kind, by the stated rule.
    pub fn check(self: *Embed, gate: g.Gate) !?[]const u8 {
        return switch (try self.validate(gate)) {
            .pass => null,
            .fail => |problem| problem.message,
        };
    }

    fn validate(self: *Embed, _: g.Gate) !Validation {
        const s = self.shape;
        var got = try self.rig.bytes(self.out, self.count());
        var saved: []u8 = &.{};
        defer if (saved.len != 0) self.rig.a.free(saved);
        if (self.mapped()) {
            if (self.fill == .random and hasWordPoison(got, self.candidate_poison_bits))
                return try failure(&self.msg, .candidate_output_poison, "mapped gather retained its output poison", .{});
            saved = try self.rig.a.dupe(u8, got);
            got = saved;
            const baseline = try self.replaced();
            if (self.fill == .random and hasWordPoison(baseline, self.resident_poison_bits))
                return try failure(&self.msg, .baseline_output_poison, "resident gather retained its output poison", .{});
            if (!std.mem.eql(u8, got, baseline))
                return try failure(&self.msg, .placement_parity, "mapped gather differs from device baseline at byte {d}", .{std.mem.indexOfDiff(u8, got, baseline).?});
            if (!try self.rig.guardsIntact()) return try failure(&self.msg, .guard_corruption, "mapped gather crossed a device or host guard", .{});
            if (!self.rig.mappedInputIntact(0, std.mem.sliceAsBytes(self.table)))
                return try failure(&self.msg, .input_mutation, "mapped embedding changed from its source table", .{});
            if (self.production and self.table_vocab == 151936 and self.shape.rows == 128) {
                if (!try self.rig.deviceInputIntact(self.device_tab, std.mem.sliceAsBytes(self.table)))
                    return try failure(&self.msg, .input_mutation, "resident embedding changed from its source table", .{});
                if (!try self.rig.deviceInputIntact(self.ids_dev, std.mem.sliceAsBytes(self.ids)))
                    return try failure(&self.msg, .input_mutation, "production token IDs changed during gather", .{});
            }
        }
        for (0..s.rows) |r| for (0..s.n) |col| {
            const v = self.table[@as(usize, @intCast(self.ids[r])) * s.n + col];
            const i = r * s.n + col;
            const out = kit.get(self.k, got, i);
            const want = kit.round(self.k, v);
            const same = if (std.math.isNan(v)) std.math.isNan(out) else out == want and std.math.signbit(out) == std.math.signbit(want);
            if (!same) return try failure(&self.msg, .table_oracle, "row {d} (id {d}) column {d} is {e}, the table's {e} rounds to {e}", .{ r, self.ids[r], col, out, v, want });
        };
        return .pass;
    }
};

/// ModelOpt NVFP4 row gather (`tf_embed_nvfp4`): bf16/f32/f16 group scales and two planted controls.
pub const WhichNvfp4 = enum { bf16_scale, f32_scale, f16_scale, wrong_row, wrong_global };

const nvfp4_vocab = 257;
const nvfp4_served = [_]c.Shape{
    .{ .rows = 1, .n = 6656, .k = 0 },
    .{ .rows = 7, .n = 6656, .k = 0 },
    .{ .rows = 16, .n = 1024, .k = 0 },
    .{ .rows = 3, .n = 48, .k = 0 },
};

pub fn nvfp4Spec(w: WhichNvfp4) c.Spec {
    return .{
        .name = switch (w) {
            .bf16_scale => "hip tf_embed_nvfp4 (bf16 scales)",
            .f32_scale => "hip tf_embed_nvfp4 (fp32 scales)",
            .f16_scale => "hip tf_embed_nvfp4 (fp16 scales)",
            .wrong_row => "control: tf_embed_nvfp4 gathers the next row",
            .wrong_global => "control: tf_embed_nvfp4 doubles the global scale",
        },
        .accum = .none,
        .depth = none,
        .out = .raw,
        .nan = .{ .stated = rule },
        .served = &nvfp4_served,
    };
}

/// `tf_embed_nvfp4` under gates 1-4: exact e2m1(nibble) * scale[group] * global rounded once to `act()`.
pub const Nvfp4Embed = struct {
    rig: rig_.Rig,
    l: *const hip.Launcher,
    which: WhichNvfp4,
    k: kit.Kind,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = undefined,
    codes: []u8 = &.{},
    scales: []f32 = &.{},
    ids: []i32 = &.{},
    global: f32 = 1,
    codes_dev: u64 = 0,
    scales_dev: u64 = 0,
    ids_dev: u64 = 0,
    next_dev: u64 = 0,
    out: u64 = 0,
    msg: [192]u8 = undefined,

    pub fn init(a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher, w: WhichNvfp4) Nvfp4Embed {
        return .{ .rig = .{ .a = a, .r = rt, .s = s }, .l = l, .which = w, .k = kit.act(), .arena = .init(a) };
    }

    pub fn deinit(self: *Nvfp4Embed) void {
        self.arena.deinit();
        self.rig.deinit();
    }

    pub fn kernel(self: *Nvfp4Embed) g.Kernel {
        const control: ?g.Gate = if (self.which == .wrong_row or self.which == .wrong_global) .shapes else null;
        return .{ .spec = nvfp4Spec(self.which), .ctx = self, .vt = &nv_vt, .control = control };
    }

    const nv_vt = g.hooks(Nvfp4Embed);

    fn scaleKind(self: *const Nvfp4Embed) kit.Kind {
        return switch (self.which) {
            .f32_scale => .f32,
            .f16_scale => .f16,
            else => .bf16,
        };
    }

    pub fn prepare(self: *Nvfp4Embed, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.n % 16 != 0) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        self.shape = shape;
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed ^ 0x4e56);
        const rng = prng.random();
        self.codes = try a.alloc(u8, nvfp4_vocab * (shape.n / 2));
        rng.bytes(self.codes);
        const groups = shape.n / 16;
        const sk = self.scaleKind();
        self.scales = try a.alloc(f32, nvfp4_vocab * groups);
        for (self.scales) |*v| {
            const x: f32 = @floatCast(rng.floatNorm(f64) * 2.0);
            v.* = @floatCast(kit.round(sk, x));
        }
        self.ids = try a.alloc(i32, shape.rows);
        for (self.ids, 0..) |*id, r| id.* = switch (r) {
            0 => nvfp4_vocab - 1,
            1 => 0,
            else => rng.intRangeLessThan(i32, 0, nvfp4_vocab),
        };
        self.global = 0.125;
        if (fill == .nonfinite) {
            const planted = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) };
            for (planted, 0..) |v, j| {
                const row: usize = @intCast(self.ids[j % shape.rows]);
                self.scales[row * groups + (j * 3) % groups] = v;
            }
            // Plant -0.0 nibble (0x8) and +0.0 nibble (0x0) in row 0.
            self.codes[@as(usize, @intCast(self.ids[0])) * (shape.n / 2)] = 0x80;
        }
        const sbytes = try a.alloc(u8, self.scales.len * kit.size(sk));
        for (self.scales, 0..) |v, i| kit.put(sk, sbytes, i, v);
        self.codes_dev = try self.rig.input(self.codes);
        self.scales_dev = try self.rig.input(sbytes);
        self.ids_dev = try self.rig.input(std.mem.sliceAsBytes(self.ids));
        const next = try a.alloc(i32, shape.rows);
        for (next, self.ids) |*x, id| x.* = @mod(id + 1, nvfp4_vocab);
        self.next_dev = try self.rig.input(std.mem.sliceAsBytes(next));
        self.out = try self.rig.output(self.count());
        return true;
    }

    pub fn run(self: *Nvfp4Embed) !void {
        const s = self.shape;
        const ids = if (self.which == .wrong_row) self.next_dev else self.ids_dev;
        const gscale = if (self.which == .wrong_global) self.global * 2.0 else self.global;
        try self.l.tf_embed_nvfp4(@ptrFromInt(self.codes_dev), @ptrFromInt(self.scales_dev), @backingInt(self.scaleKind()), gscale, @ptrFromInt(ids), @intCast(s.rows), @intCast(s.n), @ptrFromInt(self.out), @backingInt(self.k), self.rig.s.handle);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Nvfp4Embed) usize {
        return self.shape.rows * self.shape.n * kit.size(self.k);
    }

    pub fn reference(_: *Nvfp4Embed, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn check(self: *Nvfp4Embed, _: g.Gate) !?[]const u8 {
        const s = self.shape;
        const got = try self.rig.bytes(self.out, self.count());
        const groups = s.n / 16;
        for (0..s.rows) |r| {
            const id: usize = @intCast(self.ids[r]);
            for (0..s.n) |col| {
                const byte = self.codes[id * (s.n / 2) + col / 2];
                const nib: u8 = if (col & 1 == 0) byte & 0xf else byte >> 4;
                const level: f32 = @floatCast(core.quant.nvfp4.e2m1(nib));
                const v: f32 = level * self.scales[id * groups + col / 16] * self.global;
                const out = kit.get(self.k, got, r * s.n + col);
                const want = kit.round(self.k, v);
                const same = if (std.math.isNan(v)) std.math.isNan(out) else out == want and std.math.signbit(out) == std.math.signbit(want);
                if (!same) return try std.fmt.bufPrint(&self.msg, "row {d} (id {d}) col {d} is {e}, want {e}", .{ r, id, col, out, want });
            }
        }
        return null;
    }
};
