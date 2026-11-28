//! Packed TP cuts keep the unpartitioned kernel's gate rows and zero-masked down-column contribution.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const Rig = @import("contract_rig.zig").Rig;
const data = @import("tfq3_test_data.zig");
const c = core.contract.spec;
const g = core.contract.gates;
const Meta = cuda.tfq3_format.TfpwExpertMeta;
const Layer = cuda.tfq3.MoeLayer;
const experts = 3;
const top_k = 2;
const stride = 3;
const Kind = enum { up, down };

fn depth(_: c.Shape) usize {
    return 0;
}

const Case = struct {
    rig: Rig,
    owner: *Group,
    kind: Kind,
    world: u32,
    mode: u32,
    control: bool = false,
    shape: c.Shape = undefined,
    whole: Layer = undefined,
    cut: Layer = undefined,
    x: u64 = 0,
    full_x: u64 = 0,
    picks: u64 = 0,
    out: u64 = 0,
    base: u64 = 0,
    expected: std.ArrayList(u8) = .empty,
    const vt = g.hooks(Case);

    fn deinit(self: *Case) void {
        self.rig.deinit();
        self.expected.deinit(self.rig.gpu.gpa);
    }

    fn kernel(self: *Case) g.Kernel {
        const name = if (self.kind == .up)
            (if (self.control) "control: tfq3 TP loses global signs" else "cuda tfq3 TP gate/up packed rows")
        else
            (if (self.control) "control: tfq3 TP loses decoder predecessor" else "cuda tfq3 TP down packed columns");
        return .{ .spec = .{ .name = name, .accum = .none, .depth = depth, .out = .raw, .replaces = "unpartitioned TFQ3 on the same rows or zero-masked input columns", .nan = .{ .stated = "each output class equals the unpartitioned kernel on the same non-finite row" }, .tiles = .{ .{ .size = 16 }, .{ .size = 128, .step = 128, .min = 128 }, .{ .size = 128, .step = 128, .min = 128 } }, .served = if (self.world == 2) &shapes2 else &shapes4 }, .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null };
    }

    pub fn prepare(self: *Case, sh: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (sh.rows == 0 or sh.n % 128 != 0 or sh.k % 128 != 0) return false;
        self.rig.reset();
        self.shape = sh;
        const a = self.rig.gpu.gpa;
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        const temp = arena.allocator();
        const whole_inter = sh.k * self.world;
        const offset = sh.k * (self.world - 1);
        var rng_state = std.Random.DefaultPrng.init(seed);
        const rng = rng_state.random();
        var words: std.ArrayList(u32) = .empty;
        var scales: std.ArrayList(u16) = .empty;
        var metas: [experts]Meta = undefined;
        for (&metas, 0..) |*m, e| {
            const bits = 3 + e;
            const nw = sh.n * whole_inter * bits / 32;
            const ns = sh.n / 128 * (whole_inter / 128);
            m.* = std.mem.zeroes(Meta);
            m.b_bits = @intCast(bits);
            m.gate_word_off = words.items.len;
            m.up_word_off = words.items.len + nw;
            m.down_word_off = words.items.len + 2 * nw;
            m.gate_sc_off = @intCast(scales.items.len);
            m.up_sc_off = @intCast(scales.items.len + ns);
            m.down_sc_off = @intCast(scales.items.len + 2 * ns);
            for (0..3 * nw) |_| try words.append(temp, rng.int(u32));
            for (0..3 * ns) |_| {
                const h: f16 = @floatCast(0.01 + rng.float(f32) * 0.01);
                try scales.append(temp, @bitCast(h));
            }
        }
        self.whole = .{ .weights = try self.rig.input(std.mem.sliceAsBytes(words.items)), .scales = try self.rig.input(std.mem.sliceAsBytes(scales.items)), .metas = try self.rig.input(std.mem.asBytes(&metas)), .tables = try self.rig.input(&data.tables()), .dims = @intCast(sh.n), .inter = @intCast(whole_inter), .experts = experts };
        var cut_w: std.ArrayList(u8) = .empty;
        var cut_s: std.ArrayList(u8) = .empty;
        var cut_m: [experts]Meta = undefined;
        const cut = try cuda.tfq3_partition.Cut.init(sh.n, whole_inter, offset, sh.k);
        for (metas, &cut_m) |m, *dest| {
            const one = try cuda.tfq3_partition.repack(temp, cut, m, std.mem.sliceAsBytes(words.items), std.mem.sliceAsBytes(scales.items));
            dest.* = one.meta;
            inline for (.{ "gate", "up", "down" }) |name| {
                @field(dest.*, name ++ "_word_off") += cut_w.items.len / 4;
                @field(dest.*, name ++ "_sc_off") += @intCast(cut_s.items.len / 2);
            }
            dest.reserved[0] += @intCast(cut_w.items.len / 4);
            try cut_w.appendSlice(temp, one.words);
            try cut_s.appendSlice(temp, one.scales);
        }
        self.cut = .{ .weights = try self.rig.input(cut_w.items), .scales = try self.rig.input(cut_s.items), .metas = try self.rig.input(std.mem.asBytes(&cut_m)), .tables = self.whole.tables, .dims = @intCast(sh.n), .inter = @intCast(sh.k), .inter_offset = @intCast(offset), .experts = experts };
        const width = if (self.kind == .up) sh.n else top_k * sh.k;
        const x = try temp.alloc(u16, sh.rows * width);
        for (x) |*v| v.* = @bitCast(@as(f16, @floatCast((rng.float(f32) - 0.5) / 8)));
        if (fill == .nonfinite) for ([_]u16{ 0x7e00, 0x7c00, 0xfc00, 0x8000 }, 0..) |v, row| {
            if (row < sh.rows) x[row * width + 19] = v;
        };
        self.x = try self.rig.input(std.mem.sliceAsBytes(x));
        self.full_x = self.x;
        if (self.kind == .down) {
            const full_x = try temp.alloc(u16, sh.rows * top_k * whole_inter);
            @memset(full_x, 0);
            for (0..sh.rows * top_k) |slot|
                @memcpy(full_x[slot * whole_inter + offset ..][0..sh.k], x[slot * sh.k ..][0..sh.k]);
            self.full_x = try self.rig.input(std.mem.sliceAsBytes(full_x));
        }
        const picks = try temp.alloc(i32, sh.rows * stride);
        for (0..sh.rows) |row| {
            for (0..top_k) |slot| picks[row * stride + slot] = @intCast((row + slot) % experts);
            picks[row * stride + top_k] = -1;
        }
        self.picks = try self.rig.input(std.mem.sliceAsBytes(picks));
        self.out = try self.rig.output(self.bytes(false));
        self.base = try self.rig.scratch(self.bytes(true));
        return true;
    }

    fn bytes(self: *const Case, full: bool) usize {
        const width = if (self.kind == .up) (if (full) self.whole.inter else self.cut.inter) else self.cut.dims;
        return self.shape.rows * top_k * width * @as(usize, if (self.kind == .up) 2 else 4);
    }

    fn launch(self: *Case, full: bool, out: u64) !void {
        const l = if (full) self.whole else self.cut;
        var args: cuda.Args = .{};
        for ([_]u64{ l.weights, l.scales, l.metas, l.tables, if (full) self.full_x else self.x, self.picks, out }) |p| args.add(p);
        for ([_]u32{ l.dims, l.inter, experts, top_k, stride }) |v| args.add(v);
        if (self.kind == .up) {
            args.add(@as(f32, 7));
            if (self.mode == 2) args.add(@as(f32, 7)) else args.add(self.mode);
            args.add(if (!full and self.control) @as(u32, 0) else l.inter_offset);
        } else {
            args.add(@as(u32, top_k));
            args.add(@as(u32, 1));
            args.add(@as(u32, @intFromBool(!full and !self.control)));
        }
        const idx: usize = if (self.kind == .down) 2 else if (self.mode == 2) 1 else 0;
        try cuda.launch.launch(self.owner.functions[idx], .{ .grid = .{ .x = (if (self.kind == .up) l.inter else l.dims) / 128, .y = @intCast(self.shape.rows * top_k) }, .block = .{ .x = 256 } }, self.rig.s, &args);
    }

    pub fn run(self: *Case) !void {
        try self.launch(false, self.out);
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *Case) ![]const u8 {
        try self.launch(true, self.base);
        const full = try self.rig.bytes(self.base, self.bytes(true));
        try self.expected.resize(self.rig.gpu.gpa, self.bytes(false));
        if (self.kind == .down) @memcpy(self.expected.items, full) else {
            const row = self.cut.inter * 2;
            for (0..self.shape.rows * top_k) |slot|
                @memcpy(self.expected.items[slot * row ..][0..row], full[(slot * self.whole.inter + self.cut.inter_offset) * 2 ..][0..row]);
        }
        return self.expected.items;
    }

    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        const got = try self.rig.gpu.gpa.dupe(u8, try self.rig.outputBytes());
        defer self.rig.gpu.gpa.free(got);
        const want = try self.replaced();
        const elem: usize = if (self.kind == .up) 2 else 4;
        var at: usize = 0;
        while (at < got.len) : (at += elem) {
            const gb: u32 = if (elem == 2) std.mem.readInt(u16, got[at..][0..2], .little) else std.mem.readInt(u32, got[at..][0..4], .little);
            const wb: u32 = if (elem == 2) std.mem.readInt(u16, want[at..][0..2], .little) else std.mem.readInt(u32, want[at..][0..4], .little);
            const mask: u32 = if (elem == 2) 0x7c00 else 0x7f800000;
            if (gb & mask == mask and wb & mask == mask) {
                const frac: u32 = if (elem == 2) 0x3ff else 0x7fffff;
                if ((gb & frac != 0) == (wb & frac != 0) and (gb & frac != 0 or gb == wb)) continue;
            }
            if (gb != wb) return "partition differs from unpartitioned output";
        }
        return null;
    }

    pub fn count(self: *Case) usize {
        return self.bytes(false);
    }
    pub fn reference(_: *Case, _: []f64, _: []f64) !void {
        return error.PartitionHasBaseline;
    }
};

const shapes2 = [_]c.Shape{ .{ .rows = 1, .n = 4096, .k = 1024 }, .{ .rows = 17, .n = 4096, .k = 1024 }, .{ .rows = 65, .n = 256, .k = 128 }, .{ .rows = 513, .n = 256, .k = 128 } };
const shapes4 = [_]c.Shape{ .{ .rows = 1, .n = 4096, .k = 512 }, .{ .rows = 17, .n = 4096, .k = 512 }, .{ .rows = 65, .n = 256, .k = 128 }, .{ .rows = 513, .n = 256, .k = 128 } };

pub const Group = struct {
    a: std.mem.Allocator,
    module: cuda.Module,
    functions: [3]cuda.Function,
    cases: [10]Case,

    pub fn create(a: std.mem.Allocator, gpu: check.Gpu, s: cuda.Stream, kernels: *std.ArrayList(g.Kernel)) !*Group {
        const self = try a.create(Group);
        errdefer a.destroy(self);
        self.a = a;
        self.module = try cuda.Module.load(gpu.d, cuda.kernels.tfq3_moe);
        errdefer self.module.unload();
        self.functions = .{ try self.module.function("tf_tfq3_moe_gu_swiglu"), try self.module.function("tf_tfq3_moe_gu_softcap"), try self.module.function("tf_tfq3_moe_down") };
        for (&self.cases, 0..) |*item, i| item.* = .{ .rig = .{ .gpu = gpu, .s = s }, .owner = self, .world = if (i < 4) 2 else 4, .kind = if (i % 4 == 3 or i == 9) .down else .up, .mode = @intCast(i % 4), .control = i >= 8 };
        for (&self.cases) |*item| try kernels.append(a, item.kernel());
        return self;
    }

    pub fn destroy(self: *Group) void {
        for (&self.cases) |*item| item.deinit();
        self.module.unload();
        self.a.destroy(self);
    }
};
