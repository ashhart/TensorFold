//! TF_GLM_KV_RANKS' kernels (glm_kv_ranks.cu) under the contract on CUDA: rows, bits and lists as the host's replay.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const glm = @import("glm_cuda");
const check_ = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const kvr = glm.kv_ranks;

const head = kvr.head;
const world = kvr.most_ranks;
const row = 576 * 2; // a latent row's bytes
const shift = 9000; // rows from the cache's first to the gathered ones

/// `all`: a prompt chunk's lists, over every row before it.
pub const Which = enum { store, mark, count, pack, map, all };

const Said = struct { clean: []const u8, planted: []const u8, rule: []const u8 };
const said = std.enums.EnumArray(Which, Said).init(.{
    .store = .{ .clean = "cuda glm tf_glm_kvr_store: the head's rows and a rank's own into its cache", .planted = "control: GLM kv ranks store takes the next rank's rows", .rule = "row copies: every byte as stored, NaN and infinities included" },
    .mark = .{ .clean = "cuda glm tf_glm_kvr_mark: a bit for each position the lists name", .planted = "control: GLM kv ranks mark stops 64 positions early", .rule = "integers only: positions and bits" },
    .count = .{ .clean = "cuda glm tf_glm_kvr_count: each rank's marked rows ahead of each word, and the most", .planted = "control: GLM kv ranks count misses a mark", .rule = "integers only: bits and counts" },
    .pack = .{ .clean = "cuda glm tf_glm_kvr_pack: a rank's marked rows in position order", .planted = "control: GLM kv ranks pack reads one row early", .rule = "row copies: every byte as stored, NaN and infinities included" },
    .map = .{ .clean = "cuda glm tf_glm_kvr_map: a window's lists as gathered rows", .planted = "control: GLM kv ranks map lands one row late", .rule = "integers only: positions and rows" },
    .all = .{ .clean = "cuda glm tf_glm_kvr_map: a prompt chunk's lists, over every row before it", .planted = "control: GLM kv ranks prompt map lands one row late", .rule = "integers only: positions and rows" },
});

fn noSums(_: c.Shape) usize {
    return 0;
}

const windows = [_]c.Shape{ .{ .rows = 8, .n = head, .k = 1 }, .{ .rows = 1, .n = head, .k = 1 }, .{ .rows = 4, .n = 130, .k = 1 } };
const chunks = [_]c.Shape{ .{ .rows = 64, .n = head, .k = 1 }, .{ .rows = 2048, .n = head, .k = 1 } };
const both = windows ++ chunks;

pub fn spec(which: Which, planted: bool) c.Spec {
    const s = said.get(which);
    return .{ .name = if (planted) s.planted else s.clean, .accum = .none, .depth = noSums, .out = .raw, .nan = .{ .stated = s.rule }, .served = switch (which) {
        .store => &both,
        .all => &chunks,
        else => &windows,
    } };
}

/// One kernel's case: `rows` rows from position `at`, their lists, and rank 1's cache.
pub const Case = struct {
    rig: rig_.Rig,
    k: *const kvr.Kernels,
    which: Which,
    planted: bool = false,
    shape: c.Shape = undefined,
    at: usize = 0,
    in: [4]u64 = @splat(0),
    out: [2]u64 = @splat(0),
    want: std.ArrayList(u8) = .empty,
    most: usize = 0,
    msg: [160]u8 = undefined,

    const rank = 1;

    pub fn deinit(self: *Case) void {
        self.want.deinit(self.rig.gpu.gpa);
        self.rig.deinit();
    }

    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = spec(self.which, self.planted), .ctx = self, .vt = &vt, .control = if (self.planted) .shapes else null };
    }

    const vt = g.hooks(Case);

    fn words(self: *const Case) usize {
        return (self.at - head + 31) / 32;
    }

    fn bitsOf(b: []const u32, q: usize) bool {
        return b[q / 32] >> @intCast(q % 32) & 1 == 1;
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.n > head) return false;
        self.rig.reset();
        self.shape = shape;
        const gpa = self.rig.gpu.gpa;
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        // a store starts inside the head, the others past it: one row's far enough that count's threads take many words
        self.at = if (self.which == .store) head - 3 else if (shape.rows == 1) head + 200_001 else head + 6001;
        const at = self.at;
        const w = shape.n;
        const position: i32 = @intCast(at);
        self.want.clearRetainingCapacity();
        if (self.which == .store) {
            const win = try a.alloc(u8, shape.rows * row);
            rng.bytes(win);
            if (fill == .nonfinite) for ([_]u16{ 0x7fc0, 0x7f80, 0xff80 }, 0..) |v, i| std.mem.writeInt(u16, win[i * row + 2 * i ..][0..2], v, .little);
            try self.want.appendNTimes(gpa, 0xff, kvr.localRows(at + shape.rows, world) * row); // as run leaves the rest
            for (0..shape.rows) |r| {
                const p = at + r;
                if (p >= head and (p - head) % world != rank) continue;
                const to = if (p < head) p else head + (p - head) / world;
                @memcpy(self.want.items[to * row ..][0..row], win[r * row ..][0..row]);
            }
            self.in[0] = try self.rig.input(win);
            self.in[1] = try self.rig.input(std.mem.asBytes(&position));
            self.out[0] = try self.rig.output(self.want.items.len);
            return true;
        }
        // positions before each row's own; row 1's list is empty, and what lies past a list's count is to be left alone
        const tokens = try a.alloc(i32, shape.rows * w);
        const counts = try a.alloc(i32, shape.rows);
        for (counts, 0..) |*n, r| n.* = if (r == 1) 0 else @intCast(w - r % 4);
        for (tokens, 0..) |*t, i| t.* = @intCast(rng.uintAtMost(usize, at + i / w));
        const bits = try a.alloc(u32, std.mem.alignForward(usize, self.words(), 4));
        @memset(bits, 0);
        for (tokens, 0..) |t, i| if (i % w < counts[i / w] and t >= head and t < at) {
            const q: usize = @intCast(t - head);
            bits[q / 32] |= @as(u32, 1) << @intCast(q % 32);
        };
        const before = try a.alloc(i32, world * self.words());
        var n: [world]i32 = @splat(0);
        for (0..self.words()) |j| {
            for (0..world) |r| before[r * self.words() + j] = n[r];
            for (0..32) |b| if (bitsOf(bits, j * 32 + b)) {
                n[(j * 32 + b) % world] += 1;
            };
        }
        self.most = @intCast(std.mem.max(i32, &n));
        switch (self.which) {
            .store => unreachable,
            .mark => {
                self.in[0] = try self.rig.input(std.mem.sliceAsBytes(tokens));
                self.in[1] = try self.rig.input(std.mem.sliceAsBytes(counts));
                try self.want.appendSlice(gpa, std.mem.sliceAsBytes(bits[0..self.words()]));
                self.out[0] = try self.rig.output(self.want.items.len);
            },
            .count => {
                try self.want.appendSlice(gpa, std.mem.sliceAsBytes(before));
                const most: i32 = @intCast(self.most);
                try self.want.appendSlice(gpa, std.mem.asBytes(&most));
                if (self.planted) for (bits) |*b| if (b.* != 0) {
                    b.* &= b.* - 1;
                    break;
                };
                self.in[0] = try self.rig.input(std.mem.sliceAsBytes(bits));
                self.out = .{ try self.rig.output(before.len * 4), try self.rig.output(4) };
            },
            .pack => {
                const cache = try a.alloc(u8, kvr.localRows(at, world) * row);
                rng.bytes(cache);
                if (fill == .nonfinite) for ([_]u16{ 0x7fc0, 0x7f80, 0xff80 }, 0..) |v, i| std.mem.writeInt(u16, cache[(head + i) * row ..][0..2], v, .little);
                for (0..at - head) |q| if (q % world == rank and bitsOf(bits, q)) try self.want.appendSlice(gpa, cache[(head + q / world) * row ..][0..row]);
                self.in = .{ try self.rig.input(std.mem.sliceAsBytes(bits)), try self.rig.input(std.mem.sliceAsBytes(before)), try self.rig.input(cache), 0 };
                self.out[0] = try self.rig.output(self.want.items.len);
            },
            .map, .all => {
                if (self.which == .all) self.most = (at - head + world - 1) / world;
                try self.want.appendNTimes(gpa, 0xff, tokens.len * 4);
                for (tokens, 0..) |t, i| if (i % w < counts[i / w]) {
                    const p: usize = @intCast(t);
                    const to = if (p < head) p else if (p >= at) shift + world * self.most + (p - at) else to: {
                        const q = p - head;
                        var ahead = q / world;
                        if (self.which == .map) {
                            ahead = @intCast(before[q % world * self.words() + q / 32]);
                            for (q / 32 * 32..q) |x| ahead += @intFromBool(x % world == q % world and bitsOf(bits, x));
                        }
                        break :to shift + q % world * self.most + ahead;
                    };
                    std.mem.writeInt(i32, self.want.items[i * 4 ..][0..4], @intCast(to), .little);
                };
                self.in = .{ try self.rig.input(std.mem.sliceAsBytes(tokens)), try self.rig.input(std.mem.sliceAsBytes(counts)), 0, 0 };
                if (self.which == .map) {
                    self.in[2] = try self.rig.input(std.mem.sliceAsBytes(bits));
                    self.in[3] = try self.rig.input(std.mem.sliceAsBytes(before));
                }
                self.out[0] = try self.rig.output(self.want.items.len);
            },
        }
        return true;
    }

    /// As cuda_kv_ranks.zig launches each.
    pub fn run(self: *Case) !void {
        const s = self.rig.s;
        const i = kvr.cint;
        const off: usize = @intFromBool(self.planted);
        const w = self.shape.n;
        const rows = self.shape.rows;
        switch (self.which) {
            .store => {
                try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.out[0], .len = self.want.items.len }).fill8(0xff, s.handle);
                try kvr.launch(self.k.store, s, rows, 64, .{ self.in[0], self.out[0], self.in[1], i(row / 4), i(rank + off), i(world), i(head) });
            },
            .mark => {
                try self.rig.zero(self.out[0], self.want.items.len);
                try kvr.launch(self.k.mark, s, rows, 256, .{ self.in[0], self.in[1], self.out[0], i(w), i(self.at - 64 * off), i(head) });
            },
            .count => try kvr.launch(self.k.count, s, 1, 512, .{ self.in[0], self.out[0], self.out[1], i(self.words()), i(world) }),
            .pack => try kvr.launch(self.k.pack, s, (self.words() + 15) / 16, 64, .{ self.in[0], self.in[1], self.in[2], self.out[0], i(self.words()), i(row / 8), i(rank), i(world), i(head - off) }),
            .map, .all => try kvr.launch(self.k.map, s, rows, 256, .{ self.in[0], self.in[1], self.out[0], i(w), i(self.at), i(self.most), i(world), i(head), i(shift + off), self.in[2], self.in[3], i(self.words()) }),
        }
        try s.synchronize();
    }

    pub fn count(self: *Case) usize {
        return self.want.items.len;
    }

    pub fn reference(_: *Case, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        const got = try self.rig.outputBytes();
        if (got.len != self.want.items.len) return "its outputs are of another size";
        const at = std.mem.indexOfDiff(u8, got, self.want.items) orelse return null;
        return try std.fmt.bufPrint(&self.msg, "byte {d} of {d} is not the host's", .{ at, got.len });
    }
};

/// The five kernels, the map in both its forms, and a planted control of each.
pub const Set = struct {
    k: kvr.Kernels,
    cases: [2 * std.enums.values(Which).len]Case,

    pub fn create(a: std.mem.Allocator, gpu: check_.Gpu, s: cuda.Stream, kernels: *std.ArrayList(g.Kernel)) !*Set {
        const self = try a.create(Set);
        errdefer a.destroy(self);
        self.k = try kvr.Kernels.load(gpu.d, false);
        errdefer self.k.unload();
        for (&self.cases, 0..) |*x, i| x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .k = &self.k, .which = std.enums.values(Which)[i / 2], .planted = i % 2 == 1 };
        for (&self.cases) |*x| try kernels.append(a, x.kernel());
        return self;
    }

    pub fn destroy(self: *Set, a: std.mem.Allocator) void {
        for (&self.cases) |*x| x.deinit();
        self.k.unload();
        a.destroy(self);
    }
};
