//! Flash Next CUDA scale-index experts (experts_rows and flashnext_fexp), bit-equal to direct reads.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const flash = @import("flashnext");
const rig_ = @import("contract_rig.zig");
const fexp_k = @import("contract_flashnext_fexp.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const Affine = contract.affine.Affine;
const pairs = core.scale_pairs;
const tk = flash.tile_kernels;
const scale_idx = flash.cuda_scale_index;

const block_bytes: usize = 160 * 4;
const block_bytes_idx: usize = scale_idx.block_bytes_idx;
const experts_n = 4;

pub const Form = enum { rows_down, rows_up, fexp_down, fexp_up, ctl_rows_down, ctl_fexp_down };

fn isUp(form: Form) bool {
    return form == .rows_up or form == .fexp_up;
}

fn isFexp(form: Form) bool {
    return form == .fexp_down or form == .fexp_up or form == .ctl_fexp_down;
}

fn isCtl(form: Form) bool {
    return form == .ctl_rows_down or form == .ctl_fexp_down;
}

fn slotsOf(n: usize) usize {
    return if (n < 44) 1 else 11;
}

fn depth(s: c.Shape) usize {
    return 32 + 32 + 2 * (s.k / 32);
}

fn epilogue(_: c.Shape) usize {
    return 0;
}

const rows_tiles = [3]c.Tile{ .{ .size = 32 }, .{ .size = 32, .step = 32, .min = 32 }, .{ .size = 32, .step = 32, .min = 32 } };
const fexp_tiles = [3]c.Tile{ .{ .size = 64 }, .{ .size = 128, .step = 32, .min = 32 }, .{ .size = 128, .step = 64, .min = 64 } };
const rows_down_shapes = [_]c.Shape{ .{ .rows = 11, .n = 2560, .k = 640 }, .{ .rows = 44, .n = 2560, .k = 640 } };
const rows_up_shapes = [_]c.Shape{ .{ .rows = 11, .n = 640, .k = 2560 }, .{ .rows = 44, .n = 640, .k = 2560 } };
const fexp_down_shapes = [_]c.Shape{.{ .rows = 704, .n = 2560, .k = 640 }};
const fexp_up_shapes = [_]c.Shape{.{ .rows = 704, .n = 640, .k = 2560 }};

pub fn spec(form: Form) c.Spec {
    return switch (form) {
        .rows_down => .{ .name = "cuda flashnext scale-index expert_rows down, fp32 out", .accum = .f32, .depth = depth, .ops = 2, .out = .f32, .replaces = "expert_rows' down form", .tiles = rows_tiles, .served = &rows_down_shapes },
        .rows_up => .{ .name = "cuda flashnext scale-index expert_rows gate and up, SwiGLU", .accum = .f32, .depth = epilogue, .ops = 5, .mids = 1, .out = .bf16, .replaces = "expert_rows' up form", .tiles = rows_tiles, .served = &rows_up_shapes },
        .fexp_down => .{ .name = "cuda flashnext scale-index fexp down 64 pairs, fp32 out", .accum = .f32, .depth = depth, .ops = 2, .out = .f32, .replaces = "flashnext_fexp's down form", .tiles = fexp_tiles, .served = &fexp_down_shapes },
        .fexp_up => .{ .name = "cuda flashnext scale-index fexp gate and up 64 pairs, SwiGLU", .accum = .f32, .depth = epilogue, .ops = 5, .mids = 1, .out = .bf16, .replaces = "flashnext_fexp's up form", .tiles = fexp_tiles, .served = &fexp_up_shapes },
        .ctl_rows_down => .{ .name = "control: flashnext scale-index expert_rows with swapped table scale/bias", .accum = .f32, .depth = depth, .ops = 2, .out = .f32, .replaces = "expert_rows' down form", .tiles = rows_tiles, .served = &rows_down_shapes },
        .ctl_fexp_down => .{ .name = "control: flashnext scale-index fexp with swapped table scale/bias", .accum = .f32, .depth = depth, .ops = 2, .out = .f32, .replaces = "flashnext_fexp's down form", .tiles = fexp_tiles, .served = &fexp_down_shapes },
    };
}

pub const Fns = struct {
    rows_up: cuda.Function,
    rows_down: cuda.Function,
    rows_up_idx: cuda.Function,
    rows_down_idx: cuda.Function,
    fexp_up: cuda.Function,
    fexp_down: cuda.Function,
    fexp_up_idx: cuda.Function,
    fexp_down_idx: cuda.Function,
    pack: cuda.Function,
    pack_idx: cuda.Function,
};

const Plan = struct { items: u64 = 0, counts: u64 = 0, members: u64 = 0, n: usize = 0 };

pub const Case = struct {
    rig: rig_.Rig,
    form: Form,
    f: *const Fns,
    a: std.mem.Allocator = undefined,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    aff: std.ArrayList(Affine) = .empty,
    expert: []usize = &.{},
    gs: []f32 = &.{},
    us: []f32 = &.{},
    plan_use: Plan = .{},
    plan32: Plan = .{},
    dx: u64 = 0,
    dw_raw: u64 = 0,
    dw_idx: u64 = 0,
    dtbl: u64 = 0,
    base: u64 = 0,
    out: u64 = 0,

    pub fn deinit(self: *Case) void {
        self.drop();
        self.aff.deinit(self.rig.gpu.gpa);
        self.rig.deinit();
    }

    fn drop(self: *Case) void {
        const a = self.rig.gpu.gpa;
        for (self.aff.items) |f| f.deinit();
        self.aff.clearRetainingCapacity();
        a.free(self.expert);
        a.free(self.gs);
        a.free(self.us);
        self.expert = &.{};
        self.gs = &.{};
        self.us = &.{};
        self.rig.reset();
    }

    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = spec(self.form), .ctx = self, .vt = &vt, .control = if (isCtl(self.form)) .shapes else null };
    }

    const vt = g.hooks(Case);

    fn slots(self: *const Case) usize {
        return if (isUp(self.form)) slotsOf(self.shape.rows) else 0;
    }

    fn tokens(self: *const Case) usize {
        return if (isUp(self.form)) (self.shape.rows + self.slots() - 1) / self.slots() else self.shape.rows;
    }

    fn tokenOf(self: *const Case, p: usize) usize {
        return if (isUp(self.form)) p / self.slots() else p;
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.drop();
        const k_step: usize = if (isFexp(self.form)) 64 else 32;
        if (shape.rows == 0 or shape.n == 0 or shape.n % 32 != 0 or shape.k == 0 or shape.k % k_step != 0) return false;
        const a = self.rig.gpu.gpa;
        self.a = a;
        self.shape = shape;
        const n = shape.n;
        const k = shape.k;
        const kg = k / 32;
        const mats: usize = if (isUp(self.form)) 2 else 1;
        self.expert = try a.alloc(usize, shape.rows);
        if (isUp(self.form)) {
            self.gs = try a.alloc(f32, shape.rows * n);
            self.us = try a.alloc(f32, shape.rows * n);
        }
        const words = try a.alloc(u32, mats * experts_n * n * k / 8);
        defer a.free(words);
        const scales = try a.alloc(u16, mats * experts_n * n * kg);
        defer a.free(scales);
        const biases = try a.alloc(u16, scales.len);
        defer a.free(biases);
        for (0..mats * experts_n) |m| {
            const f = try Affine.init(a, .{ .rows = self.tokens(), .n = n, .k = k }, 4, 32);
            try self.aff.append(a, f);
            try f.fill(fill, seed + m);
            if (m > 0) @memcpy(f.x, self.aff.items[0].x);
            // Pool synthetic finite (scale, bias) pairs within u16 capacity while preserving nonfinite plants.
            const pool: usize = @min(f.scales.len, 256);
            for (pool..f.scales.len) |i| {
                const s_fin = (f.scales[i] & 0x7F80) != 0x7F80;
                const b_fin = (f.biases[i] & 0x7F80) != 0x7F80;
                if (s_fin and b_fin) {
                    const src = i % pool;
                    if ((f.scales[src] & 0x7F80) != 0x7F80 and (f.biases[src] & 0x7F80) != 0x7F80) {
                        f.scales[i] = f.scales[src];
                        f.biases[i] = f.biases[src];
                    }
                }
            }
            f.words(words[m * n * k / 8 ..][0 .. n * k / 8]);
            @memcpy(scales[m * n * kg ..][0 .. n * kg], f.scales);
            @memcpy(biases[m * n * kg ..][0 .. n * kg], f.biases);
        }
        for (self.expert, 0..) |*e, p| e.* = if (p % 5 < 3) 0 else if (p % 5 == 3) 1 else 3;
        self.plan32 = try self.plan(cuda.experts.RowsExperts.tile);
        self.plan_use = if (isFexp(self.form)) try self.plan(64) else self.plan32;
        self.dx = try self.rig.input(std.mem.sliceAsBytes(self.aff.items[0].x));
        const per = experts_n * (n / 32) * kg * block_bytes;
        const packed_w = try a.alloc(u8, mats * per);
        defer a.free(packed_w);
        for (0..mats) |m| try self.packRaw(words[m * experts_n * n * k / 8 ..][0 .. experts_n * n * k / 8], scales[m * experts_n * n * kg ..][0 .. experts_n * n * kg], biases[m * experts_n * n * kg ..][0 .. experts_n * n * kg], packed_w[m * per ..][0..per]);
        if (isUp(self.form)) {
            try self.upSums(packed_w[0..per], self.gs);
            try self.upSums(packed_w[per..], self.us);
            const stacked = try a.alloc(u8, 2 * per);
            defer a.free(stacked);
            for (0..per / block_bytes) |b| {
                @memcpy(stacked[2 * b * block_bytes ..][0..block_bytes], packed_w[b * block_bytes ..][0..block_bytes]);
                @memcpy(stacked[(2 * b + 1) * block_bytes ..][0..block_bytes], packed_w[per + b * block_bytes ..][0..block_bytes]);
            }
            self.dw_raw = try self.rig.input(stacked);
        } else self.dw_raw = try self.rig.input(packed_w);

        const table = try a.create([pairs.most]u32);
        defer a.destroy(table);
        const seen = try a.create([pairs.slots]u32);
        defer a.destroy(seen);
        const idx = try a.alloc(u16, scales.len);
        defer a.free(idx);
        const tbl_n = try pairs.index(scales, biases, idx, table, seen);
        if (isCtl(self.form)) for (table[0..tbl_n]) |*v| {
            v.* = (v.* << 16) | (v.* >> 16);
        };
        self.dtbl = try self.rig.input(std.mem.sliceAsBytes(table[0..tbl_n]));
        const per_idx = experts_n * (n / 32) * kg * block_bytes_idx;
        const dst_idx = try self.rig.scratch(mats * per_idx);
        for (0..mats) |m| try self.packIdx(words[m * experts_n * n * k / 8 ..][0 .. experts_n * n * k / 8], idx[m * experts_n * n * kg ..][0 .. experts_n * n * kg], dst_idx, mats, m);
        self.dw_idx = try self.rig.input(try self.rig.bytes(dst_idx, mats * per_idx));
        const esize = c.size(spec(self.form).out);
        self.out = try self.rig.output(shape.rows * n * esize);
        self.base = try self.rig.scratch(shape.rows * n * esize);
        return true;
    }

    fn plan(self: *Case, tile: usize) !Plan {
        const a = self.a;
        const members = try a.alloc(i32, self.shape.rows);
        defer a.free(members);
        var items: std.ArrayList(i32) = .empty;
        defer items.deinit(a);
        var at: usize = 0;
        for (0..experts_n) |e| {
            const first = at;
            for (self.expert, 0..) |pe, p| if (pe == e) {
                members[at] = @intCast(p);
                at += 1;
            };
            var i = first;
            while (i < at) : (i += tile) try items.appendSlice(a, &.{ @intCast(e), @intCast(i), @intCast(@min(tile, at - i)) });
        }
        const n_items = [_]i32{@intCast(items.items.len / 3)};
        return .{ .items = try self.rig.input(std.mem.sliceAsBytes(items.items)), .counts = try self.rig.input(std.mem.sliceAsBytes(&n_items)), .members = try self.rig.input(std.mem.sliceAsBytes(members)), .n = items.items.len / 3 };
    }

    fn upload(self: *Case, bytes: []const u8) !u64 {
        const p = try self.rig.scratch(bytes.len);
        const b: cuda.DeviceBuffer = .{ .d = self.rig.gpu.d, .ptr = p, .len = bytes.len };
        try b.upload(0, bytes);
        return p;
    }

    fn packRaw(self: *Case, words: []const u32, scales: []const u16, biases: []const u16, out: []u8) !void {
        const n = self.shape.n;
        const kg = self.shape.k / 32;
        const dst = try self.rig.scratch(out.len);
        var a: cuda.Args = .{};
        a.add(try self.upload(std.mem.sliceAsBytes(words)));
        a.add(try self.upload(std.mem.sliceAsBytes(scales)));
        a.add(try self.upload(std.mem.sliceAsBytes(biases)));
        a.add(dst);
        for ([_]usize{ n, self.shape.k / 8, kg, n / 32, 1, 0 }) |v| a.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(self.f.pack, .{ .grid = .{ .x = @intCast(kg), .y = @intCast(n / 32), .z = experts_n }, .block = .{ .x = 160 } }, self.rig.s, &a);
        @memcpy(out, try self.rig.bytes(dst, out.len));
    }

    fn packIdx(self: *Case, words: []const u32, idx: []const u16, dst: u64, mats: usize, mi: usize) !void {
        const n = self.shape.n;
        const kg = self.shape.k / 32;
        var a: cuda.Args = .{};
        a.add(try self.upload(std.mem.sliceAsBytes(words)));
        a.add(try self.upload(std.mem.sliceAsBytes(idx)));
        a.add(dst);
        for ([_]usize{ n, self.shape.k / 8, kg, n / 32, mats, mi }) |v| a.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(self.f.pack_idx, .{ .grid = .{ .x = @intCast(kg), .y = @intCast(n / 32), .z = experts_n }, .block = .{ .x = 144 } }, self.rig.s, &a);
    }

    fn upSums(self: *Case, w: []const u8, out: []f32) !void {
        const dw = try self.upload(w);
        const dst = try self.rig.scratch(out.len * 4);
        var a = cuda.experts.Affine4Experts.argsOf(self.dx, self.shape.k, self.slots(), dw, self.shape.k / 32, self.shape.n / 32, .{ .items = self.plan32.items, .counts = self.plan32.counts, .members = self.plan32.members, .rank = 0, .hist = 0 }, dst, self.shape.n);
        const grid = @min((self.plan32.n * (self.shape.n / 32) + 3) / 4, 4096);
        try cuda.launch.launch(self.f.rows_down, .{ .grid = .{ .x = @intCast(grid) }, .block = .{ .x = 128 } }, self.rig.s, &a);
        @memcpy(std.mem.sliceAsBytes(out), try self.rig.bytes(dst, out.len * 4));
    }

    pub fn run(self: *Case) !void {
        const sh = self.shape;
        const p: cuda.grouped.Plan = .{ .items = self.plan_use.items, .counts = self.plan_use.counts, .members = self.plan_use.members, .rank = 0, .hist = 0 };
        var a = cuda.experts.RowsExperts.argsOfIdx(self.dx, sh.k, self.slots(), self.dw_idx, self.dtbl, sh.k / 32, sh.n / 32, p, self.out, sh.n);
        const nb = sh.n / 32;
        if (isFexp(self.form)) {
            const wn: usize = if (isUp(self.form)) 2 else 4;
            const f = if (isUp(self.form)) self.f.fexp_up_idx else self.f.fexp_down_idx;
            try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(self.plan_use.n * ((nb + wn - 1) / wn)) }, .block = .{ .x = 256 }, .shared = tk.fexp_idx_smem }, self.rig.s, &a);
        } else {
            const f = if (isUp(self.form)) self.f.rows_up_idx else self.f.rows_down_idx;
            const grid = @min((self.plan_use.n * nb + 3) / 4, 4096);
            try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(grid) }, .block = .{ .x = 128 } }, self.rig.s, &a);
        }
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *Case) ![]const u8 {
        const sh = self.shape;
        const p: cuda.grouped.Plan = .{ .items = self.plan_use.items, .counts = self.plan_use.counts, .members = self.plan_use.members, .rank = 0, .hist = 0 };
        var a = cuda.experts.Affine4Experts.argsOf(self.dx, sh.k, self.slots(), self.dw_raw, sh.k / 32, sh.n / 32, p, self.base, sh.n);
        const nb = sh.n / 32;
        if (isFexp(self.form)) {
            const wn: usize = if (isUp(self.form)) 2 else 4;
            const f = if (isUp(self.form)) self.f.fexp_up else self.f.fexp_down;
            try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(self.plan_use.n * ((nb + wn - 1) / wn)) }, .block = .{ .x = 256 }, .shared = tk.fexp_smem }, self.rig.s, &a);
        } else {
            const f = if (isUp(self.form)) self.f.rows_up else self.f.rows_down;
            const grid = @min((self.plan_use.n * nb + 3) / 4, 4096);
            try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(grid) }, .block = .{ .x = 128 } }, self.rig.s, &a);
        }
        try self.rig.s.synchronize();
        return self.rig.bytes(self.base, self.count() * c.size(spec(self.form).out));
    }

    pub fn count(self: *Case) usize {
        return self.shape.rows * self.shape.n;
    }

    fn bf(v: f64) f64 {
        return c.fromBf16(c.toBf16(@floatCast(v)));
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        const n = self.shape.n;
        if (isUp(self.form)) {
            for (want, mag, self.gs, self.us) |*w, *m, gv, uv| {
                const bg = bf(gv);
                w.* = bg / (1 + @exp(-bg)) * bf(uv);
                m.* = 0;
            }
            return;
        }
        for (0..self.shape.rows) |p| for (0..n) |j| {
            const o = self.aff.items[self.expert[p]].one(p, j);
            want[p * n + j] = o[0];
            mag[p * n + j] = o[1];
        };
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        const a = self.a;
        const n = self.shape.n;
        const t = self.tokens();
        const all = try a.alloc(f64, self.aff.items.len * t * n);
        defer a.free(all);
        for (self.aff.items, 0..) |f, m| try f.simulate(acc, order, all[m * t * n ..][0 .. t * n]);
        for (0..self.shape.rows) |p| for (0..n) |j| {
            const at = self.tokenOf(p) * n + j;
            const s0 = all[self.expert[p] * t * n + at];
            if (isUp(self.form)) {
                const bg = bf(s0);
                out[p * n + j] = bg / (1 + @exp(-bg)) * bf(all[(experts_n + self.expert[p]) * t * n + at]);
            } else out[p * n + j] = s0;
        };
    }
};

pub const Set = struct {
    a: std.mem.Allocator,
    rows_mod: cuda.Module,
    fexp_mod: cuda.Module,
    pack_mod: cuda.Module,
    fns: Fns,
    cases: [std.enums.values(Form).len]Case,

    pub fn init(gpu: anytype, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const kk = cuda.kernels;
        const self = try a.create(Set);
        errdefer a.destroy(self);
        self.a = a;
        self.rows_mod = try cuda.Module.load(gpu.d, kk.experts_rows);
        errdefer self.rows_mod.unload();
        self.fexp_mod = try cuda.Module.load(gpu.d, kk.flashnext_fexp);
        errdefer self.fexp_mod.unload();
        self.pack_mod = try cuda.Module.load(gpu.d, kk.experts_pack);
        errdefer self.pack_mod.unload();
        self.fns = .{
            .rows_up = try self.rows_mod.function(cuda.experts.RowsExperts.symbols.up),
            .rows_down = try self.rows_mod.function(cuda.experts.RowsExperts.symbols.down),
            .rows_up_idx = try self.rows_mod.function(cuda.experts.RowsExperts.symbols.up_idx),
            .rows_down_idx = try self.rows_mod.function(cuda.experts.RowsExperts.symbols.down_idx),
            .fexp_up = try self.fexp_mod.function(tk.cubin_fexp_up),
            .fexp_down = try self.fexp_mod.function(tk.cubin_fexp_down),
            .fexp_up_idx = try self.fexp_mod.function(tk.cubin_fexp_idx_up),
            .fexp_down_idx = try self.fexp_mod.function(tk.cubin_fexp_idx_down),
            .pack = try self.pack_mod.function(fexp_k.pack_symbol),
            .pack_idx = try self.rows_mod.function(scale_idx.pack_idx_symbol),
        };
        try self.fns.fexp_up.allowDynamicShared(tk.fexp_smem);
        try self.fns.fexp_down.allowDynamicShared(tk.fexp_smem);
        try self.fns.fexp_up_idx.allowDynamicShared(tk.fexp_idx_smem);
        try self.fns.fexp_down_idx.allowDynamicShared(tk.fexp_idx_smem);
        for (std.enums.values(Form), &self.cases) |form, *cs| {
            cs.* = .{ .rig = .{ .gpu = gpu, .s = s }, .form = form, .f = &self.fns };
            try list.append(a, cs.kernel());
        }
        return self;
    }

    pub fn deinit(self: *Set) void {
        for (&self.cases) |*cs| cs.deinit();
        self.pack_mod.unload();
        self.fexp_mod.unload();
        self.rows_mod.unload();
        self.a.destroy(self);
    }
};
