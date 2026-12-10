//! Model-level Metal 4 NAX Q8 weight cache and mlx8 projection/HC dispatch for Qwen4.
const std = @import("std");
const Bf16Mod = @import("metal_bf16.zig");
const nax_mod = @import("metal_nax_q8.zig");

pub fn supported(comptime M: type) bool {
    return @hasDecl(M, "Device") and @hasDecl(M, "Buffer") and @hasDecl(M, "Library") and
        @hasDecl(M, "Pipeline") and @hasDecl(M, "ResourceOptions") and @hasDecl(M.Device, "tensorUnits") and
        @hasDecl(M.Device, "buffer") and @hasDecl(M.Buffer, "slice") and @hasDecl(M.Buffer, "contents");
}

pub fn Cache(comptime M: type, comptime Model: type) type {
    if (!supported(M)) {
        return struct {
            enabled: bool = false,
            pub fn project(_: *const @This(), _: anytype, _: Model.Matrix, _: anytype, _: anytype) !bool {
                return false;
            }
            pub fn deinit(_: *@This()) void {}
            pub fn prepare(_: *@This(), _: std.mem.Allocator, _: anytype, _: *const Model) void {}
            pub fn encodeSingle(_: *const @This(), _: anytype, _: Model.Matrix, _: anytype, _: anytype, _: bool) bool {
                return false;
            }
            pub fn encodePacked(_: *const @This(), _: anytype, _: []const Model.Matrix, _: anytype, _: anytype) !bool {
                return false;
            }
            pub fn hcFused(_: *const @This(), _: anytype, _: anytype, _: anytype, _: anytype, _: anytype, _: anytype, _: anytype, _: f32) !bool {
                return false;
            }
            pub fn hcFusedPreNormed(_: *const @This(), _: anytype, _: anytype, _: usize, _: anytype, _: anytype, _: anytype) !bool {
                return false;
            }
        };
    }
    const Nax = nax_mod.Engine(M);
    return struct {
        const Self = @This();
        pub const Engine = Nax;
        const FusedPack = struct {
            weight: Nax.Weight,
            count: u8,
            keys: [4]usize,
        };
        const min_rows: usize = 1;
        const min_hc_rows: usize = 1;
        const max_rows: usize = 128;

        enabled: bool = false,
        a: ?std.mem.Allocator = null,
        engine: ?Nax = null,
        weights: std.AutoHashMapUnmanaged(usize, Nax.Weight) = .empty,
        hc_up: std.AutoHashMapUnmanaged(usize, Nax.Weight) = .empty,
        packs: std.AutoHashMapUnmanaged(usize, FusedPack) = .empty,

        pub fn deinit(self: *Self) void {
            if (self.a) |alloc| {
                var wit = self.weights.valueIterator();
                while (wit.next()) |w| w.deinit();
                self.weights.deinit(alloc);
                var hit = self.hc_up.valueIterator();
                while (hit.next()) |w| w.deinit();
                self.hc_up.deinit(alloc);
                var pit = self.packs.valueIterator();
                while (pit.next()) |fp| fp.weight.deinit();
                self.packs.deinit(alloc);
                if (self.engine) |*eng| eng.deinit();
                self.engine = null;
                self.a = null;
            }
        }

        pub fn naxEngine(self: *const Self) ?*const Nax {
            if (self.engine) |*eng| return eng;
            return null;
        }

        fn srcFromMatrix(m: Model.Matrix, n_tile: u32) ?Nax.Mlx8Src {
            if (m.exl3_halves != 0) return null;
            const p = m.params;
            if (p.format != .mlx8 or p.group != 64 or p.scale_kind != .bf16) return null;
            const n: usize = @intCast(p.n);
            const kk: usize = @intCast(p.k);
            if (n == 0 or (n % n_tile) != 0 or kk == 0 or (kk & 63) != 0) return null;
            return .{
                .w = @ptrCast(@alignCast(m.weight.contents())),
                .s = @ptrCast(@alignCast(m.scales.contents())),
                .b = @ptrCast(@alignCast(m.biases.contents())),
                .n = n,
            };
        }

        fn isMlx8G64(m: Model.Matrix) bool {
            return m.exl3_halves == 0 and m.params.format == .mlx8 and m.params.group == 64 and m.params.scale_kind == .bf16;
        }

        fn packSingle(self: *Self, alloc: std.mem.Allocator, device: M.Device, m: Model.Matrix) void {
            const src = srcFromMatrix(m, 32) orelse return;
            const key = @intFromPtr(m.weight.id);
            if (self.weights.contains(key)) return;
            const w = Nax.packMlx8Concat(device, &.{src}, @intCast(m.params.k), 32) catch return;
            self.weights.put(alloc, key, w) catch w.deinit();
        }

        fn packHcUp(self: *Self, alloc: std.mem.Allocator, device: M.Device, m: Model.Matrix) void {
            if (m.params.k != 256) return;
            const src = srcFromMatrix(m, 16) orelse return;
            const key = @intFromPtr(m.weight.id);
            if (self.hc_up.contains(key)) return;
            const w = Nax.packMlx8Concat(device, &.{src}, 256, 16) catch return;
            self.hc_up.put(alloc, key, w) catch w.deinit();
        }

        fn packGroup(self: *Self, alloc: std.mem.Allocator, device: M.Device, mats: []const Model.Matrix) bool {
            if (mats.len < 2 or mats.len > 4) return false;
            const k: usize = @intCast(mats[0].params.k);
            var srcs: [4]Nax.Mlx8Src = undefined;
            var keys: [4]usize = @splat(0);
            for (mats, 0..) |m, i| {
                if (@as(usize, @intCast(m.params.k)) != k) return false;
                srcs[i] = srcFromMatrix(m, 32) orelse return false;
                keys[i] = @intFromPtr(m.weight.id);
            }
            if (self.packs.contains(keys[0])) return true;
            const w = Nax.packMlx8Concat(device, srcs[0..mats.len], k, 32) catch return false;
            self.packs.put(alloc, keys[0], .{ .weight = w, .count = @intCast(mats.len), .keys = keys }) catch {
                w.deinit();
                return false;
            };
            return true;
        }

        pub fn prepare(self: *Self, alloc: std.mem.Allocator, device: M.Device, model: *const Model) void {
            if (!self.enabled or self.engine != null or !device.tensorUnits()) return;
            var has_mlx8 = false;
            for (model.layers) |lyr| {
                if (isMlx8G64(lyr.attention.up)) {
                    has_mlx8 = true;
                    break;
                }
            }
            if (!has_mlx8) return;
            const eng = Nax.load(device) catch |err| {
                std.log.warn("qwen4 nax_q8 load skipped: {s}", .{@errorName(err)});
                return;
            };
            self.a = alloc;
            self.engine = eng;
            for (model.layers) |lyr| {
                switch (lyr.mixer) {
                    .linear => |w| {
                        _ = self.packGroup(alloc, device, &.{ w.qkv, w.z });
                        self.packSingle(alloc, device, w.out);
                    },
                    .indexed => |w| {
                        if (!self.packGroup(alloc, device, &.{ w.q, w.k, w.v, w.index })) {
                            _ = self.packGroup(alloc, device, &.{ w.q, w.k, w.v });
                        }
                        self.packSingle(alloc, device, w.out);
                    },
                }
                self.packHcUp(alloc, device, lyr.attention.up);
                self.packHcUp(alloc, device, lyr.mlp.up);
                if (lyr.ple) |pw| {
                    if (!self.packGroup(alloc, device, &.{ pw.key, pw.value })) {
                        self.packSingle(alloc, device, pw.key);
                        self.packSingle(alloc, device, pw.value);
                    }
                }
            }
            self.packHcUp(alloc, device, model.readout.up);
            self.packSingle(alloc, device, model.head);
            std.log.info("qwen4 nax_q8: active ({d} singles, {d} packs, {d} hc_up)", .{
                self.weights.count(),
                self.packs.count(),
                self.hc_up.count(),
            });
        }

        pub fn project(self: *const Self, g: anytype, w: Model.Matrix, x: anytype, y: anytype) !bool {
            if (!self.enabled or self.engine == null) return false;
            return self.encodeSingle(try g.encoder(), w, x, y, true);
        }

        pub fn encodeSingle(self: *const Self, enc: M.ComputeEncoder, w: Model.Matrix, x: anytype, y: anytype, emit_barrier: bool) bool {
            if (!self.enabled) return false;
            const eng = &(self.engine orelse return false);
            if (x.rows < min_rows or x.rows > max_rows) return false;
            const nw = self.weights.get(@intFromPtr(w.weight.id)) orelse return false;
            eng.encodeDense(enc, nw, x.buffer, x.offset, y.buffer, y.offset, x.rows, @intCast(w.params.n), emit_barrier);
            return true;
        }

        pub fn encodePacked(self: *const Self, g: anytype, matrices: []const Model.Matrix, x: anytype, out: anytype) !bool {
            if (!self.enabled) return false;
            const eng = &(self.engine orelse return false);
            if (matrices.len < 2 or x.rows < min_rows or x.rows > max_rows) return false;
            const fp = self.packs.get(@intFromPtr(matrices[0].weight.id)) orelse return false;
            const cnt: usize = fp.count;
            if (matrices.len < cnt) return false;
            for (0..cnt) |i| {
                if (@intFromPtr(matrices[i].weight.id) != fp.keys[i]) return false;
                if (matrices[i].params.k != @as(c_int, @intCast(x.width))) return false;
            }
            var total_n: usize = 0;
            for (matrices) |m| {
                if (m.params.k != @as(c_int, @intCast(x.width))) return false;
                total_n += @intCast(m.params.n);
            }
            if (out.rows != x.rows or out.width != total_n) return error.Qwen4ProjectionShape;
            const all_fused = (cnt == matrices.len);
            if (!all_fused) {
                const Bf16 = Bf16Mod.Kernels(M);
                if (g.bf16 == null) return false;
                for (matrices[cnt..]) |m| {
                    var p = m.params;
                    p.rows = @intCast(x.rows);
                    if (m.exl3_halves != 0 or !Bf16.canHandle(p, x.offset)) return false;
                }
            }
            const enc = try g.encoder();
            eng.encodeDense(enc, fp.weight, x.buffer, x.offset, out.buffer, out.offset, x.rows, out.width, all_fused);
            if (!all_fused) {
                const fast = &(g.bf16.?);
                var col: usize = fp.weight.n;
                for (matrices[cnt..]) |m| {
                    var p = m.params;
                    p.rows = @intCast(x.rows);
                    fast.encode(enc, p, x.buffer, x.offset, m.weight, out.buffer, out.offset, out.width, col, false);
                    col += @intCast(m.params.n);
                }
                enc.barrier();
            }
            return true;
        }

        fn hcBody(
            self: *const Self,
            enc: M.ComputeEncoder,
            hc: anytype,
            norm_buf: M.Buffer,
            norm_off: usize,
            low: anytype,
            mixed: anytype,
            inject_out: anytype,
            rows: usize,
            hidden: usize,
            streams: usize,
        ) bool {
            if (!self.enabled) return false;
            const eng = &(self.engine orelse return false);
            if (streams != 4 or hc.up.params.k != 256 or (hidden & 15) != 0) return false;
            if (rows < min_hc_rows or rows > max_rows) return false;
            if (!isMlx8G64(hc.down)) return false;
            if (inject_out != null) {
                const iw = hc.inject orelse return false;
                if (!isMlx8G64(iw)) return false;
            }
            const w_up = self.hc_up.get(@intFromPtr(hc.up.weight.id)) orelse return false;
            const inj = if (inject_out != null) hc.inject.? else hc.down;
            const iout = inject_out orelse low;
            const n_inj: usize = if (inject_out != null) @intCast(inj.params.n) else 0;
            eng.encodeHcDownInject(
                enc,
                norm_buf,
                norm_off,
                hc.down.weight,
                hc.down.scales,
                hc.down.biases,
                inj.weight,
                inj.scales,
                inj.biases,
                low.buffer,
                low.offset,
                iout.buffer,
                iout.offset,
                rows,
                @intCast(hc.down.params.k),
                @intCast(hc.down.params.n),
                n_inj,
                streams,
            );
            eng.encodeHcUpMix(enc, w_up, low.buffer, low.offset, norm_buf, norm_off, mixed.buffer, mixed.offset, rows, hidden, streams, true);
            return true;
        }

        pub fn hcFused(self: *const Self, g: anytype, hc: anytype, h: anytype, normed: anytype, low: anytype, mixed: anytype, inject_out: anytype, eps: f32) !bool {
            if (!self.enabled) return false;
            const fast = if (g.bf16) |*f| f else return false;
            if (!hc.norm.prepared or !isMlx8G64(hc.down)) return false;
            if ((h.offset & 7) != 0 or (normed.offset & 15) != 0 or (low.offset & 15) != 0 or (g.c.hidden & 3) != 0) return false;
            if (h.rows < min_hc_rows or h.rows > max_rows or g.c.streams != 4 or hc.up.params.k != 256) return false;
            if (self.hc_up.get(@intFromPtr(hc.up.weight.id)) == null) return false;
            const enc = try g.encoder();
            fast.hcNormFused(enc, h.rows, g.c.hidden, g.c.streams, eps, h.buffer, h.offset, hc.norm.buffer, normed.buffer, normed.offset);
            return self.hcBody(enc, hc, normed.buffer, normed.offset, low, mixed, inject_out, h.rows, g.c.hidden, g.c.streams);
        }

        pub fn hcFusedPreNormed(self: *const Self, g: anytype, hc: anytype, rows: usize, low: anytype, mixed: anytype, inject_out: anytype) !bool {
            if (!self.enabled) return false;
            const pn = g.pre_normed orelse return false;
            if (rows > g.pre_normed_rows or (low.offset & 15) != 0 or (g.c.hidden & 3) != 0) return false;
            return self.hcBody(try g.encoder(), hc, pn, 0, low, mixed, inject_out, rows, g.c.hidden, g.c.streams);
        }
    };
}
