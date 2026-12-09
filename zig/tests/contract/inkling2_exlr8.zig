//! Mini A12 composition identity: actual family calls versus host-selected jobs and direct core launches.
const std = @import("std");
const ex = @import("core").exlr8;
const contract = @import("contract");
const c = contract.spec;
const g = contract.gates;
pub const jobs = @import("family").exlr8_contract.jobs;
pub const Cuda = @import("cuda_inkling2_exlr8.zig");
pub const Metal = @import("metal_inkling2_exlr8.zig");
pub const H = jobs.hidden;
pub const I = jobs.intermediate;
pub const T = jobs.top;
pub const N = jobs.window * T;
pub const sizes = [_]usize{ 16 * H * 4, 2 * N * I * 2, N * I * 2, N * I * 4, N * H * 4, N * 18 * 48, N * 18 * 48, 2 * N * 4, N * 4, N * 4, N * 4 };
pub const Variant = enum { plain, invalid, boundary };
const Kind = enum { input, candidate, baseline };

/// Bounded synthetic stored units: mixed K2/K3 pmcgx, nonuniform signed scales, real Mini geometry.
const Source = struct {
    a: std.mem.Allocator,
    signs_in: [H]i8,
    signs_out: [H]i8,
    pub fn signs(s: *const Source) jobs.Signs {
        return .{ .in = &s.signs_in, .out = &s.signs_out };
    }
    pub fn half(s: *const Source, e: usize, proj: ex.experts.Proj, u: usize) !ex.experts.Half {
        const k: u8 = @intCast(2 + e % 2);
        const bytes = try s.a.alloc(u8, H * 16 * @as(usize, k));
        for (bytes, 0..) |*v, i| v.* = @truncate(i *% 37 +% u *% 11 +% e *% 71 +% @as(usize, @backingInt(proj)) *% 19);
        const chan = try s.a.alloc(f16, 128);
        const block = try s.a.alloc(f16, 18);
        for (chan, 0..) |*v, i| v.* = @as(f16, if ((i + u) % 3 == 0) -1 else 1) * @as(f16, @floatFromInt(1 + (i + u + e) % 5)) / 32;
        for (block, 0..) |*v, i| v.* = @as(f16, @floatFromInt(1 + (i + e) % 4)) / 16;
        return .{ .k = k, .book = .pmcgx, .dims = H, .proj = proj, .trellis = bytes, .chan = chan, .block = block, .signs = &s.signs_in, .checksum = 0, .base_verified = true };
    }
};

/// All allocations have independent payloads and 256-byte end guards, including production scratch and tables.
pub fn Rig(comptime B: type) type {
    return struct {
        const R = @This();
        const Slot = struct { buf: B.Buffer, len: usize, kind: Kind };
        backend: B,
        slots: std.ArrayList(Slot) = .empty,
        got: std.ArrayList(u8) = .empty,
        want: std.ArrayList(u8) = .empty,
        seen: std.ArrayList(u8) = .empty,
        pub fn reset(r: *R) void {
            for (r.slots.items) |s| r.backend.free(s.buf);
            r.slots.clearRetainingCapacity();
        }
        pub fn deinit(r: *R) void {
            r.reset();
            r.slots.deinit(r.backend.a);
            r.got.deinit(r.backend.a);
            r.want.deinit(r.backend.a);
            r.seen.deinit(r.backend.a);
            r.backend.deinit();
        }
        pub fn put(r: *R, data: ?[]const u8, len: usize, kind: Kind) !B.Buffer {
            const bytes = try r.backend.a.alloc(u8, len + 256);
            defer r.backend.a.free(bytes);
            @memset(bytes[0..len], 0xff);
            @memset(bytes[len..], 0xa5);
            if (data) |d| @memcpy(bytes[0..len], d);
            const buf = try r.backend.alloc(bytes);
            errdefer r.backend.free(buf);
            try r.slots.append(r.backend.a, .{ .buf = buf, .len = len, .kind = kind });
            return buf;
        }
        fn gather(r: *R, kind: Kind, out: *std.ArrayList(u8)) ![]const u8 {
            out.clearRetainingCapacity();
            for (r.slots.items) |s| if (s.kind == kind) {
                const at = out.items.len;
                try out.resize(r.backend.a, at + s.len);
                try r.backend.read(s.buf, 0, out.items[at..]);
            };
            return out.items;
        }
        pub fn outputBytes(r: *R) ![]const u8 {
            return r.gather(.candidate, &r.got);
        }
        pub fn inputBytes(r: *R) ![]const u8 {
            return r.gather(.input, &r.seen);
        }
        pub fn intact(r: *R) !bool {
            var tail: [256]u8 = undefined;
            for (r.slots.items) |s| {
                try r.backend.read(s.buf, s.len, &tail);
                for (tail) |v| if (v != 0xa5) return false;
            }
            return true;
        }
        pub fn overlap(_: *R) bool {
            return false; // each put owns a distinct allocation; only the declared input ones vector is shared
        }
    };
}

pub fn Probe(comptime B: type) type {
    return struct {
        const P = @This();
        pub const Buffer = B.Buffer;
        rig: Rig(B),
        variant: Variant,
        name: []const u8,
        rows: usize = 0,
        tables: [5]Buffer = undefined,
        x: Buffer = undefined,
        ids: Buffer = undefined,
        weights: Buffer = undefined,
        parts: [2][11]Buffer = undefined,
        per: [2]Buffer = undefined,
        out: [2]Buffer = undefined,
        witness_z: Buffer = undefined,
        witness_sv: Buffer = undefined,
        witness_scales: Buffer = undefined,
        witness_signs: Buffer = undefined,
        witness_ids: Buffer = undefined,
        witness_weights: Buffer = undefined,
        witness_per: [2]Buffer = undefined,
        witness_out: [2]Buffer = undefined,
        ds: [128]jobs.Descriptor = undefined,
        picks: [17 * T]i32 = undefined,

        pub fn kernel(p: *P) g.Kernel {
            return .{ .ctx = p, .vt = &g.hooks(P), .control = if (p.variant == .boundary) .shapes else null, .spec = .{
                .name = p.name,
                .accum = .none,
                .depth = struct {
                    fn f(_: c.Shape) usize {
                        return 0;
                    }
                }.f,
                .out = .raw,
                .replaces = "direct core EXLR8 sequence, softcap4/25, per-expert BF16 then family weighted sum (A12)",
                .nan = .{ .stated = "every stage's bytes, including NaN payloads, equal the direct A12 sequence" },
                .served = &.{ .{ .rows = 1, .n = H, .k = I }, .{ .rows = 2, .n = H, .k = I }, .{ .rows = 16, .n = H, .k = I }, .{ .rows = 17, .n = H, .k = I } },
            } };
        }
        pub fn prepare(p: *P, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
            if (shape.n != H or shape.k != I or shape.rows == 0 or shape.rows > 17) return false;
            p.rig.reset();
            p.rows = shape.rows;
            var arena: std.heap.ArenaAllocator = .init(p.rig.backend.a);
            defer arena.deinit();
            const a = arena.allocator();
            var src: Source = .{ .a = a, .signs_in = undefined, .signs_out = undefined };
            for (&src.signs_in, &src.signs_out, 0..) |*i, *o, j| {
                i.* = if (j % 3 == 0) -1 else 1;
                o.* = if (j % 5 == 0) -1 else 1;
            }
            const pack = try jobs.Layer.init(a, src, 2);
            for (&p.ds, 0..) |*d, e| d.* = pack.descriptors[e % 2];
            const data = [_][]const u8{ pack.pack.bytes.items, std.mem.sliceAsBytes(pack.pack.halves.items), std.mem.sliceAsBytes(pack.pack.signs.items), std.mem.sliceAsBytes(pack.pack.bases.items), std.mem.asBytes(&p.ds) };
            for (&p.tables, data) |*b, bytes| b.* = try p.rig.put(bytes, bytes.len, .input);
            const input = try a.alloc(u16, p.rows * H);
            for (input, 0..) |*v, j| v.* = contract.bf16_round.bits(@as(f32, @floatFromInt(@as(i32, @intCast((j * 17 + seed % 97) % 193)) - 96)) / 32);
            if (fill == .nonfinite) for ([_]u16{ 0x7fc1, 0x7f80, 0xff80, 0x7fc3 }, 0..) |v, j| {
                input[j * H] = v;
            };
            for (p.picks[0 .. p.rows * T], 0..) |*id, j| {
                id.* = @intCast((j * 31 + j / T * 7) % 128);
                if (j % T == 3) id.* = 127;
                if (j % T == 4) id.* = 127;
                if (p.variant == .invalid and (j % 5 == 0 or j / T == p.rows - 1)) id.* = if (j % 2 == 0) -1 else 128;
            }
            const weights = try a.alloc(f32, p.rows * T);
            for (weights, 0..) |*v, j| v.* = @as(f32, @floatFromInt(1 + j % 7)) / 37;
            p.x = try p.rig.put(std.mem.sliceAsBytes(input), input.len * 2, .input);
            p.ids = try p.rig.put(std.mem.sliceAsBytes(p.picks[0 .. p.rows * T]), p.rows * T * 4, .input);
            p.weights = try p.rig.put(std.mem.sliceAsBytes(weights), weights.len * 4, .input);
            const ones: [N]f32 = @splat(1);
            const one = try p.rig.put(std.mem.asBytes(&ones), N * 4, .input);
            for (0..2) |r| {
                const kind: Kind = if (r == 0) .candidate else .baseline;
                for (sizes[0..10], 0..) |len, i| p.parts[r][i] = try p.rig.put(null, len, kind);
                p.parts[r][10] = one;
                p.per[r] = try p.rig.put(null, B.perBytes(p.rows), kind);
                p.out[r] = try p.rig.put(null, p.rows * H * 2, kind);
                p.witness_per[r] = try p.rig.put(null, B.perBytes(1), kind);
                p.witness_out[r] = try p.rig.put(null, H * 2, kind);
            }
            const z = try a.alloc(f32, T * H);
            @memset(z, 0);
            @memset(z[0..128], 257.0 / 256.0);
            @memset(z[H..][0..128], 129.0 / 128.0);
            const sv: [T]u32 = @splat(0);
            const scales: [18]f16 = @splat(1);
            const signs: [H]i8 = @splat(1);
            const ids = [_]i32{ 0, 1, 2, 3, 4, 5, 6, 7 };
            const w = [_]f32{ 4, 4, 0, 0, 0, 0, 0, 0 };
            p.witness_z = try p.rig.put(std.mem.sliceAsBytes(z), T * H * 4, .input);
            p.witness_sv = try p.rig.put(std.mem.asBytes(&sv), @sizeOf(@TypeOf(sv)), .input);
            p.witness_scales = try p.rig.put(std.mem.asBytes(&scales), 36, .input);
            p.witness_signs = try p.rig.put(std.mem.asBytes(&signs), H, .input);
            p.witness_ids = try p.rig.put(std.mem.asBytes(&ids), 32, .input);
            p.witness_weights = try p.rig.put(std.mem.asBytes(&w), 32, .input);
            return true;
        }
        pub fn run(p: *P) !void {
            try p.rig.backend.family(p);
            try p.witness(0, p.variant == .boundary);
        }
        fn witness(p: *P, r: usize, moved: bool) !void {
            const b = &p.rig.backend;
            try b.begin();
            const fan: ex.job.Combine = .{ .rows = T, .slots = 1, .z_stride = H, .y_stride = H, .z_slot = H, .sign = 0, .per_row = 1 };
            try b.fan(p.witness_z, p.parts[r][10], p.witness_sv, p.witness_scales, p.witness_signs, B.perPick(p.witness_per[r], 1), 0, fan);
            try b.finish(B.perPick(p.witness_per[r], 1), p.witness_ids, p.witness_weights, p.witness_out[r], 1);
            if (moved) try b.fan(p.witness_z, p.witness_weights, p.witness_sv, p.witness_scales, p.witness_signs, p.witness_out[r], 0, .{ .rows = 1, .slots = T, .z_stride = T * H, .y_stride = H, .z_slot = H, .sign = 0, .per_row = 1 });
            try b.end();
        }
        pub fn replaced(p: *P) ![]const u8 {
            const b = &p.rig.backend;
            var start: usize = 0;
            while (start < p.rows) {
                const n = @min(16, p.rows - start);
                const s = n * T;
                var ids: [N]i32 = undefined;
                for (ids[0..s], p.picks[start * T ..][0..s]) |*o, id| o.* = if (id < 0 or id >= 128) 0 else id;
                var gu: [N * 18]jobs.Job = undefined;
                var down: [N * 18]jobs.Job = undefined;
                var members: [2 * N]u32 = undefined;
                var suh: [N]u32 = undefined;
                var sv: [N]u32 = undefined;
                try jobs.select(&p.ds, ids[0..s], gu[0 .. s * 18], down[0 .. s * 18], members[0 .. 2 * s], suh[0..s], sv[0..s]);
                const lists = [_][]const u8{ std.mem.sliceAsBytes(gu[0 .. s * 18]), std.mem.sliceAsBytes(down[0 .. s * 18]), std.mem.sliceAsBytes(members[0 .. 2 * s]), std.mem.sliceAsBytes(suh[0..s]), std.mem.sliceAsBytes(sv[0..s]) };
                for (lists, 5..) |bytes, i| try b.write(p.parts[1][i], bytes);
                const q = p.parts[1];
                try b.begin();
                try b.rotate(p.x, start * H * 2, q[0], .{ .rows = @intCast(n), .x_stride = H, .r_stride = H, .sign = 0 }, 18, 1, null, p.tables);
                try b.project(q[0], q[1], q[5], s * 18, .{ .rows = 1, .x_stride = H, .y_stride = I, .y_f32 = 0 }, q[7], p.tables);
                try b.activate(q[1], q[2], s);
                try b.rotate(q[2], 0, q[3], .{ .rows = @intCast(n), .x_stride = T * I, .r_stride = T * I, .slot_cols = I, .scales = 1, .row_slots = T }, 9, T, q[8], p.tables);
                try b.project(q[3], q[4], q[6], s * 18, .{ .rows = 1, .x_stride = I, .y_stride = H, .y_f32 = 1 }, q[7], p.tables);
                try b.fan(q[4], q[10], q[9], p.tables[1], p.tables[2], B.perPick(p.per[1], p.rows), start * T * H * 2, .{ .rows = @intCast(s), .slots = 1, .z_stride = H, .y_stride = H, .z_slot = H, .sign = H, .per_row = 1 });
                try b.end();
                start += n;
            }
            try b.begin();
            try b.finish(B.perPick(p.per[1], p.rows), p.ids, p.weights, p.out[1], p.rows);
            try b.end();
            try p.witness(1, false);
            var witness_word: [2]u8 = undefined;
            try b.read(p.witness_out[1], 0, &witness_word);
            if (std.mem.readInt(u16, &witness_word, .little) != 0x4100) return error.A12WitnessFailed;
            if (p.variant == .invalid) {
                var last: [H]u16 = undefined;
                try b.read(p.out[1], (p.rows - 1) * H * 2, std.mem.asBytes(&last));
                for (last) |v| if (v != 0) return error.InvalidRouteContributed;
            }
            if (!try p.rig.intact()) return error.DamagedExlr8Guard;
            return p.rig.gather(.baseline, &p.rig.want);
        }
        pub fn check(p: *P, _: g.Gate) !?[]const u8 {
            const got = try p.rig.outputBytes();
            return if (std.mem.eql(u8, got, try p.replaced())) null else "complete-call stage bytes differ";
        }
        pub fn count(_: *P) usize {
            return 0;
        }
        pub fn reference(_: *P, _: []f64, _: []f64) !void {}
    };
}

pub fn Suite(comptime B: type) type {
    return struct {
        const S = @This();
        a: std.mem.Allocator,
        probes: [3]Probe(B) = undefined,
        made: usize = 0,
        pub fn create(a: std.mem.Allocator, args: anytype, list: *std.ArrayList(g.Kernel), only: ?[]const u8) !*S {
            const s = try a.create(S);
            s.* = .{ .a = a };
            errdefer s.destroy();
            const names = [_][]const u8{ B.prefix ++ " inkling2 EXLR8 complete A12 plain", B.prefix ++ " inkling2 EXLR8 complete A12 invalid", B.prefix ++ " inkling2 EXLR8 complete A12 boundary" };
            for (std.meta.tags(Variant), names) |v, name| {
                if (only == null or std.mem.indexOf(u8, name, only.?) != null) {
                    const p = &s.probes[s.made];
                    p.* = .{ .rig = .{ .backend = try B.init(a, args) }, .variant = v, .name = name };
                    s.made += 1;
                    try list.append(a, p.kernel());
                }
            }
            return s;
        }
        pub fn destroy(s: *S) void {
            for (s.probes[0..s.made]) |*p| p.rig.deinit();
            s.a.destroy(s);
        }
    };
}

test "Mini EXLR8 A12 boundary witness distinguishes moving the per-expert BF16 round" {
    const bf = contract.bf16_round.bits;
    const widen = struct {
        fn f(x: u16) f32 {
            return @bitCast(@as(u32, x) << 16);
        }
    }.f;
    const a: f32 = 257.0 / 256.0;
    const b: f32 = 129.0 / 128.0;
    try std.testing.expectEqual(@as(u16, 0x4100), bf(widen(bf(a)) * 4 + widen(bf(b)) * 4));
    try std.testing.expectEqual(@as(u16, 0x4101), bf(a * 4 + b * 4));
    try std.testing.expectEqual(@as(usize, 2304), H);
    try std.testing.expectEqual(@as(usize, 1152), I);
}
