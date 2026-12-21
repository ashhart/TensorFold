//! Production RAM compression wiring: Rules.lossless_compress, TF_KV_COMPRESS_LOSSLESS=0 opt-out, and materialize.
const std = @import("std");
const sys = @import("sys");
const pc = @import("prompt_cache.zig");
const comp = @import("prompt_cache_compress.zig");
const ram = @import("prompt_cache_ram_compress.zig");
const image = @import("rows_image.zig");
const t = std.testing;

const Rng = struct {
    state: u64,
    fn next(self: *Rng) u64 {
        var s = self.state;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        self.state = s;
        return s;
    }
    fn gaussian(self: *Rng) f64 {
        var sum: f64 = 0;
        for (0..12) |_| sum += @as(f64, @floatFromInt(self.next() >> 11)) * (1.0 / 9007199254740992.0);
        return sum - 6.0;
    }
};

const ProdFake = struct {
    const row_bytes: usize = 256;
    const Kept = struct { at: u32, img: []u8 };

    gpa: std.mem.Allocator,
    prompt: []const u32 = &.{},
    at: u32 = 0,
    sum: u64 = 0,
    restored_ok: bool = true,
    spare_bytes: u64 = 4096,
    trim_calls: usize = 0,
    reuse_calls: usize = 0,
    live: usize = 0,

    fn snapshots(self: *ProdFake) pc.Snapshots {
        return .{
            .ptr = self,
            .vtable = &.{
                .bytes = bytesFn,
                .save = saveFn,
                .restore = restoreFn,
                .drop = dropFn,
                .spare = spareFn,
                .trim = trimFn,
                .reuses = reusesFn,
                .rows = &.{ .parts = partsFn, .gather = gatherFn, .blank = blankFn, .scatter = scatterFn },
            },
        };
    }

    fn of(ptr: *anyopaque) *ProdFake {
        return @ptrCast(@alignCast(ptr));
    }

    fn imgLen(at: u32) usize {
        return 16 + @as(usize, at) * row_bytes;
    }

    fn build(self: *const ProdFake, at: u32, out: []u8) void {
        var sum: u64 = 0;
        for (self.prompt[0..at]) |tok| sum = sum *% 31 +% tok;
        std.mem.writeInt(u64, out[0..8], at, .little);
        std.mem.writeInt(u64, out[8..16], sum, .little);
        var rng: Rng = .{ .state = sum ^ 0x51a7_9903 };
        var off: usize = 16;
        while (off + 2 <= out.len) : (off += 2) {
            const v: f32 = @floatCast(rng.gaussian() * 0.5);
            const w: u16 = @truncate(@as(u32, @bitCast(v)) >> 16);
            std.mem.writeInt(u16, out[off..][0..2], w, .little);
        }
    }

    fn bytesFn(_: *anyopaque, at: u32) u64 {
        return imgLen(at);
    }
    fn spareFn(ptr: *anyopaque) u64 {
        return of(ptr).spare_bytes;
    }
    fn trimFn(ptr: *anyopaque, target: u64) void {
        const self = of(ptr);
        self.trim_calls += 1;
        if (self.spare_bytes > target) self.spare_bytes = target;
    }
    fn reusesFn(ptr: *anyopaque, _: u32) bool {
        of(ptr).reuse_calls += 1;
        return false;
    }
    fn saveFn(ptr: *anyopaque, _: ?*anyopaque, at: u32) anyerror!pc.Saved {
        const self = of(ptr);
        const k = try self.gpa.create(Kept);
        errdefer self.gpa.destroy(k);
        k.* = .{ .at = at, .img = try self.gpa.alloc(u8, imgLen(at)) };
        self.build(at, k.img);
        self.live += 1;
        return k;
    }
    fn restoreFn(ptr: *anyopaque, _: ?*anyopaque, saved: pc.Saved) anyerror!void {
        const self = of(ptr);
        const k: *const Kept = @ptrCast(@alignCast(saved));
        const want = try self.gpa.alloc(u8, imgLen(k.at));
        defer self.gpa.free(want);
        self.build(k.at, want);
        self.restored_ok = self.restored_ok and std.mem.eql(u8, want, k.img);
        self.at = k.at;
        self.sum = std.mem.readInt(u64, k.img[8..16], .little);
    }
    fn dropFn(ptr: *anyopaque, saved: pc.Saved) void {
        const self = of(ptr);
        const k: *Kept = @ptrCast(@alignCast(saved));
        self.gpa.free(k.img);
        self.gpa.destroy(k);
        self.live -= 1;
    }
    fn partsFn(_: *anyopaque, at: u32, out: *std.ArrayList(image.Part), a: std.mem.Allocator) anyerror!void {
        try out.append(a, .{ .bytes = 16 });
        try out.append(a, .{ .bytes = @as(u64, at) * row_bytes, .row = row_bytes });
    }
    fn gatherFn(_: *anyopaque, saved: pc.Saved, ranges: []const image.Range, out: []u8) anyerror!void {
        const k: *const Kept = @ptrCast(@alignCast(saved));
        var pos: usize = 0;
        for (ranges) |r| {
            @memcpy(out[pos..][0..@intCast(r.len)], k.img[@intCast(r.off)..][0..@intCast(r.len)]);
            pos += @intCast(r.len);
        }
    }
    fn blankFn(ptr: *anyopaque, at: u32) anyerror!pc.Saved {
        const self = of(ptr);
        const k = try self.gpa.create(Kept);
        errdefer self.gpa.destroy(k);
        k.* = .{ .at = at, .img = try self.gpa.alloc(u8, imgLen(at)) };
        @memset(k.img, 0);
        self.live += 1;
        return k;
    }
    fn scatterFn(_: *anyopaque, saved: pc.Saved, ranges: []const image.Range, in: []const u8) anyerror!void {
        const k: *Kept = @ptrCast(@alignCast(saved));
        var pos: usize = 0;
        for (ranges) |r| {
            @memcpy(k.img[@intCast(r.off)..][0..@intCast(r.len)], in[pos..][0..@intCast(r.len)]);
            pos += @intCast(r.len);
        }
    }
};

test "prompt_cache_ram_prod: enableLosslessRam wires Store default-on, forwards capabilities, and honors env opt-out" {
    const a = t.allocator;
    const env_name = "TF_KV_COMPRESS_LOSSLESS";
    const old = if (sys.getenv(env_name)) |v| try a.dupeSentinel(u8, v, 0) else null;
    defer if (old) |v| {
        _ = sys.env.setenv(env_name, v, 1);
        a.free(v);
    } else {
        _ = sys.env.unsetenv(env_name);
    };

    var prompt: [300]u32 = undefined;
    for (&prompt, 0..) |*tok, i| tok.* = @intCast(1000 + i);
    const rules: pc.Rules = .{ .min_prompt = 0, .min_gap = 1 };

    // Default-on path: Store consumes Rules.lossless_compress=true, compresses RAM, and forwards spare/trim/reuses.
    _ = sys.env.unsetenv(env_name);
    var fake_on: ProdFake = .{ .gpa = a, .prompt = &prompt };
    var store_on = pc.Store.init(a, fake_on.snapshots(), rules, 1 << 24);
    defer store_on.deinit();
    try t.expect(store_on.rules.lossless_compress);
    try t.expect(try store_on.enableLosslessRam(.auto));
    try t.expect(store_on.family.vtable.compressed_ram);
    try t.expect(store_on.family.vtable.spare != null and store_on.family.vtable.trim != null and store_on.family.vtable.reuses != null);
    try t.expectEqual(@as(u64, 4096), store_on.spare());

    try t.expect(store_on.keep(&prompt, 256, null, &.{}, &.{}));
    try t.expectEqual(@as(usize, 0), fake_on.live);
    try t.expect(store_on.held < ProdFake.imgLen(256));
    try t.expect(fake_on.trim_calls >= 1);

    // Async LaneHost materialization produces a real native ProdFake.Kept and fails closed on bit-flip.
    const rc = store_on.ram_compress.?;
    const mat = try rc.materialize(store_on.entries.items[0].saved);
    try t.expectEqual(@as(usize, 1), fake_on.live);
    try fake_on.snapshots().vtable.restore(&fake_on, null, mat);
    try t.expect(fake_on.restored_ok);
    rc.dropMaterialized(mat);
    try t.expectEqual(@as(usize, 0), fake_on.live);

    const ent: *ram.CompressedEntry = @ptrCast(@alignCast(store_on.entries.items[0].saved));
    ent.payload.data[ent.payload.data.len / 2] ^= 0xff;
    try t.expectError(error.CorruptCompressedSnapshot, rc.materialize(store_on.entries.items[0].saved));
    try t.expectEqual(@as(usize, 0), fake_on.live);

    // Explicit opt-out via TF_KV_COMPRESS_LOSSLESS=0 leaves RAM uncompressed.
    try t.expectEqual(@as(c_int, 0), sys.env.setenv(env_name, "0", 1));
    var fake_off: ProdFake = .{ .gpa = a, .prompt = &prompt };
    var store_off = pc.Store.init(a, fake_off.snapshots(), rules, 1 << 24);
    defer store_off.deinit();
    try t.expect(!store_off.rules.lossless_compress);
    try t.expect(!try store_off.enableLosslessRam(.auto));
    try t.expect(!store_off.family.vtable.compressed_ram);
    try t.expect(store_off.keep(&prompt, 256, null, &.{}, &.{}));
    try t.expectEqual(@as(u64, ProdFake.imgLen(256)), store_off.held);
    try t.expectEqual(@as(usize, 1), fake_off.live);

    // Explicit opt-out via Rules.lossless_compress=false when env is unset also stays uncompressed.
    _ = sys.env.unsetenv(env_name);
    var rules_off = rules;
    rules_off.lossless_compress = false;
    var fake_rule_off: ProdFake = .{ .gpa = a, .prompt = &prompt };
    var store_rule_off = pc.Store.init(a, fake_rule_off.snapshots(), rules_off, 1 << 24);
    defer store_rule_off.deinit();
    try t.expect(!store_rule_off.rules.lossless_compress);
    try t.expect(!try store_rule_off.enableLosslessRam(.auto));
}

test "prompt_cache_ram_prod: multipart cuda_disk layout preserves part boundaries across save, restore, and materialize" {
    const a = t.allocator;
    const MultipartFake = struct {
        const words_bytes: usize = 16;
        const row_bytes: usize = 32;
        const planes: usize = 2;
        const mamba_bytes: usize = 4096;
        const Kept = struct { at: u32, words: [2]u64, kv: []u8, mamba: []u8 };

        gpa: std.mem.Allocator,
        live: usize = 0,
        gather_calls: usize = 0,
        scatter_calls: usize = 0,
        cross_part_violations: usize = 0,
        restored_ok: bool = true,

        const img_vtable: pc.rows.Image = .{ .parts = partsFn, .gather = gatherFn, .blank = blankFn, .scatter = scatterFn };
        const vtable: pc.Snapshots.VTable = .{
            .bytes = bytesFn,
            .save = saveFn,
            .restore = restoreFn,
            .drop = dropFn,
            .rows = &img_vtable,
        };

        fn snapshots(self: *@This()) pc.Snapshots {
            return .{ .ptr = self, .vtable = &vtable };
        }
        fn of(ptr: *anyopaque) *@This() {
            return @ptrCast(@alignCast(ptr));
        }
        fn kvBytes(at: u32) usize {
            return planes * @as(usize, at) * row_bytes;
        }
        fn totalBytes(at: u32) usize {
            return words_bytes + kvBytes(at) + mamba_bytes;
        }
        fn fillBf16(seed: u64, out: []u8) void {
            var rng: Rng = .{ .state = seed };
            var off: usize = 0;
            while (off + 2 <= out.len) : (off += 2) {
                const v: f32 = @floatCast(rng.gaussian() * 0.5);
                const w: u16 = @truncate(@as(u32, @bitCast(v)) >> 16);
                std.mem.writeInt(u16, out[off..][0..2], w, .little);
            }
        }
        fn build(at: u32, k: *Kept) void {
            k.words = .{ 0x5446_574f_5244_5331, at };
            fillBf16(0x1122_3344 ^ @as(u64, at), k.kv);
            fillBf16(0x9988_7766 ^ @as(u64, at), k.mamba);
        }
        fn bytesFn(_: *anyopaque, at: u32) u64 {
            return totalBytes(at);
        }
        fn saveFn(ptr: *anyopaque, _: ?*anyopaque, at: u32) anyerror!pc.Saved {
            const self = of(ptr);
            const k = try self.gpa.create(Kept);
            errdefer self.gpa.destroy(k);
            const kv = try self.gpa.alloc(u8, kvBytes(at));
            errdefer self.gpa.free(kv);
            const mamba = try self.gpa.alloc(u8, mamba_bytes);
            k.* = .{ .at = at, .words = .{ 0, 0 }, .kv = kv, .mamba = mamba };
            build(at, k);
            self.live += 1;
            return k;
        }
        fn restoreFn(ptr: *anyopaque, _: ?*anyopaque, saved: pc.Saved) anyerror!void {
            const self = of(ptr);
            const k: *const Kept = @ptrCast(@alignCast(saved));
            var want: Kept = .{ .at = k.at, .words = .{ 0, 0 }, .kv = try self.gpa.alloc(u8, kvBytes(k.at)), .mamba = try self.gpa.alloc(u8, mamba_bytes) };
            defer self.gpa.free(want.kv);
            defer self.gpa.free(want.mamba);
            build(k.at, &want);
            const ok = std.mem.eql(u64, &want.words, &k.words) and std.mem.eql(u8, want.kv, k.kv) and std.mem.eql(u8, want.mamba, k.mamba);
            self.restored_ok = self.restored_ok and ok;
        }
        fn dropFn(ptr: *anyopaque, saved: pc.Saved) void {
            const self = of(ptr);
            const k: *Kept = @ptrCast(@alignCast(saved));
            self.gpa.free(k.kv);
            self.gpa.free(k.mamba);
            self.gpa.destroy(k);
            self.live -= 1;
        }
        fn partsFn(_: *anyopaque, at: u32, out: *std.ArrayList(image.Part), alloc: std.mem.Allocator) anyerror!void {
            try out.append(alloc, .{ .bytes = words_bytes });
            for (0..planes) |_| try out.append(alloc, .{ .bytes = @as(u64, at) * row_bytes, .row = row_bytes });
            try out.append(alloc, .{ .bytes = mamba_bytes });
        }
        fn copyRanges(self: *@This(), k: *Kept, ranges: []const image.Range, buf: []u8, comptime reading: bool) !void {
            const plane_len = @as(usize, k.at) * row_bytes;
            const kv_len = planes * plane_len;
            var pos: usize = 0;
            for (ranges) |g| {
                const off: usize = @intCast(g.off);
                const len: usize = @intCast(g.len);
                // Enforce strict cuda_disk.zig part routing: offset 0 selects the separate 16-byte words object.
                if (off < words_bytes) {
                    if (off + len > words_bytes) {
                        self.cross_part_violations += 1;
                        return error.BadKeptRange;
                    }
                    const wb = std.mem.asBytes(&k.words);
                    if (reading) @memcpy(buf[pos..][0..len], wb[off..][0..len]) else @memcpy(wb[off..][0..len], buf[pos..][0..len]);
                } else if (off < words_bytes + kv_len) {
                    const kv_off = off - words_bytes;
                    const plane_rem = plane_len - (kv_off % plane_len);
                    if (len > plane_rem or kv_off + len > kv_len) {
                        self.cross_part_violations += 1;
                        return error.BadKeptRange;
                    }
                    if (reading) @memcpy(buf[pos..][0..len], k.kv[kv_off..][0..len]) else @memcpy(k.kv[kv_off..][0..len], buf[pos..][0..len]);
                } else {
                    const m_off = off - words_bytes - kv_len;
                    if (m_off + len > mamba_bytes) {
                        self.cross_part_violations += 1;
                        return error.BadKeptRange;
                    }
                    if (reading) @memcpy(buf[pos..][0..len], k.mamba[m_off..][0..len]) else @memcpy(k.mamba[m_off..][0..len], buf[pos..][0..len]);
                }
                pos += len;
            }
        }
        fn gatherFn(ptr: *anyopaque, saved: pc.Saved, ranges: []const image.Range, out: []u8) anyerror!void {
            const self = of(ptr);
            self.gather_calls += 1;
            try self.copyRanges(@ptrCast(@alignCast(saved)), ranges, out, true);
        }
        fn blankFn(ptr: *anyopaque, at: u32) anyerror!pc.Saved {
            const self = of(ptr);
            const k = try self.gpa.create(Kept);
            errdefer self.gpa.destroy(k);
            const kv = try self.gpa.alloc(u8, kvBytes(at));
            errdefer self.gpa.free(kv);
            const mamba = try self.gpa.alloc(u8, mamba_bytes);
            @memset(kv, 0);
            @memset(mamba, 0);
            k.* = .{ .at = at, .words = .{ 0, 0 }, .kv = kv, .mamba = mamba };
            self.live += 1;
            return k;
        }
        fn scatterFn(ptr: *anyopaque, saved: pc.Saved, ranges: []const image.Range, in: []const u8) anyerror!void {
            const self = of(ptr);
            self.scatter_calls += 1;
            try self.copyRanges(@ptrCast(@alignCast(saved)), ranges, @constCast(in), false);
        }
    };

    const env_name = "TF_KV_COMPRESS_LOSSLESS";
    const old = if (sys.getenv(env_name)) |v| try a.dupeSentinel(u8, v, 0) else null;
    defer if (old) |v| {
        _ = sys.env.setenv(env_name, v, 1);
        a.free(v);
    } else {
        _ = sys.env.unsetenv(env_name);
    };
    _ = sys.env.unsetenv(env_name);

    var prompt: [256]u32 = undefined;
    for (&prompt, 0..) |*tok, i| tok.* = @intCast(5000 + i);
    var fake: MultipartFake = .{ .gpa = a };
    var store = pc.Store.init(a, fake.snapshots(), .{ .min_prompt = 0, .min_gap = 1 }, 1 << 24);
    defer store.deinit();
    try t.expect(try store.enableLosslessRam(.auto));
    try t.expect(store.keep(&prompt, 200, null, &.{}, &.{}));
    try t.expectEqual(@as(usize, 0), fake.cross_part_violations);
    try t.expectEqual(@as(usize, 1), fake.gather_calls);
    try t.expectEqual(@as(usize, 0), fake.live);
    try t.expect(store.held < MultipartFake.totalBytes(200));

    // Direct restore through CompressedSnapshots must preserve all 4 part boundaries bit-exact.
    try store.family.vtable.restore(store.family.ptr, null, store.entries.items[0].saved);
    try t.expectEqual(@as(usize, 0), fake.cross_part_violations);
    try t.expectEqual(@as(usize, 1), fake.scatter_calls);
    try t.expect(fake.restored_ok);
    try t.expectEqual(@as(usize, 0), fake.live);

    // Async LaneHost materialize must also preserve all 4 part boundaries bit-exact.
    const rc = store.ram_compress.?;
    const mat = try rc.materialize(store.entries.items[0].saved);
    try t.expectEqual(@as(usize, 0), fake.cross_part_violations);
    try t.expectEqual(@as(usize, 2), fake.scatter_calls);
    try fake.snapshots().vtable.restore(&fake, null, mat);
    try t.expect(fake.restored_ok);
    rc.dropMaterialized(mat);
    try t.expectEqual(@as(usize, 0), fake.live);
}
