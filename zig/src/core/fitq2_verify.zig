//! Parallel SHA-256 shard and entry payload verification for FITQ 2.0 containers.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;
const st = @import("safetensors.zig");
const check = @import("fitq_check.zig");
const codes = @import("fitq2_codes.zig");

fn hashBytes(h: *Sha256, bytes: []const u8) void {
    var i: usize = 0;
    while (i < bytes.len) : (i += 1 << 24) h.update(bytes[i..@min(bytes.len, i + (1 << 24))]);
}

const Mode = enum { shard, entry };

/// Checks every shard's raw SHA-256 digest in parallel, then every tensor entry's part digest and value rules.
pub fn shardsAndEntries(comptime Refusal: type, comptime refuse: anytype, gpa: Allocator, files: []const st.File, shards: anytype, entries: anytype, threads: usize, why: ?*check.Why) !void {
    const Job = struct {
        mode: Mode,
        files: []const st.File,
        shards: @TypeOf(shards),
        entries: @TypeOf(entries),
        next: std.atomic.Value(usize) = .init(0),
        results: []?Refusal,
        whys: []check.Why,
        fn run(job: *@This()) void {
            const n = switch (job.mode) {
                .shard => job.shards.len,
                .entry => job.entries.len,
            };
            while (true) {
                const idx = job.next.fetchAdd(1, .monotonic);
                if (idx >= n) return;
                job.results[idx] = switch (job.mode) {
                    .shard => checkShard(Refusal, refuse, job.files[idx].map.memory, &job.shards[idx], idx, &job.whys[idx]),
                    .entry => checkEntryValues(Refusal, refuse, &job.entries[idx], &job.whys[idx]),
                };
            }
        }
    };
    const cap = @max(shards.len, entries.len);
    const results = try gpa.alloc(?Refusal, cap);
    defer gpa.free(results);
    const whys = try gpa.alloc(check.Why, cap);
    defer gpa.free(whys);
    inline for ([_]Mode{ .shard, .entry }) |mode| {
        const n = switch (mode) {
            .shard => shards.len,
            .entry => entries.len,
        };
        var job: Job = .{ .mode = mode, .files = files, .shards = shards, .entries = entries, .results = results, .whys = whys };
        const pool = try gpa.alloc(?std.Thread, @min(@max(threads, 1), @max(n, 1)) - 1);
        defer gpa.free(pool);
        for (pool) |*t| t.* = std.Thread.spawn(.{}, Job.run, .{&job}) catch null;
        job.run();
        for (pool) |t| if (t) |th| th.join();
        for (results[0..n], whys[0..n]) |res, *w| if (res) |err| return refuse(why, err, "{s}", .{w.text()});
    }
}

fn checkShard(comptime Refusal: type, comptime refuse: anytype, bytes: []const u8, shard: anytype, idx: usize, why: *check.Why) ?Refusal {
    var h = Sha256.init(.{});
    hashBytes(&h, bytes);
    if (std.mem.eql(u8, &h.finalResult(), &shard.sha256)) return null;
    return refuse(why, error.ShardHashMismatch, "meta.shards[{d}] '{s}': sha256 mismatch", .{ idx, shard.file });
}

fn checkEntryValues(comptime Refusal: type, comptime refuse: anytype, ent: anytype, why: *check.Why) ?Refusal {
    var h = Sha256.init(.{});
    for (ent.part_slices) |s| hashBytes(&h, s);
    if (!std.mem.eql(u8, &h.finalResult(), &ent.digest))
        return refuse(why, error.TensorHashMismatch, "meta.tensor_sha256['{s}']: part hash mismatch", .{ent.name});
    const r = ent.record orelse return null;
    if (r.kind == .@"packed" or r.kind == .plain8) {
        var i: usize = 0;
        while (i < r.parts.s_row.len) : (i += 4) if (!codes.isNormalPositiveF32(std.mem.readInt(u32, r.parts.s_row[i..][0..4], .little)))
            return refuse(why, error.BadRowScale, "tensors['{s}'].parts['s_row']: row {d} not normal positive FP32", .{ r.name, i / 4 });
    }
    for ([_][]const u8{ "out_signs", "bits" }) |pn| {
        const s = if (std.mem.eql(u8, pn, "out_signs")) r.parts.out_signs else r.parts.bits;
        if (s.len > 0 and r.shape[0] % 32 != 0 and std.mem.readInt(u32, s[s.len - 4 ..][0..4], .little) >> @intCast(r.shape[0] % 32) != 0)
            return refuse(why, error.BadSignBits, "tensors['{s}'].parts['{s}']: non-zero unused sign bits", .{ r.name, pn });
    }
    if (r.kind == .exact and r.dtype.? == .bool) for (r.parts.data, 0..) |b, i| if (b > 1)
        return refuse(why, error.BadBool, "tensors['{s}'].parts['data']: BOOL byte {d} is {d}", .{ r.name, i, b });
    return null;
}
