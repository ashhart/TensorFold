//! The flash read speed the expert cache sees, with no GPU work and no model load.
const std = @import("std");
const fsr = @import("core").fsr;
const checkpoint = @import("core").checkpoint;
const ec = @import("expert_cache.zig");
const source = @import("expert_source.zig");
const read_pool = @import("read_pool.zig");
const env = @import("expert_env.zig");

fn nowNs() u64 {
    var t: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &t);
    return @as(u64, @intCast(t.sec)) * std.time.ns_per_s + @as(u64, @intCast(t.nsec));
}

fn has(ck: *const checkpoint.Checkpoint, name: []const u8) bool {
    for (ck.files.items) |*f| if (f.names.get(name) != null) return true;
    return false;
}

/// The routed experts' tensor prefix and shape, from the names alone.
fn shape(ck: *const checkpoint.Checkpoint, buf: []u8) !struct { prefix: []const u8, layers: usize, experts: usize } {
    const tail = "layers.0.mlp.experts.0.gate_proj.weight";
    var prefix: ?[]const u8 = null;
    outer: for (ck.files.items) |*f| {
        var it = f.names.iterator();
        while (it.next()) |e| if (std.mem.endsWith(u8, e.key_ptr.*, tail)) {
            const p = e.key_ptr.*[0 .. e.key_ptr.*.len - tail.len];
            if (std.mem.indexOf(u8, p, "mtp") != null) continue;
            prefix = p;
            break :outer;
        };
    }
    const pre = prefix orelse return error.Qwen4FlashNoExperts;
    var layers: usize = 0;
    while (has(ck, try std.fmt.bufPrint(buf, "{s}layers.{d}.mlp.experts.0.gate_proj.weight", .{ pre, layers }))) layers += 1;
    var experts: usize = 0;
    while (has(ck, try std.fmt.bufPrint(buf, "{s}layers.0.mlp.experts.{d}.gate_proj.weight", .{ pre, experts }))) experts += 1;
    return .{ .prefix = pre, .layers = layers, .experts = experts };
}

pub fn run(a: std.mem.Allocator, io: std.Io, dir: []const u8) !void {
    var ck = try checkpoint.Checkpoint.openModelLazy(a, io, dir);
    defer ck.close();
    var name: [320]u8 = undefined;
    const sh = try shape(&ck, &name);
    const cat = try ec.catalog(a, &ck, sh.prefix, sh.layers, sh.experts, null);
    defer a.free(cat.spans);
    defer a.free(cat.splits);
    const nocache = env.nocache();
    const files = try a.alloc(fsr.file.File, ck.files.items.len);
    defer a.free(files);
    var opened: usize = 0;
    defer for (files[0..opened]) |f| f.close();
    for (ck.files.items, files) |*f, *dst| {
        dst.* = if (nocache) try fsr.file.File.open(f.path) else try fsr.file.File.openCached(f.path);
        opened += 1;
    }
    const pool = try read_pool.Pool.create(a, read_pool.threadsFromEnv(), 0);
    defer pool.destroy();
    const src: source.Source = .{ .files = files, .splits = cat.splits, .pool = pool };
    // the real experts' keys (each layer's sentinel key is never read)
    const per = ec.keysPerLayer(sh.experts);
    const keys = try a.alloc(u32, sh.layers * sh.experts);
    defer a.free(keys);
    for (0..sh.layers) |l| for (0..sh.experts) |e| {
        keys[l * sh.experts + e] = @intCast(l * per + e);
    };
    const expert_bytes = cat.strides[0] + cat.strides[1];
    std.debug.print("QWEN4_FLASH layers={d} experts={d} expert_bytes={d} (codes {d} + scales {d}) total_bytes={d} split_runs={d} readers={d} chunk_kb={d} nocache={d}\n", .{ sh.layers, sh.experts, expert_bytes, cat.strides[0], cat.strides[1], keys.len * expert_bytes, cat.splits.len, pool.threads.len, pool.chunk >> 10, @intFromBool(nocache) });
    // a batch of keys per readMany, as a layer's demand hands the pool several experts at once
    const batch = 32;
    const buf = try std.heap.page_allocator.alloc(u8, batch * expert_bytes);
    defer std.heap.page_allocator.free(buf);
    var requests: [2 * batch]fsr.reader.Request = undefined;
    for (0..3) |pass| {
        if (pass == 2) {
            var prng = std.Random.DefaultPrng.init(0x7f1a54);
            prng.random().shuffle(u32, keys);
        }
        var stats: fsr.reader.Stats = .{};
        const t0 = nowNs();
        var at: usize = 0;
        while (at < keys.len) : (at += batch) {
            const n: usize = @min(batch, keys.len - at);
            for (keys[at..][0..n], 0..) |key, i| {
                const slot = buf[i * expert_bytes ..][0..expert_bytes];
                requests[2 * i] = .{ .span = cat.spans[key][0], .destination = slot[0..cat.strides[0]] };
                requests[2 * i + 1] = .{ .span = cat.spans[key][1], .destination = slot[cat.strides[0]..] };
            }
            try src.readMany(requests[0 .. 2 * n], &stats);
        }
        const s = @as(f64, @floatFromInt(nowNs() - t0)) / 1e9;
        const gb = @as(f64, @floatFromInt(stats.bytes)) / 1e9;
        std.debug.print("QWEN4_FLASH pass={d} order={s} bytes={d} gb={d:.2} gib={d:.2} reads={d} s={d:.2} gb_per_s={d:.2}\n", .{ pass + 1, if (pass == 0) "file_cold" else if (pass == 1) "file_again" else "shuffled", stats.bytes, gb, @as(f64, @floatFromInt(stats.bytes)) / 1073741824.0, stats.calls, s, gb / s });
    }
}
