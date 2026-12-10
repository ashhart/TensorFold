//! GLM-5.3's Metal open: EXLR8 on a two-Mac pair, or EXL3 on one high-RAM Mac.
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const api = @import("engine_api");
const tf = @import("tensorfold");
const glm_dsa = @import("glm_dsa_host.zig");
const linkProblem = @import("metal_link.zig").problem;
const Allocator = std.mem.Allocator;

/// GLM-5.3: EXLR8 on one Mac or a two-Mac pair (--speed-up), or EXL3 on one high-RAM Mac (no --speed-up).
pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    const is_exl3 = tf.glm_dsa.weights_exl3.isExl3Checkpoint(a, io, o.dir);
    if (is_exl3 and o.speed_up != null) {
        problem.* = "GLM-5.3 (EXL3) runs on one Mac without --speed-up";
        return null;
    }
    const window: i64 = o.context orelse 16384;
    if (window <= 0 or window > 1048576) {
        problem.* = try std.fmt.allocPrint(a, "--context {d} is outside 1 to 1,048,576 tokens for GLM-5.3 ({s})", .{ window, if (is_exl3) "EXL3" else "EXLR8" });
        return null;
    }
    var ram: u64 = 0;
    var len: usize = 8;
    if (platform.c.sysctlbyname("hw.memsize", &ram, &len, null, 0) != 0) return error.NoRamSize;
    const limit: u64 = if (is_exl3) blk: {
        var wired_mb: u64 = 0;
        var wlen: usize = 8;
        if (platform.c.sysctlbyname("iogpu.wired_limit_mb", &wired_mb, &wlen, null, 0) == 0 and wired_mb > 0) {
            const wired_bytes = wired_mb << 20;
            break :blk @min(wired_bytes -| (16 << 30), ram -| (32 << 30));
        }
        std.log.warn("glm_dsa (EXL3): iogpu.wired_limit_mb is 0 (macOS default cap); for 512 GB Macs run `sudo sysctl iogpu.wired_limit_mb=471040`", .{});
        break :blk ram -| (36 << 30);
    } else if (o.speed_up != null) ram / 100 * 66 else blk: {
        const text: ?[]const u8 = if (platform.c.getenv("GLM_LOAD_LIMIT_GB")) |v| std.mem.span(v) else null;
        const l = tf.glm.load_plan.limitFor(ram, ram, text) catch {
            problem.* = "GLM_LOAD_LIMIT_GB is not a load limit: give a number of GB above 0, or unset it for 70% of RAM";
            return null;
        };
        if (l.bytes > l.default) std.log.warn("glm_dsa: GLM_LOAD_LIMIT_GB lets this Mac load {d:.1} GB, past the default {d:.1} GB (70% of RAM): a load that wires most of the RAM can stall macOS until its watchdog restarts the Mac, so run nothing else large beside it", .{ @as(f64, @floatFromInt(l.bytes)) / 1e9, @as(f64, @floatFromInt(l.default)) / 1e9 });
        break :blk l.bytes;
    };
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const drafter = if (o.drafts) o.drafter else null;
    const h = glm_dsa.open(gpa, io, o.dir, @intCast(window), o.speed_up, drafter, @max(1, @min(o.lanes, 16)), limit, o.prompt_cache_gib, o.decode_share) catch |e| {
        const kind = if (is_exl3) "EXL3" else "EXLR8";
        problem.* = if (linkProblem(e)) |link| try std.fmt.allocPrint(a, "the native GLM-5.3 ({s}) engine cannot load {s}: {s}", .{ kind, o.dir, link }) else try std.fmt.allocPrint(a, "the native GLM-5.3 ({s}) engine cannot load {s} ({s})", .{ kind, o.dir, @errorName(e) });
        return null;
    };
    return .{ .engine = h.engine(), .close = glm_dsa.close, .ctx = h };
}
