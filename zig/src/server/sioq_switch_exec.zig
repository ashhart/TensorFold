//! In-process `.sioq` switch driver delegating execution to `model_switch.execute`.
const std = @import("std");
const log = @import("log.zig");
const model_switch = @import("model_switch.zig");
const prefetch = @import("model_switch_prefetch.zig");
const types = @import("sioq_switch_types.zig");
const Server = @import("server.zig").Server;

fn cancelPrefetch(srv: *Server) void {
    if (srv.switch_sched) |sc| sc.cancelPrefetch();
}

/// Executes a `.sioq` model switch using the shared fail-closed `model_switch.execute` sequence.
pub fn switchModel(srv: *Server, target_model: []const u8, target_dir: []const u8) types.SwitchOutcome {
    const sw = srv.switch_state orelse return .{ .err_code = "switch_disabled", .err_msg = "model switching is disabled" };
    if (!prefetch.isSioqDir(srv.io, target_dir)) {
        return .{ .err_code = "non_sioq_model", .err_msg = "SiOQ-Switch only switches .sioq containers" };
    }
    var req_arena: std.heap.ArenaAllocator = .init(srv.gpa);
    defer req_arena.deinit();
    const a = req_arena.allocator();
    return switch (model_switch.execute(srv, sw, a, target_model, false, cancelPrefetch)) {
        .ok => |ok| blk: {
            const t: types.Timing = .{
                .stage_ms = ok.timing.stage_ms,
                .drain_ms = ok.timing.drain_ms,
                .unload_ms = ok.timing.unload_ms,
                .load_ms = ok.timing.load_ms,
                .commit_ms = ok.timing.commit_ms,
                .total_ms = ok.timing.total_ms,
            };
            log.line("sioq_switch: serving {s} (total={d}ms stage={d}ms drain={d}ms unload={d}ms load={d}ms)", .{
                model_switch.escapeLog(a, sw.gen.?.name), t.total_ms, t.stage_ms, t.drain_ms, t.unload_ms, t.load_ms,
            });
            break :blk .{ .ok = true, .timing = t };
        },
        .err => |e| .{ .ok = false, .unloaded = e.unloaded, .err_code = e.name, .err_msg = e.message },
    };
}
