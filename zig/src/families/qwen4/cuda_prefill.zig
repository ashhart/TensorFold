//! Native CUDA prompt admission is independent of the verification window and of Metal's candidate search.
const std = @import("std");
const cfg = @import("config.zig");
const admission = @import("native_admission.zig");
const HeadRows = @import("arena.zig").HeadRows;
pub const name = "TF_QWEN4_WIDE_PREFILL";
pub const window: usize = 2048;

pub fn requested(p: *cfg.Problem) !bool {
    return parse((@import("sys").environment.Process{}).get(name), p);
}

pub fn parse(raw: ?[]const u8, p: *cfg.Problem) !bool {
    const value = raw orelse return false;
    if (std.mem.trim(u8, value, " \t\r\n").len == 0 or std.mem.eql(u8, value, "0")) return false;
    if (std.mem.eql(u8, value, "1")) return true;
    var buf: [256]u8 = undefined;
    return p.reject(std.fmt.bufPrint(&buf, name ++ " expected 0 or 1, got \"{f}\"", .{std.zig.fmtString(value)}) catch name ++ " expected 0 or 1");
}

pub fn check(c: *const cfg.Config, p: *cfg.Problem) !void {
    if (c.quant.mode != .fp8_block or c.experts == 0)
        return p.reject(name ++ " requires native CUDA block-FP8 routed experts");
}

pub fn supported(gpu: anytype) bool {
    const G = @TypeOf(gpu.*);
    if (comptime !@hasDecl(G, "supportsLastStateOnly") or !@hasField(G, "last_state_only")) return false;
    if (comptime @hasField(G, "prompt")) if (gpu.prompt == null) return false;
    return gpu.supportsLastStateOnly();
}

pub fn require(gpu: anytype, safetensors: bool, p: *cfg.Problem) !void {
    if (!safetensors or !supported(gpu))
        return p.reject(name ++ " requires CUDA prompt kernels and block-FP8 safetensors");
}

pub fn lastOnly(e: anytype, items: anytype, selection: HeadRows, prefill: bool, p: *cfg.Problem) !bool {
    if (!prefill or e.o.prefill_window == 0) return false;
    if (comptime @hasField(@TypeOf(e.*), "c")) if (e.c.quant.mode != .fp8_block) return false;
    if (items.len != 1 or (selection != .none and selection != .last) or e.trace != null or
        e.loop4hc != null or e.hc_cascade != null or !supported(&e.gpu))
        return p.reject(name ++ " requires one untraced prompt segment, final or no logits and CUDA prompt kernels");
    if (items[0].tokens.len > admission.prefillWindow(e.o)) return error.Qwen4BatchWindow;
    return true;
}

/// Keep the opt-in prompt dispatch scoped to its forward call, independently of final-state decode.
pub fn activate(gpu: anytype, last_only: bool, prompt: bool) void {
    const G = @TypeOf(gpu.*);
    if (comptime @hasField(G, "last_state_only")) gpu.last_state_only = last_only;
    if (comptime @hasField(G, "prompt_active")) gpu.prompt_active = prompt;
}
