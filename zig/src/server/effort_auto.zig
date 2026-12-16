//! --reasoning-effort-auto: reasoning_effort "auto" arms the lanes' thinking landing (lanes/adaptive_effort.zig).
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const lanes = @import("lanes");
const errors = @import("errors.zig");
const fields = @import("fields.zig");
const Server = @import("server.zig").Server;
const ae = lanes.adaptive_effort;

/// The wrap-up text "auto" forces when --thinking-landing-cue names none.
pub const default_cue = "\n\nI am nearly out of thinking time, so I will wrap up and answer now.\n";
/// Tokens the model writes after the cue before the hard close.
pub const wrap: u32 = 48;

/// A request's reasoning_effort: the name the template hears, and whether it asked for an opted-in "auto".
pub const Asked = struct { effort: ?[]const u8, auto: bool = false };

/// fields.thinkingFields (any other name is refused); opted in, a top-level "auto" reads as a static effort.
pub fn thinking(srv: *const Server, cx: *errors.Cx, body: json.Value) errors.Refused!fields.Thinking {
    const e = body.field("reasoning_effort");
    const auto = srv.config.reasoning_effort_auto and e != null and e.? == .string and ae.classify(e.?.string, true) == .auto;
    if (!auto) return fields.thinkingFields(cx, body, srv.effort_levels);
    const copy = try json.newObject(cx.a);
    var it = body.object.iterator();
    while (it.next()) |kv| try copy.put(cx.a, kv.key_ptr.*, kv.value_ptr.*);
    try copy.put(cx.a, "reasoning_effort", .{ .string = "medium" }); // as any effort but "none" would
    var out = try fields.thinkingFields(cx, .{ .object = copy }, srv.effort_levels);
    out.effort = "auto";
    return out;
}

/// Off, today's reading exactly; on, "auto" renders the server's own effort.
pub fn read(srv: *const Server, f: json.Value) Asked {
    const name = if (f.get("reasoning_effort")) |e| (if (e == .string) e.string else null) else null;
    const auto = srv.config.reasoning_effort_auto and name != null and ae.classify(name.?, true) == .auto;
    return if (auto) .{ .effort = null, .auto = true } else .{ .effort = name };
}

/// An "auto" request's landing under its thinking budget, or the refusal that names what it lacks.
pub fn arm(srv: *const Server, cx: *errors.Cx, request: *api.Request) errors.Refused!void {
    if (!srv.info.capability(.logprobs)) return cx.refuse("reasoning_effort auto needs an engine that gives token log probabilities");
    const text = srv.config.thinking_landing_cue orelse default_cue;
    const cue = srv.text.encodePlain(cx.a, text) catch return cx.refuse("the thinking landing's cue does not encode");
    const cue_len: u32 = @intCast(@min(cue.len, std.math.maxInt(u32) - wrap));
    const landing: ae.Landing = .{ .cue_len = cue_len, .lead = cue_len + wrap };
    const plan = ae.admit(.auto, request.think_budget, landing) catch |err| return cx.refuse(ae.problem(err));
    request.landing = .{ .plan = plan.?, .cue = cue, .auto = .{} };
}
