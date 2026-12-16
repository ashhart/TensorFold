//! Execute one generated Inkling2 family-path arm on the selected real device.
const std = @import("std");
const generated = @import("forced_path_switches");
const device = @import("forced_inkling_device");
const configured_backend = std.meta.stringToEnum(generated.Backend, @import("forced_path_backend").name) orelse unreachable;

const Args = struct {
    backend: generated.Backend,
    name: []const u8,
    value: ?[]const u8,
    checkpoint: []const u8,
    prompt: []const u8,
    max_tokens: usize,
    reference: bool,
};

fn findSwitch(name: []const u8) !generated.Switch {
    for (generated.switches) |sw| {
        if (sw.family == .inkling2 and sw.kind == .family and std.mem.eql(u8, sw.name, name)) return sw;
    }
    return error.UnknownInkling2FamilySwitch;
}

fn validValue(sw: generated.Switch, explicit: bool, value: ?[]const u8) !void {
    if (!explicit) return;
    if (sw.default == null and value == null) return;
    if (value) |raw| if (sw.default) |default| if (std.mem.eql(u8, raw, default)) return;
    for (sw.alternatives) |alternative| {
        if (alternative.value == null and value == null) return;
        if (alternative.value != null and value != null and std.mem.eql(u8, alternative.value.?, value.?)) return;
    }
    return error.ValueNotInGeneratedTable;
}

fn parse(args: []const [:0]const u8) !Args {
    var reference = false;
    var backend: ?generated.Backend = null;
    var name: ?[]const u8 = null;
    var value: ?[]const u8 = null;
    var explicit = false;
    var checkpoint: ?[]const u8 = null;
    var prompt: ?[]const u8 = null;
    var max_tokens: ?usize = null;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const key = args[i];
        if (std.mem.eql(u8, key, "--reference")) {
            if (reference) return error.DuplicateReference;
            reference = true;
            continue;
        }
        if (std.mem.eql(u8, key, "--unset")) {
            if (explicit) return error.DuplicateValue;
            value = null;
            explicit = true;
            continue;
        }
        if (i + 1 >= args.len) return error.MissingArgumentValue;
        const raw = args[i + 1];
        i += 1;
        if (std.mem.eql(u8, key, "--backend")) {
            if (backend != null) return error.DuplicateBackend;
            backend = std.meta.stringToEnum(generated.Backend, raw) orelse return error.UnknownBackend;
        } else if (std.mem.eql(u8, key, "--switch")) {
            if (name != null) return error.DuplicateSwitch;
            name = raw;
        } else if (std.mem.eql(u8, key, "--value")) {
            if (explicit) return error.DuplicateValue;
            value = raw;
            explicit = true;
        } else if (std.mem.eql(u8, key, "--checkpoint")) {
            if (checkpoint != null) return error.DuplicateCheckpoint;
            checkpoint = raw;
        } else if (std.mem.eql(u8, key, "--prompt")) {
            if (prompt != null) return error.DuplicatePrompt;
            prompt = raw;
        } else if (std.mem.eql(u8, key, "--max-tokens")) {
            if (max_tokens != null) return error.DuplicateTokenLimit;
            max_tokens = try std.fmt.parseUnsigned(usize, raw, 10);
            if (max_tokens.? == 0 or max_tokens.? > 64) return error.InvalidTokenLimit;
        } else return error.UnknownArgument;
    }
    const sw = try findSwitch(name orelse return error.MissingSwitch);
    const chosen_backend = backend orelse return error.MissingBackend;
    const metal_reference = chosen_backend == .metal and std.mem.eql(u8, sw.name, "INKLING2_DRAW_MODE");
    const tfq6_reference = chosen_backend == .cuda and std.mem.eql(u8, sw.name, "INKLING2_EXPERT_PRECISION") and value != null and std.mem.eql(u8, value.?, "tfq6");
    if (reference and !metal_reference and !tfq6_reference) return error.ReferenceRequiresMatchedPath;
    var supported = false;
    for (sw.backends) |item| supported = supported or item == chosen_backend;
    if (!supported) return error.BackendNotListedForSwitch;
    if (!explicit) value = sw.default;
    try validValue(sw, explicit, value);
    return .{
        .reference = reference,
        .backend = chosen_backend,
        .name = sw.name,
        .value = value,
        .checkpoint = checkpoint orelse return error.MissingCheckpoint,
        .prompt = prompt orelse return error.MissingPrompt,
        .max_tokens = max_tokens orelse return error.MissingTokenLimit,
    };
}

fn tokenSha256(tokens: []const u32) [64]u8 {
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    var buf: [16]u8 = undefined;
    for (tokens, 0..) |token, i| {
        if (i != 0) hash.update(",");
        hash.update(std.fmt.bufPrint(&buf, "{d}", .{token}) catch unreachable);
    }
    var digest: [32]u8 = undefined;
    hash.final(&digest);
    return std.fmt.bytesToHex(digest, .lower);
}

fn writeJson(init: std.process.Init, args: Args, outcome: anytype) !void {
    const a = init.gpa;
    var json: std.Io.Writer.Allocating = .init(a);
    defer json.deinit();
    const w = &json.writer;
    try w.writeAll("{\"tensorfold\":{\"token_ids\":[");
    for (outcome.ids, 0..) |id, i| try w.print("{s}{d}", .{ if (i == 0) "" else ",", id });
    const sha = tokenSha256(outcome.ids);
    try w.print("],\"token_sha256\":\"{s}\",\"forced_switch\":", .{sha});
    try std.json.Stringify.encodeJsonString(args.name, .{}, w);
    try w.writeAll(",\"forced_value\":");
    if (args.value) |raw| try std.json.Stringify.encodeJsonString(raw, .{}, w) else try w.writeAll("null");
    try w.print(",\"reference\":{s}", .{if (args.reference) "true" else "false"});
    try w.writeAll(",\"dispatch\":");
    try std.json.Stringify.encodeJsonString(outcome.dispatch, .{}, w);
    if (@hasField(@TypeOf(outcome), "witness")) if (outcome.witness) |digest| {
        try w.print(",\"kernel_sha256\":\"{s}\"", .{digest});
    };
    try w.print("}},\"usage\":{{\"completion_tokens\":{d}}}}}\n", .{outcome.ids.len});
    try std.Io.File.stdout().writeStreamingAll(init.io, json.written());
}

pub fn main(init: std.process.Init) !u8 {
    const argv = try init.minimal.args.toSlice(init.arena.allocator());
    const args = parse(argv) catch |err| {
        std.debug.print("inkling2-forced-path-device: {t}; usage: --backend cuda|metal|hip|vulkan --switch NAME [--value RAW|--unset] --checkpoint PATH --prompt TEXT --max-tokens N\n", .{err});
        return 2;
    };
    if (args.backend != configured_backend) {
        std.debug.print("inkling2-forced-path-device: backend {t} does not match this {t} binary\n", .{ args.backend, configured_backend });
        return 2;
    }
    const outcome = switch (comptime configured_backend) {
        .metal => device.inkling2_forced_path.run(init.gpa, init.io, args.backend, args.name, args.value, args.checkpoint, args.prompt, args.max_tokens, args.reference),
        .cuda, .hip => device.run(init.gpa, init.io, args.backend, args.name, args.value, args.checkpoint, args.prompt, args.max_tokens, args.reference),
        else => error.BackendHasNoInklingExecution,
    } catch |err| {
        std.debug.print("inkling2-forced-path-device {s}={s}: {t}\n", .{ args.name, args.value orelse "unset", err });
        return 1;
    };
    defer init.gpa.free(outcome.ids);
    defer init.gpa.free(outcome.dispatch);
    try writeJson(init, args, outcome);
    return 0;
}
