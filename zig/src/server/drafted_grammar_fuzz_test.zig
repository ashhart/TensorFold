//! #5843: grammar-carrying requests with drafting on — no crash, no grammar break, drafted equals plain.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const Server = @import("server.zig").Server;
const openai = @import("openai.zig");
const fx = @import("tool_required_test.zig");
const witness = @import("tool_required_witness.zig");
const a = std.testing.allocator;

// Unlike fx.Compile (structural_tag only) this stub takes every grammar kind the fuzz picks.
const Compile = struct {
    pub fn compiler(c: *Compile) api.grammar.Compiler {
        var out: api.grammar.Compiler = undefined;
        out.h = c;
        out.words = 4;
        out.f.compile = compile;
        out.f.free = free;
        out.f.close = free;
        return out;
    }
    fn compile(ptr: *anyopaque, _: c_int, _: [*]const u8, _: usize, _: [*]u8, _: usize) callconv(.c) ?*anyopaque {
        return ptr;
    }
    fn free(_: *anyopaque) callconv(.c) void {}
};

fn schema(g: std.mem.Allocator, rnd: std.Random, depth: u32) !json.Value {
    const o = try json.newObject(g);
    const kinds = [_][]const u8{ "string", "integer", "boolean" };
    if (depth > 0 and rnd.uintLessThan(u8, 3) == 0) {
        try o.put(g, "const", try schema(g, rnd, 0));
        return .{ .object = o };
    }
    try o.put(g, "type", .{ .string = "object" });
    const props = try json.newObject(g);
    const n = 1 + rnd.uintLessThan(u8, 4);
    for (0..n) |i| {
        const name = try std.fmt.allocPrint(g, "f{d}", .{i});
        var prop = try json.newObject(g);
        const k = rnd.uintLessThan(u8, @intCast(kinds.len + 1));
        if (k == kinds.len and depth > 0) prop = (try schema(g, rnd, depth - 1)).object else try prop.put(g, "type", .{ .string = kinds[@min(k, kinds.len - 1)] });
        try props.put(g, name, .{ .object = prop });
    }
    try o.put(g, "properties", .{ .object = props });
    return .{ .object = o };
}

fn regex(g: std.mem.Allocator, rnd: std.Random) !struct { re: []const u8, hit: []const u8 } {
    var re: std.ArrayList(u8) = .empty;
    var hit: std.ArrayList(u8) = .empty;
    for (0..2 + rnd.uintLessThan(u8, 3)) |_| switch (rnd.uintLessThan(u8, 4)) {
        0 => {
            const ch = 'a' + rnd.uintLessThan(u8, 6);
            try re.append(g, ch);
            try hit.append(g, ch);
        },
        1 => {
            const k = 1 + rnd.uintLessThan(u8, 3);
            try re.print(g, "[a-z]{{{d}}}", .{k});
            for (0..k) |_| try hit.append(g, 'b');
        },
        2 => {
            try re.appendSlice(g, "[0-9]+");
            try hit.append(g, '7');
        },
        else => {
            const alt = [_][]const u8{ "x", "y" };
            try re.print(g, "({s}|{s})", .{ alt[0], alt[1] });
            try hit.appendSlice(g, alt[rnd.uintLessThan(u8, 2)]);
        },
    };
    return .{ .re = re.items, .hit = hit.items };
}

fn draftVerify(want: []const u32, seed: u64, temperature: f64) !void {
    const lanes = @import("lanes");
    const plain = try witness.runTargetTemp(want, 0, seed, lanes.fake.Fake, temperature);
    defer a.free(plain.tokens);
    for ([_]u32{ 1, 4 }) |depth| {
        const drafted = try witness.runTargetTemp(want, depth, seed, lanes.fake.Fake, temperature);
        defer a.free(drafted.tokens);
        try std.testing.expectEqualSlices(u32, plain.tokens, drafted.tokens);
        try std.testing.expect(drafted.drafted > 0);
    }
}

test "structured output with drafting on: fuzzed grammars stay drafted equals plain, greedy and sampled" {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const g = arena.allocator();
    var stub: fx.Stub = .{};
    var compile: Compile = .{};
    var compiler = compile.compiler();
    var text: fx.Text = .{};
    const srv = try Server.init(a, std.testing.io, stub.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"} }, null);
    defer srv.deinit();
    srv.info.structures = true;
    srv.grammars = &compiler;
    var prng = std.Random.DefaultPrng.init(0x5843);
    const rnd = prng.random();
    for (0..48) |i| {
        var cx: errors.Cx = .{ .a = g };
        var want: []const u8 = "";
        var expects_json = false;
        const b = try json.newObject(g);
        try b.put(g, "messages", try fx.value(g, "[{\"role\":\"user\",\"content\":\"hi\"}]"));
        switch (rnd.uintLessThan(u8, 4)) {
            0 => {
                const s = try schema(g, rnd, 1);
                const rf = try json.newObject(g);
                try rf.put(g, "type", .{ .string = "json_schema" });
                const js = try json.newObject(g);
                try js.put(g, "name", .{ .string = "fz" });
                try js.put(g, "schema", s);
                try rf.put(g, "json_schema", .{ .object = js });
                try b.put(g, "response_format", .{ .object = rf });
                const wrap = try json.newObject(g);
                try wrap.put(g, "type", .{ .string = "json_schema" });
                try wrap.put(g, "json_schema", s);
                try wrap.put(g, "style", .{ .string = "json" });
                want = try witness.text(g, .{ .object = wrap });
                expects_json = true;
            },
            1 => {
                const r = try regex(g, rnd);
                try b.put(g, "guided_regex", .{ .string = r.re });
                want = r.hit;
            },
            2 => {
                const choices = [_][]const u8{ "alpha", "beta", "gamma" };
                try b.put(g, "guided_choice", try fx.value(g, "[\"alpha\",\"beta\",\"gamma\"]"));
                want = choices[rnd.uintLessThan(u8, 3)];
            },
            else => {
                const input = try openai.chatInput(srv, &cx, try fx.body(&cx, rnd.boolean(), "\"required\""));
                var request: api.Request = .{ .prompt = &.{1}, .max_tokens = 512 };
                try srv.checkFeatures(&cx, input.fields, true, false, &.{1}, input.tools, &request);
                defer srv.release(false, request);
                const root = try fx.value(g, request.structure.?.text);
                want = try witness.text(g, root);
                const toks = try fx.Text.encode(undefined, g, want, false);
                for (0..2) |s| {
                    const seed = 7 + @as(u64, i) * 4 + s;
                    try draftVerify(toks, seed, 0);
                    try draftVerify(toks, seed, 0.7);
                }
                continue;
            },
        }
        const input = try openai.chatInput(srv, &cx, .{ .object = b });
        var request: api.Request = .{ .prompt = &.{1}, .max_tokens = 512 };
        try srv.checkFeatures(&cx, input.fields, false, false, &.{1}, input.tools, &request);
        defer srv.release(false, request);
        try std.testing.expect(request.structure != null);
        try std.testing.expect(want.len > 0);
        const toks = try fx.Text.encode(undefined, g, want, false);
        for (0..2) |s| {
            const seed = 7 + @as(u64, i) * 4 + s;
            try draftVerify(toks, seed, 0);
            try draftVerify(toks, seed, 0.7);
        }
        if (expects_json) _ = try fx.value(g, want);
    }
}
