//! Fixed-seed structured requests through production parsing, LaneHost, masked rounds and external drafts.
const std = @import("std");
const api = @import("engine_api");
const lanes = @import("lanes");
const json = @import("json");
const Server = @import("server.zig").Server;
const errors = @import("errors.zig");
const openai = @import("openai.zig");
const support = @import("tool_required_test.zig");
const policy = @import("structured_fuzz_policy.zig");
const host = @import("structured_fuzz_host.zig");
const Oracle = @import("structured_fuzz_oracle.zig").Oracle;
const a = std.testing.allocator;
pub const seeds = [_]u64{ 0x6300, 0x6301, 0x6302, 0x6303, 0x630f, 0x6310, 0x63ff, 0xffff6300 };

const Fixture = struct {
    arena: std.heap.ArenaAllocator = .init(a),
    policies: [host.count]policy.Policy = undefined,
    compilers: [host.count]lanes.grammar.Compiler = undefined,
    cases: [host.count]host.Case = undefined,
    tools: [host.count][]const json.Value = @splat(&.{}),
    made: usize = 0,

    fn init(f: *Fixture, seed: u64) !void {
        const g = f.arena.allocator();
        var text: support.Text = .{};
        var stub: support.Stub = .{};
        const srv = try Server.init(a, std.testing.io, stub.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"} }, null);
        defer srv.deinit();
        srv.info.structures = true;
        const kinds = [_]@FieldType(Oracle, "kind"){ .grammar, .schema, .tool, .plain, .grammar, .plain, .schema, .tool };
        for (kinds, 0..) |kind, i| {
            f.policies[i] = .{ .a = g };
            f.compilers[i] = f.policies[i].compiler();
            srv.grammars = &f.compilers[i];
            const body = (try json.parse(g, "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"draft\":true}")).ok;
            const schema_text = try std.fmt.allocPrint(
                g,
                "{{\"type\":\"object\",\"properties\":{{\"flag\":{{\"type\":\"boolean\"}},\"n\":{{\"enum\":[{d},{d}]}}}},\"required\":[\"flag\",\"n\"],\"additionalProperties\":false}}",
                .{ seed % 3, seed % 3 + 3 },
            );
            const schema = (try json.parse(g, schema_text)).ok;
            var oracle: Oracle = .{ .a = g, .kind = kind, .schema = schema };
            switch (kind) {
                .grammar => try body.object.put(g, "guided_grammar", .{ .string = policy.raw_grammar }),
                .schema => {
                    const response = try json.newObject(g);
                    const named = try json.newObject(g);
                    try named.put(g, "schema", schema);
                    try response.put(g, "type", .{ .string = "json_schema" });
                    try response.put(g, "json_schema", .{ .object = named });
                    try body.object.put(g, "response_format", .{ .object = response });
                },
                .tool => {
                    const tool = try std.fmt.allocPrint(
                        g,
                        "[{{\"type\":\"function\",\"function\":{{\"name\":\"lookup\",\"strict\":true,\"parameters\":{s}}}}}]",
                        .{schema_text},
                    );
                    const value = (try json.parse(g, tool)).ok;
                    try body.object.put(g, "tools", value);
                    try body.object.put(g, "tool_choice", .{ .string = "required" });
                    try body.object.put(g, "parallel_tool_calls", .{ .bool = false });
                    f.tools[i] = value.array;
                    const whole = try std.fmt.allocPrint(
                        g,
                        "{{\"type\":\"object\",\"properties\":{{\"name\":{{\"const\":\"lookup\"}},\"arguments\":{s}}},\"required\":[\"name\",\"arguments\"],\"additionalProperties\":false}}",
                        .{schema_text},
                    );
                    oracle.schema = (try json.parse(g, whole)).ok;
                },
                .plain => {},
            }
            var cx: errors.Cx = .{ .a = g };
            const input = try openai.chatInput(srv, &cx, body);
            const prompt = try g.dupe(u32, &.{ @intCast(10 + i), @intCast(seed % 17), 3, 1, 4 });
            var request: api.Request = .{
                .prompt = prompt,
                .max_tokens = if (i == 6) 5 else if (i == 3) 2 else if (kind == .plain) 24 else 128,
                .sampling = if (seed % 2 == 0) null else .{ .seed = seed +% i, .temperature = 0.8, .top_k = 8 },
                .drafts = true,
                .eos = &.{96},
            };
            try srv.checkFeatures(&cx, input.fields, input.tools.len > 0, false, prompt, input.tools, &request);
            try std.testing.expectEqual(kind != .plain, request.structure != null);
            if (request.structure) |st| {
                try std.testing.expect(st.compiled != null and st.compiler == &f.compilers[i]);
                try std.testing.expect(f.policies[i].language.len > 1);
                try std.testing.expectEqual(@as(usize, 1), f.policies[i].compiled);
            }
            f.cases[i] = .{ .request = request, .oracle = oracle };
            f.made += 1;
        }
    }
    fn deinit(f: *Fixture) void {
        for (f.cases[0..f.made], f.policies[0..f.made]) |c, *p| if (c.request.structure) |st| {
            st.free();
            std.debug.assert(p.freed == 1);
        };
        f.arena.deinit();
    }
    fn noMatchers(f: *Fixture) !void {
        for (&f.policies) |*p| {
            try std.testing.expectEqual(@as(usize, 0), p.live.load(.monotonic));
            try std.testing.expectEqual(p.matchers.load(.monotonic), p.matcher_frees.load(.monotonic));
        }
    }
    fn validateTools(f: *Fixture, result: host.Result) !void {
        for (f.cases, result.reasons, result.tokens, 0..) |c, reason, tokens, i| {
            if (c.oracle.kind != .tool or reason != .stop) continue;
            const text = try support.Text.decode(undefined, f.arena.allocator(), tokens);
            const parsed = try @import("tool_parse.zig").parse(f.arena.allocator(), text, f.tools[i], @intCast(i + 1));
            try std.testing.expect(parsed.calls != null and parsed.calls.?.len == 1);
            try std.testing.expectEqualStrings("lookup", parsed.calls.?[0].get("function").?.strField("name").?);
        }
    }
};

test "structured fuzz: fixed seeds preserve grammar schema tool and free replies with real queued lifecycle changes" {
    var accepted: u64 = 0;
    var rejected: usize = 0;
    var attempts: u64 = 0;
    var mixed: usize = 0;
    var by_kind_accepted: [4]u64 = @splat(0);
    var by_kind_rejected: [4]usize = @splat(0);
    var by_kind_attempted: [4]usize = @splat(0);
    var c_to_p: usize = 0;
    var p_to_c: usize = 0;
    var matchers: usize = 0;
    var matcher_frees: usize = 0;
    for (seeds) |seed| for ([_]u32{ 1, 4 }) |depth| {
        var f: Fixture = .{};
        defer f.deinit();
        try f.init(seed);
        const old = lanes.grammar.swapLibrary(policy.library());
        defer _ = lanes.grammar.swapLibrary(old);
        const drafted = try host.run(&f.cases, seed, depth, true, 0, false);
        defer drafted.deinit();
        try f.noMatchers();
        try std.testing.expectEqual(api.Reason.cancelled, drafted.reasons[2]);
        try std.testing.expect(drafted.holds > 0 and drafted.held_reads > 0);
        try std.testing.expect(drafted.mixed > 0 and drafted.arrivals_in_verify == 4 and drafted.cancel_in_verify == 1);
        try std.testing.expect(drafted.continued_after_end > 0 and drafted.admissions == host.count);
        try std.testing.expect(drafted.constrained_to_plain > 0 and drafted.plain_to_constrained > 0);
        try std.testing.expectEqual(api.Reason.length, drafted.reasons[6]);
        const boundary = drafted.tokens[2].len;
        const plain = try host.run(&f.cases, seed, depth, false, boundary, false);
        defer plain.deinit();
        try f.noMatchers();
        try std.testing.expectEqual(api.Reason.cancelled, plain.reasons[2]);
        try std.testing.expectEqual(@as(u32, 0), plain.holds + plain.held_reads);
        for (drafted.tokens, plain.tokens, drafted.reasons, plain.reasons) |d, p, dr, pr| {
            try std.testing.expectEqual(dr, pr);
            try std.testing.expectEqualSlices(u32, p, d);
        }
        try f.validateTools(drafted);
        try f.validateTools(plain);
        accepted += drafted.constrained_accepted;
        attempts += drafted.holds;
        mixed += drafted.mixed;
        c_to_p += drafted.constrained_to_plain;
        p_to_c += drafted.plain_to_constrained;
        for (0..4) |k| {
            by_kind_accepted[k] += drafted.by_kind_accepted[k];
            by_kind_attempted[k] += drafted.by_kind_attempted[k];
        }
        for (&f.policies, f.cases) |*p, c| {
            const n = p.rejects.load(.monotonic);
            rejected += n;
            by_kind_rejected[host.kindIndex(c.oracle.kind)] += n;
            matchers += p.matchers.load(.monotonic);
            matcher_frees += p.matcher_frees.load(.monotonic);
        }
        std.debug.print("STRUCTURED_SEED seed={d} depth={d} cancelled_tokens={d} accepted={d} mixed={d}\n", .{ seed, depth, boundary, drafted.constrained_accepted, drafted.mixed });
    };
    try std.testing.expect(accepted > 0 and rejected > 0 and attempts > 0 and mixed > 0);
    try std.testing.expect(c_to_p > 0 and p_to_c > 0);
    for (0..3) |k| {
        try std.testing.expect(by_kind_attempted[k] > 0 and by_kind_accepted[k] > 0 and by_kind_rejected[k] > 0);
        std.debug.print("STRUCTURED_KIND kind={d} proposals={d} accepted={d} rejected={d}\n", .{ k, by_kind_attempted[k], by_kind_accepted[k], by_kind_rejected[k] });
    }
    std.debug.print("STRUCTURED_REUSE constrained_to_plain={d} plain_to_constrained={d} backend_reservations=true\n", .{ c_to_p, p_to_c });
    try std.testing.expectEqual(matchers, matcher_frees);
    std.debug.print("STRUCTURED_MATCHERS created={d} freed={d} live=0\n", .{ matchers, matcher_frees });
    std.debug.print("STRUCTURED_SUMMARY seeds={d} arms=32 requests=256 accepted_valid_drafts={d} rejected_proposals={d} holds={d} mixed_rounds={d}\n", .{ seeds.len, accepted, rejected, attempts, mixed });
}

test "structured fuzz: an observed invalid draft echoed by a faulty backend is refused at the production commit boundary" {
    var f: Fixture = .{};
    defer f.deinit();
    try f.init(seeds[0]);
    const old = lanes.grammar.swapLibrary(policy.library());
    defer _ = lanes.grammar.swapLibrary(old);
    const result = try host.run(&f.cases, seeds[0], 4, true, 0, true);
    defer result.deinit();
    try f.noMatchers();
    try std.testing.expect(result.injected != null);
    try std.testing.expect(result.injected_current_proposal);
    try std.testing.expect(result.holds > 0 and result.held_reads > 0);
    try std.testing.expectEqual(api.Reason.failed, result.reasons[1]);
    for (result.reasons, 0..) |reason, i| if (i != 1) try std.testing.expect(reason == .stop or reason == .length);
    std.debug.print("STRUCTURED_DEFENSE invalid_token={d} refused_request=2 other_requests=7\n", .{result.injected.?});
}

test {
    _ = @import("structured_fuzz_oracle.zig");
}
