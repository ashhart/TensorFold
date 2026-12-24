//! Host proofs of the Muse-Glimmer ViT graph plan: the eager program, exact replay, slots and bounds (no GPU).
const std = @import("std");
const t = std.testing;
const vcfg = @import("vision_config.zig");
const vg = @import("vit_graph.zig");
const vp = @import("vit_graph_program.zig");
const vx = @import("vit_graph_expand.zig");

pub const bind: vg.Bindings = .{ .arena = 0x7f00_0000_0000, .slab = 0x7e00_0000_0000, .workspace = 0x7d00_0000_0000, .dst = 0x7c00_0000_0000 };

pub fn geo() !vg.Geometry {
    return vg.Geometry.of(&vcfg.VisionConfig{});
}

fn indent(line: []const u8) usize {
    var i: usize = 0;
    while (i < line.len and line[i] == ' ') i += 1;
    return i;
}

test "ViT graph plan: the program renders every launch, copy and sync line of encode, in order and nesting" {
    var lines: [256][]const u8 = undefined;
    const eager = try vp.eagerLines(@embedFile("cuda_vision.zig"), &lines);
    try t.expectEqual(@as(usize, 73), eager.len);
    try t.expectEqual(eager.len, vp.program.len);
    var buf: [512]u8 = undefined;
    for (vp.program, eager) |l, e| {
        const n = indent(e);
        try t.expectEqual(@as(usize, l.depth) * 4, n);
        try t.expectEqualStrings(e[n..], try vp.render(&buf, l.step));
    }
}

fn kinds(nodes: []const vp.Node, k: vp.Kind) usize {
    var n: usize = 0;
    for (nodes) |x| n += @intFromBool(x.kind == k);
    return n;
}

test "ViT graph plan: 50 layers expand to 1628 image nodes and 1629 video nodes, layer by layer" {
    const g = try geo();
    const image = try vx.expand(t.allocator, &g, .{ .gh = 8, .gw = 8 }, bind);
    defer t.allocator.free(image);
    const video = try vx.expand(t.allocator, &g, .{ .gh = 8, .gw = 8, .pool = 2 }, bind);
    defer t.allocator.free(video);
    try t.expectEqual(@as(usize, 1628), image.len);
    try t.expectEqual(@as(usize, 1629), video.len);
    try t.expectEqual(@as(usize, 6), kinds(image, .upload));
    try t.expectEqual(@as(usize, 4 + 50 * 16 + 5), kinds(image, .copy));
    try t.expectEqual(@as(usize, 50 * 6 + 3), kinds(image, .project));
    try t.expectEqual(@as(usize, 50), kinds(image, .attn));
    try t.expectEqual(@as(usize, 0), kinds(image, .video_pool));
    try t.expectEqual(@as(usize, 1), kinds(video, .video_pool));
    var full: u64 = 0;
    for (image) |x| if (x.kind == .attn) {
        full += x.words[8];
    };
    try t.expectEqual(@as(u64, 13), full); // layers 3, 7, ..., 47 and 49
    // every layer's nodes carry its index, in order, and its weights are copied again under that index
    var last: u16 = 0;
    for (image) |x| if (x.kind == .attn) {
        try t.expect(x.layer >= last);
        last = x.layer;
    };
    try t.expectEqual(@as(u16, 49), last);
}

test "ViT graph plan: a replay runs the uploads, then the graph body, then the sync: the eager order exactly" {
    const g = try geo();
    const nodes = try vx.expand(t.allocator, &g, .{ .gh = 6, .gw = 10 }, bind);
    defer t.allocator.free(nodes);
    const s = try vp.split(nodes);
    try t.expectEqual(@as(usize, 6), s.inputs.len);
    try t.expectEqual(@as(usize, 1), s.tail.len);
    try t.expectEqual(nodes.len, s.inputs.len + s.body.len + s.tail.len);
    const order = [_]vg.Buf{ .pixels, .perm, .inv_perm, .seg, .cos, .sin };
    for (s.inputs, order) |x, b| try t.expectEqual(b, x.ext[0].buf);
    try t.expectEqual(vp.Kind.copy, s.body[0].kind);
    try t.expectEqual(vp.Kind.rms, s.body[s.body.len - 1].kind);
    try t.expectEqual(vp.Kind.sync, s.tail[0].kind);
    for (s.body, nodes[s.inputs.len .. nodes.len - 1]) |a, b| try t.expect(std.meta.eql(a, b));
    const mid = try t.allocator.dupe(vp.Node, nodes);
    defer t.allocator.free(mid);
    mid[100].kind = .sync; // a host synchronize mid-body: no graph can hold it
    try t.expectError(error.VisionGraphBody, vp.split(mid));
}

fn sameWords(a: []const vp.Node, b: []const vp.Node) !usize {
    try t.expectEqual(a.len, b.len);
    var diff: usize = 0;
    for (a, b) |x, y| {
        try t.expectEqual(x.kind, y.kind);
        try t.expectEqual(x.layer, y.layer);
        try t.expectEqual(x.n, y.n);
        for (x.words[0..x.n], y.words[0..y.n]) |p, q| diff += @intFromBool(p != q);
    }
    return diff;
}

test "ViT graph plan: a held graph rebound to a new output equals the eager encode word for word" {
    const g = try geo();
    for ([_]vg.Shape{ .{ .gh = 2, .gw = 2 }, .{ .gh = 34, .gw = 36 }, .{ .gh = 8, .gw = 12, .pool = 2 } }) |shape| {
        const held = try vx.expand(t.allocator, &g, shape, bind);
        defer t.allocator.free(held);
        var next = bind;
        next.dst = 0x7b00_0000_4000;
        const eager = try vx.expand(t.allocator, &g, shape, next);
        defer t.allocator.free(eager);
        const hs = try vp.split(held);
        const table = try vp.slots(t.allocator, hs);
        defer t.allocator.free(table);
        try t.expectEqual(@as(usize, 7), table.len);
        for (table[0..6], 0..) |s, i| try t.expectEqual(vp.Slot{ .node = @intCast(i), .word = 0, .kind = .input }, s);
        try t.expectEqual(vp.Slot{ .node = @intCast(hs.body.len - 1), .word = 1, .kind = .output }, table[6]);
        // the held body differs from the next eager encode in the output pointer alone
        try t.expectEqual(@as(usize, 1), try sameWords(held, eager));
        const body = try t.allocator.dupe(vp.Node, hs.body);
        defer t.allocator.free(body);
        vp.rebind(body, table, next.dst);
        try t.expectEqual(@as(usize, 0), try sameWords(body, (try vp.split(eager)).body));
    }
}

test "ViT graph plan: every node stays inside its buffer, the slab and the caller's output, at every edge shape" {
    const g = try geo();
    const slab = try vp.slabBytes(&g);
    const shapes = [_]vg.Shape{
        .{ .gh = 2, .gw = 2 },     .{ .gh = 6, .gw = 10 },           .{ .gh = 32, .gw = 32 },           .{ .gh = 34, .gw = 36 },
        .{ .gh = 128, .gw = 128 }, .{ .gh = 4, .gw = 4, .pool = 2 }, .{ .gh = 8, .gw = 12, .pool = 2 },
    };
    for (shapes) |shape| {
        const arena = try vg.Arena.init(&g, shape);
        for (0..vg.arena_parts) |i| {
            try t.expectEqual(@as(u64, 0), arena.offset[i] % vg.arena_align);
            if (i > 0) try t.expect(arena.offset[i] >= arena.offset[i - 1] + arena.size[i - 1]);
        }
        const nodes = try vx.expand(t.allocator, &g, shape, bind);
        defer t.allocator.free(nodes);
        for (nodes) |x| for (x.ext[0..x.n_ext]) |e| {
            const cap: u64 = switch (e.buf) {
                .slab => slab,
                .dst => @as(u64, shape.outTokens()) * g.text * 2,
                .workspace => unreachable,
                else => arena.part(e.buf).size,
            };
            try t.expect(e.off + e.bytes <= cap);
            try t.expect(e.bytes > 0);
        };
        // the pixel shuffle reads the pooled rows from x_b for a video group, from x_a for an image
        for (nodes) |x| if (x.kind == .pixel_shuffle) {
            const from: vg.Buf = if (shape.pool == 2) .x_b else .x_a;
            try t.expectEqual(bind.arena + arena.part(from).offset, x.words[0]);
        };
    }
}

test "ViT graph plan: arena parts are encode's allocation sizes (a 4 x 4 image, hard values)" {
    const g = try geo();
    const a = try vg.Arena.init(&g, .{ .gh = 4, .gw = 4 });
    try t.expectEqual(@as(u64, 16 * 1176 * 4), a.part(.pixels).size);
    try t.expectEqual(@as(u64, 16 * 1536 * 2), a.part(.x_b).size);
    try t.expectEqual(@as(u64, 16 * 8960 * 2), a.part(.mlp).size);
    try t.expectEqual(@as(u64, 4 * 4096 * 2), a.part(.ad2).size);
    try t.expectEqual(@as(u64, 16 * 2 * 4), a.part(.seg).size);
    try t.expectEqual(@as(u64, 16 * 48 * 4), a.part(.sin).size);
    const b = try vg.Arena.init(&g, .{ .gh = 2, .gw = 2 });
    try t.expectEqual(@as(u64, @max(4 * 8960 * 2, 1 * 6656 * 2)), b.part(.mlp).size);
    try t.expectEqual(@as(u64, 1 * 4096 * 2), b.part(.ad1).size);
    // the eager allocation lines these sizes copy
    const src = @embedFile("cuda_vision.zig");
    for ([_][]const u8{
        "var pixels_dev = try cuda.DeviceBuffer.alloc(v.d, pixels.len * @sizeOf(f32));",
        "var x_b = try cuda.DeviceBuffer.alloc(v.d, n_us * D * 2);",
        "var mlp_dev = try cuda.DeviceBuffer.alloc(v.d, @max(n_us * F * 2, cap_tok * @max(v.cfg.out_hidden_size, H_txt) * 2));",
        "var ad2_dev = try cuda.DeviceBuffer.alloc(v.d, cap_tok * P * 2);",
        "var seg_dev = try cuda.DeviceBuffer.alloc(v.d, n_us * 2 * @sizeOf(u32));",
        "const cap_tok: usize = @max(@as(usize, 1), n_us / 4);",
        "const slab_bytes = alignUp(@max(@max(max_layer_bytes, stem_bytes), tail_bytes), 4096);",
    }) |anchor| try t.expectEqual(@as(usize, 1), std.mem.count(u8, src, anchor));
}

test "ViT graph plan: edge shapes: one output token, odd grids, video divisibility and overflow are refused exactly" {
    const g = try geo();
    try t.expectEqual(@as(u32, 1), (vg.Shape{ .gh = 2, .gw = 2 }).outTokens());
    try t.expectEqual(@as(u32, 15), (vg.Shape{ .gh = 6, .gw = 10 }).outTokens());
    try t.expectEqual(@as(u32, 306), (vg.Shape{ .gh = 34, .gw = 36 }).outTokens());
    try t.expectEqual(@as(u32, 1), (vg.Shape{ .gh = 4, .gw = 4, .pool = 2 }).outTokens());
    try t.expectEqual(@as(u32, 6), (vg.Shape{ .gh = 8, .gw = 12, .pool = 2 }).outTokens());
    const refused = [_]vg.Shape{
        .{ .gh = 1, .gw = 1 },            .{ .gh = 0, .gw = 4 },            .{ .gh = 3, .gw = 4 },
        .{ .gh = 4, .gw = 6, .pool = 2 }, .{ .gh = 2, .gw = 2, .pool = 2 }, .{ .gh = 4, .gw = 4, .pool = 3 },
    };
    for (refused) |s| {
        try t.expectError(error.InvalidVisionGrid, vg.Arena.init(&g, s));
        try t.expectError(error.InvalidVisionGrid, vx.expand(t.allocator, &g, s, bind));
    }
    try t.expectError(error.VisionGraphOverflow, vg.Arena.init(&g, .{ .gh = 65536, .gw = 65536 }));
    try t.expectError(error.VisionGraphOverflow, vg.Arena.init(&g, .{ .gh = 4, .gw = 1 << 31 }));
    // geometry refusals mirror Vision.validateConfig
    try t.expectError(error.InvalidVisionGrid, vg.Geometry.of(&vcfg.VisionConfig{ .merge_size = 3 }));
    try t.expectError(error.InvalidVisionGrid, vg.Geometry.of(&vcfg.VisionConfig{ .out_hidden_size = 1 }));
    try t.expectError(error.UnsupportedVisionHeadDim, vg.Geometry.of(&vcfg.VisionConfig{ .num_attention_heads = 12 }));
    try t.expectError(error.VisionGraphOverflow, vg.Geometry.of(&vcfg.VisionConfig{ .patch_size = 1 << 16 }));
}

test {
    _ = @import("vit_graph_table_test.zig");
}
