//! Same-build, same-cut Metal state census; snapshot bytes and the restored position, not only continuation logits.
const std = @import("std");
const q = @import("tensorfold").qwen27;
const hs = @import("fabric").hybrid_state;
const imp = @import("import.zig");

fn sha(a: std.mem.Allocator, bytes: []const u8) ![]const u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return std.fmt.allocPrint(a, "{x}", .{&digest});
}

fn image(a: std.mem.Allocator, r: *q.decode_round.Runner, at: u32) ![]u8 {
    const state = try q.snapshot.saveSlot(a, r, 0, null, at, null);
    defer q.snapshot.drop(a, state);
    return imp.read(a, r, state);
}

fn save(io: std.Io, a: std.mem.Allocator, prefix: []const u8, suffix: []const u8, h: hs.Header, body: []const u8) !void {
    const path = try std.fmt.allocPrint(a, "{s}.{s}.tfhs", .{ prefix, suffix });
    const f = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer f.close(io);
    try f.writeStreamingAll(io, std.mem.asBytes(&h));
    try f.writeStreamingAll(io, body);
}

pub fn run(a: std.mem.Allocator, io: std.Io, r: *q.decode_round.Runner, ids: []const u32, path: []const u8, out: []const u8) !void {
    const file = try imp.readState(a, io, path);
    defer a.free(file);
    if (file.len < @sizeOf(hs.Header)) return error.NotAHybridState;
    var header: hs.Header = undefined;
    @memcpy(std.mem.asBytes(&header), file[0..@sizeOf(hs.Header)]);
    try header.check(hs.qwen27, ids);
    if (header.at % 16 != 0) return error.CensusCutNotPageAligned;
    const producer = file[@sizeOf(hs.Header)..];
    if (producer.len != header.total) return error.HybridStateLength;
    try imp.sized(r, header.at);
    try r.reset(0);
    try imp.feed(r, ids[0..header.at], false);
    const local_at = r.offsets[0];
    const local = try image(a, r, header.at);
    defer a.free(local);
    const state = try q.snapshot.blank(a, r, null, header.at);
    defer q.snapshot.drop(a, state);
    @memcpy(state.buf.contents()[0..producer.len], producer);
    try q.snapshot.restoreSlot(a, r, 0, null, state);
    const restored_at = r.offsets[0];
    const restored = try image(a, r, header.at);
    defer a.free(restored);
    try save(io, a, out, "local", header, local);
    try save(io, a, out, "restored", header, restored);
    var pieces: std.ArrayList(hs.Piece) = .empty;
    defer pieces.deinit(a);
    try hs.pieces(hs.qwen27, header.at, &pieces, a);
    var w = std.Io.Writer.Allocating.init(a);
    var j: std.json.Stringify = .{ .writer = &w.writer, .options = .{} };
    var all = local_at == header.at and restored_at == header.at and state.at == header.at;
    try j.beginObject();
    try j.objectField("positions");
    try j.write(.{ .header_at = header.at, .fresh_slot_at = local_at, .restored_slot_at = restored_at, .snapshot_at = state.at, .attention_row_start = @as(u32, 0), .attention_row_end_exclusive = header.at, .note = "No drafter; slot position is Runner.offsets[0], restored from snapshot.at; RoPE positions are embodied in the compared K rows. Physical page addresses are not model state." });
    try j.objectField("producer_body_sha256");
    try j.write(try sha(a, producer));
    try j.objectField("fresh_body_sha256");
    try j.write(try sha(a, local));
    try j.objectField("restored_body_sha256");
    try j.write(try sha(a, restored));
    try j.objectField("sections");
    try j.beginArray();
    for (pieces.items) |p| {
        const start: usize = @intCast(p.off);
        const end: usize = @intCast(p.off + p.len);
        const equal = std.mem.eql(u8, producer[start..end], local[start..end]) and std.mem.eql(u8, local[start..end], restored[start..end]);
        all = all and equal;
        try j.write(.{ .kind = @tagName(p.kind), .layer_within_kind = p.layer, .head = p.head, .offset = p.off, .bytes = p.len, .producer_sha256 = try sha(a, producer[start..end]), .fresh_sha256 = try sha(a, local[start..end]), .restored_sha256 = try sha(a, restored[start..end]), .bit_equal = equal });
    }
    try j.endArray();
    try j.objectField("all_bit_equal");
    try j.write(all);
    try j.endObject();
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = out, .data = w.written() });
    std.debug.print("RESULT census: {d} sections at {d}, fresh/restored position {d}/{d}, all bit-equal {any}; {s}\n", .{ pieces.items.len, header.at, local_at, restored_at, all, out });
    if (!all) return error.StateCensusNotExact;
}
