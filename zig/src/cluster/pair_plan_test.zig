//! Host regressions for explicit RDMA transport refusal and resolved `--rdma-iface` persistence.
const std = @import("std");
const platform = @import("sys");
const cli = @import("cli.zig");
const config = @import("config.zig");
const mcdma_link = @import("mcdma_link.zig");
const store = @import("pair_store.zig");
const fixtures = @import("probe_fixtures.zig");

const io = std.testing.io;

const RunResult = struct { out: []const u8, err: []const u8, code: u8 };

fn runCli(a: std.mem.Allocator, args: []const []const u8) !RunResult {
    var out: std.Io.Writer.Allocating = .init(a);
    var err_w: std.Io.Writer.Allocating = .init(a);
    var sys: cli.System = .{ .io = io };
    const code = try cli.run(.{ .io = io, .a = a, .out = &out.writer, .err = &err_w.writer, .runner = sys.runner() }, args);
    return .{ .out = out.written(), .err = err_w.written(), .code = code };
}

fn has(text: []const u8, needle: []const u8) bool {
    if (std.mem.indexOf(u8, text, needle) != null) return true;
    std.debug.print("missing \"{s}\" in:\n{s}\n", .{ needle, text });
    return false;
}

fn writeCudaProbe(dir: std.Io.Dir, name: []const u8, mid: []const u8, ibv: []const u8) !void {
    try dir.createDirPath(io, name);
    var sub = try dir.openDir(io, name, .{});
    defer sub.close(io);
    const files = [_][2][]const u8{
        .{ "meminfo.txt", "MemTotal:       131072000 kB\nMemAvailable:    96000000 kB\n" },
        .{ "nvidia.txt", "NVIDIA GB10, [N/A], [N/A]\n" },
        .{ "ibv_devinfo.txt", ibv },
        .{ "df-root.txt", "Filesystem     1K-blocks      Used Available Use% Mounted on\n/dev/nvme0n1p2 900000000 100000000 750000000  12% /\n" },
        .{ "machine-id.txt", mid },
    };
    for (files) |f| try sub.writeFile(io, .{ .sub_path = f[0], .data = f[1] });
}

test "cluster up: explicit --transport roce and tb5 refuse empty RDMA probes while auto falls back with reason" {
    if (comptime platform.windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});

    try writeCudaProbe(tmp.dir, "cuda-a", "33333333333333333333333333333333\n", "");
    try writeCudaProbe(tmp.dir, "cuda-b", "44444444444444444444444444444444\n", "");
    const code = try store.generateCode(io);
    const fp = store.codeFingerprint(&code);
    const fp_str = store.formatFingerprint(&fp);
    const cuda_cfg = try std.fs.path.join(a, &.{ root, "empty-cuda", "cluster.json" });
    try std.testing.expectEqual(@as(u8, 0), (try runCli(a, &.{ "cluster", "pair", "cuda-b.local", "--code", &code, "--fingerprint", &fp_str, "--name", "cuda-b", "--local-name", "cuda-a", "--local-host", "cuda-a.local", "--cluster", "emptycuda", "--backend", "cuda", "--transport", "auto", "--gpu-limit-gb", "100", "--config", cuda_cfg })).code);

    const roce_refused = try runCli(a, &.{ "cluster", "up", "review-model", "--mode", "disaggregated", "--transport", "roce", "--dry-run", "--json", "--config", cuda_cfg, "--probes", root });
    try std.testing.expectEqual(@as(u8, 1), roce_refused.code);
    try std.testing.expect(has(roce_refused.err, "0 active roce port(s)"));
    try std.testing.expectEqual(@as(usize, 0), roce_refused.out.len);

    const tb5_on_cuda = try runCli(a, &.{ "cluster", "up", "review-model", "--mode", "disaggregated", "--transport", "tb5", "--dry-run", "--json", "--config", cuda_cfg, "--probes", root });
    try std.testing.expectEqual(@as(u8, 1), tb5_on_cuda.code);
    try std.testing.expect(has(tb5_on_cuda.err, "tb5 links require Metal nodes"));

    const auto_cuda = try runCli(a, &.{ "cluster", "up", "review-model", "--mode", "disaggregated", "--transport", "auto", "--dry-run", "--json", "--config", cuda_cfg, "--probes", root });
    if (auto_cuda.code != 0) std.debug.print("{s}{s}", .{ auto_cuda.out, auto_cuda.err });
    try std.testing.expectEqual(@as(u8, 0), auto_cuda.code);
    const auto_doc = try std.json.parseFromSlice(std.json.Value, a, auto_cuda.out, .{});
    try std.testing.expectEqualStrings("tcp", auto_doc.value.object.get("transport").?.string);
    const cuda_reason = auto_doc.value.object.get("fallback_reason").?.string;
    try std.testing.expect(cuda_reason.len > 0);
    try std.testing.expect(has(cuda_reason, "no active ConnectX RoCE RDMA ports"));

    const mac_names = [_][]const u8{ "mac-empty-a", "mac-empty-b" };
    try fixtures.writeHosts(io, a, tmp.dir, &mac_names, &.{});
    const mac_cfg = try std.fs.path.join(a, &.{ root, "empty-mac", "cluster.json" });
    try std.testing.expectEqual(@as(u8, 0), (try runCli(a, &.{ "cluster", "pair", "mac-empty-b.local", "--code", &code, "--fingerprint", &fp_str, "--name", "mac-empty-b", "--local-name", "mac-empty-a", "--local-host", "mac-empty-a.local", "--cluster", "emptymac", "--backend", "metal", "--transport", "auto", "--config", mac_cfg })).code);

    const tb5_refused = try runCli(a, &.{ "cluster", "up", "review-model", "--mode", "disaggregated", "--transport", "tb5", "--dry-run", "--json", "--config", mac_cfg, "--probes", root });
    try std.testing.expectEqual(@as(u8, 1), tb5_refused.code);
    try std.testing.expect(has(tb5_refused.err, "0 active tb5 port(s)"));
    try std.testing.expectEqual(@as(usize, 0), tb5_refused.out.len);

    const auto_mac = try runCli(a, &.{ "cluster", "up", "review-model", "--mode", "disaggregated", "--transport", "auto", "--dry-run", "--json", "--config", mac_cfg, "--probes", root });
    if (auto_mac.code != 0) std.debug.print("{s}{s}", .{ auto_mac.out, auto_mac.err });
    try std.testing.expectEqual(@as(u8, 0), auto_mac.code);
    const mac_doc = try std.json.parseFromSlice(std.json.Value, a, auto_mac.out, .{});
    try std.testing.expectEqualStrings("tcp", mac_doc.value.object.get("transport").?.string);
    const mac_reason = mac_doc.value.object.get("fallback_reason").?.string;
    try std.testing.expect(mac_reason.len > 0);
    try std.testing.expect(has(mac_reason, "no active Thunderbolt 5 RDMA ports"));
}

test "cluster up: --rdma-iface override persists to pairing metadata and succeeds on subsequent cluster up" {
    if (comptime platform.windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});

    try writeCudaProbe(tmp.dir, "spark-1", "55555555555555555555555555555555\n", @embedFile("testdata/gb10-ibv.txt"));
    try writeCudaProbe(tmp.dir, "spark-2", "66666666666666666666666666666666\n", @embedFile("testdata/gb10-ibv.txt"));
    const code = try store.generateCode(io);
    const fp = store.codeFingerprint(&code);
    const fp_str = store.formatFingerprint(&fp);
    const cfg = try std.fs.path.join(a, &.{ root, "persist-iface", "cluster.json" });

    try std.testing.expectEqual(@as(u8, 0), (try runCli(a, &.{ "cluster", "pair", "spark-2.local", "--code", &code, "--fingerprint", &fp_str, "--name", "spark-2", "--local-name", "spark-1", "--local-host", "spark-1.local", "--cluster", "sparks", "--backend", "cuda", "--transport", "auto", "--gpu-limit-gb", "100", "--library", "/bin/sh", "--config", cfg })).code);

    const first = try runCli(a, &.{ "cluster", "up", "deepseek-v4.1", "--mode", "disaggregated", "--transport", "roce", "--rdma-iface", "enp1s0f0np0", "--config", cfg, "--probes", root, "--json" });
    if (first.code != 0) std.debug.print("{s}{s}", .{ first.out, first.err });
    try std.testing.expectEqual(@as(u8, 0), first.code);
    try std.testing.expect(has(first.out, "\"transport\":\"mcdma\""));
    try std.testing.expect(has(first.out, "\"link_count\":1"));

    const saved_raw = (try store.readPrivateFileAlloc(a, io, cfg, store.max_config_bytes)).?;
    try std.testing.expect(has(saved_raw, "\"rdma_iface\": \"enp1s0f0np0\""));
    var probs: config.Problems = .{ .a = a };
    const parsed_saved = try config.parse(a, saved_raw, &probs);
    try std.testing.expect(probs.ok());
    var why: []const u8 = "";
    try mcdma_link.specAll(a, parsed_saved, parsed_saved.model("deepseek-v4.1").?, .{}, &why);

    const second = try runCli(a, &.{ "cluster", "up", "deepseek-v4.1", "--mode", "disaggregated", "--config", cfg, "--probes", root, "--json" });
    if (second.code != 0) std.debug.print("{s}{s}", .{ second.out, second.err });
    try std.testing.expectEqual(@as(u8, 0), second.code);
    try std.testing.expect(has(second.out, "\"transport\":\"mcdma\""));
    try std.testing.expect(has(second.out, "\"interconnect\":\"roce\""));
    try std.testing.expect(has(second.out, "\"link_count\":1"));

    // Legacy saved files that have links[].ends[].via without pairing.peers.*.rdma_iface also recover cleanly.
    const stripped = try std.mem.replaceOwned(u8, a, saved_raw, ", \"rdma_iface\": \"enp1s0f0np0\"", "");
    try store.writePrivateFileAtomic(a, io, cfg, stripped);
    const loaded = (try store.loadCluster(a, io, cfg)).?;
    try std.testing.expectEqualStrings("enp1s0f0np0", loaded.peers[0].rdma_iface.?);
    try std.testing.expectEqualStrings("enp1s0f0np0", loaded.peers[1].rdma_iface.?);
    const third = try runCli(a, &.{ "cluster", "up", "deepseek-v4.1", "--mode", "disaggregated", "--config", cfg, "--probes", root, "--dry-run", "--json" });
    if (third.code != 0) std.debug.print("{s}{s}", .{ third.out, third.err });
    try std.testing.expectEqual(@as(u8, 0), third.code);
    try std.testing.expect(has(third.out, "\"transport\":\"mcdma\""));
}
