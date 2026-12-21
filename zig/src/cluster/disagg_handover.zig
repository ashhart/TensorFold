//! Authenticated TCP Prefill->Decode KV/recurrent handover server and client with fail-closed verification.
const std = @import("std");
const platform = @import("sys");
const fabric = @import("fabric");
const auth = platform.rank_auth;
const tcp_frame = @import("tcp_frame.zig");
const dw = @import("disagg_wire.zig");
const resources = @import("disagg_resources.zig");

const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

/// Snapshot produced by the prefill node: MKVH protocol 1/2 manifest, gather sources, and guaranteed slot release.
pub const PrefillOutput = struct {
    first_token: ?u32,
    state_tokens: u32,
    manifest: fabric.manifest.Manifest,
    sources: []const fabric.frames.Source,
    release_ctx: ?*anyopaque = null,
    release_fn: ?*const fn (ptr: *anyopaque) void = null,

    pub fn release(o: *PrefillOutput) void {
        if (o.release_fn) |f| {
            o.release_fn = null;
            f(o.release_ctx.?);
        }
    }
};

/// Prefill node engine hook: validates fingerprint, runs prefill + optional first token, and exposes state slices.
pub const PrefillExecutor = struct {
    ptr: *anyopaque,
    fingerprint_fn: *const fn (ptr: *anyopaque) dw.Fingerprint,
    prefill_fn: *const fn (ptr: *anyopaque, a: Allocator, handoff_id: [16]u8, prompt: []const u32, sampling: ?dw.SamplingSpec, compute_first_token: bool) anyerror!PrefillOutput,

    pub fn fingerprint(e: PrefillExecutor) dw.Fingerprint {
        return e.fingerprint_fn(e.ptr);
    }

    pub fn prefill(e: PrefillExecutor, a: Allocator, handoff_id: [16]u8, prompt: []const u32, sampling: ?dw.SamplingSpec, compute_first_token: bool) anyerror!PrefillOutput {
        return e.prefill_fn(e.ptr, a, handoff_id, prompt, sampling, compute_first_token);
    }
};

/// Decode node state destination: stages chunks privately and either commits atomically or aborts cleanly.
pub const DecodeSink = struct {
    ptr: *anyopaque,
    fingerprint_fn: *const fn (ptr: *anyopaque) dw.Fingerprint,
    begin_fn: *const fn (ptr: *anyopaque, handoff_id: [16]u8, meta: dw.HandoverMeta, m: fabric.manifest.Manifest) anyerror!*anyopaque,
    put_chunk_fn: *const fn (ptr: *anyopaque, slot: *anyopaque, layer: *const fabric.manifest.Layer, row_start: u64, rows: u64, bytes: []const u8) anyerror!void,
    commit_fn: *const fn (ptr: *anyopaque, slot: *anyopaque, prompt: []const u32, first_token: ?u32) anyerror!void,
    abort_fn: *const fn (ptr: *anyopaque, slot: *anyopaque) void,

    pub fn fingerprint(s: DecodeSink) dw.Fingerprint {
        return s.fingerprint_fn(s.ptr);
    }
};

pub const ServerOptions = struct {
    io_timeout_ms: u64 = 15_000,
    max_chunk_bytes: u32 = 2 << 20,
    max_concurrent: u32 = 16,
    max_req_bytes: usize = 8 << 20,
};

pub const ClientOptions = struct {
    connect_timeout_ms: u64 = 10_000,
    io_timeout_ms: u64 = 15_000,
    max_chunk_bytes: u32 = 2 << 20,
    compute_first_token: bool = true,
    sampling: ?dw.SamplingSpec = null,
};

pub const HandoverResult = struct {
    handoff_id: [16]u8,
    state_tokens: u32,
    first_token: ?u32,
    chunks: u32,
    bytes: u64,
    state_sha256: [32]u8,
};

const WorkerJob = struct {
    server: *PrefillServer,
    stream: tcp_frame.Stream,
    next: ?*WorkerJob = null,
};

/// Prefill node TCP handover server: authenticates decode peers, checks fingerprints, and streams verified state.
pub const PrefillServer = struct {
    gpa: Allocator,
    listener: tcp_frame.Listener,
    secret: auth.Secret,
    executor: PrefillExecutor,
    opts: ServerOptions,
    stopping: std.atomic.Value(bool) = .init(false),
    active_slots: std.atomic.Value(u32) = .init(0),
    workers: resources.Workers = .{},
    jobs_lock: std.atomic.Mutex = .unlocked,
    jobs: ?*WorkerJob = null,
    completed: std.atomic.Value(u64) = .init(0),
    refused: std.atomic.Value(u64) = .init(0),
    auth_failures: std.atomic.Value(u64) = .init(0),
    accept_thread: ?std.Thread = null,

    pub fn start(gpa: Allocator, io: std.Io, host: []const u8, listen_port: u16, secret: auth.Secret, executor: PrefillExecutor, opts: ServerOptions) !*PrefillServer {
        if (opts.max_concurrent == 0 or opts.max_chunk_bytes == 0) return error.InvalidCapacity;
        const srv = try gpa.create(PrefillServer);
        errdefer gpa.destroy(srv);
        var lis = try tcp_frame.Listener.open(io, host, listen_port, &secret);
        errdefer lis.close();
        srv.* = .{ .gpa = gpa, .listener = lis, .secret = secret, .executor = executor, .opts = opts };
        srv.accept_thread = try std.Thread.spawn(.{}, acceptLoop, .{srv});
        return srv;
    }

    pub fn port(srv: *const PrefillServer) u16 {
        return srv.listener.port;
    }

    pub fn activeSlots(srv: *const PrefillServer) u32 {
        return srv.active_slots.load(.acquire);
    }

    pub fn completedCount(srv: *const PrefillServer) u64 {
        return srv.completed.load(.acquire);
    }

    pub fn refusedCount(srv: *const PrefillServer) u64 {
        return srv.refused.load(.acquire);
    }

    pub fn authFailures(srv: *const PrefillServer) u64 {
        return srv.auth_failures.load(.acquire);
    }

    pub fn stop(srv: *PrefillServer) void {
        srv.stopping.store(true, .release);
        srv.listener.close();
        if (srv.accept_thread) |t| t.join();
        while (!srv.jobs_lock.tryLock()) std.atomic.spinLoopHint();
        var job = srv.jobs;
        while (job) |j| : (job = j.next) j.stream.abort();
        srv.jobs_lock.unlock();
        while (srv.workers.active.load(.acquire) > 0) sleepMs(1);
        std.crypto.secureZero(u8, std.mem.asBytes(&srv.secret));
        srv.gpa.destroy(srv);
    }

    fn acceptLoop(srv: *PrefillServer) void {
        while (!srv.stopping.load(.acquire)) {
            var accepted = srv.listener.accept(&srv.secret, &.{.disagg_kv}, 100) catch |err| {
                if (err == error.Timeout) continue;
                if (srv.stopping.load(.acquire)) return;
                _ = srv.auth_failures.fetchAdd(1, .acq_rel);
                continue;
            };
            if (!srv.workers.acquire(srv.opts.max_concurrent)) {
                accepted.stream.close();
                _ = srv.refused.fetchAdd(1, .acq_rel);
                continue;
            }
            const job = srv.gpa.create(WorkerJob) catch {
                srv.workers.release();
                accepted.stream.close();
                continue;
            };
            job.* = .{ .server = srv, .stream = accepted.stream };
            while (!srv.jobs_lock.tryLock()) std.atomic.spinLoopHint();
            job.next = srv.jobs;
            srv.jobs = job;
            srv.jobs_lock.unlock();
            const t = std.Thread.spawn(.{}, runWorker, .{job}) catch {
                srv.unregister(job);
                srv.workers.release();
                job.stream.close();
                srv.gpa.destroy(job);
                continue;
            };
            t.detach();
        }
    }

    fn runWorker(job: *WorkerJob) void {
        const srv = job.server;
        defer {
            srv.unregister(job);
            job.stream.close();
            srv.gpa.destroy(job);
            srv.workers.release();
        }
        srv.serveOne(&job.stream);
    }

    fn unregister(srv: *PrefillServer, job: *WorkerJob) void {
        while (!srv.jobs_lock.tryLock()) std.atomic.spinLoopHint();
        defer srv.jobs_lock.unlock();
        var at = &srv.jobs;
        while (at.*) |j| {
            if (j == job) {
                at.* = j.next;
                return;
            }
            at = &j.next;
        }
    }

    fn serveOne(srv: *PrefillServer, stream: *tcp_frame.Stream) void {
        var arena: std.heap.ArenaAllocator = .init(srv.gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const req_frame = stream.recvFrameAlloc(a, srv.opts.max_req_bytes, srv.opts.io_timeout_ms) catch return;
        if (req_frame.kind != @backingInt(dw.Kind.prefill_req)) {
            _ = srv.refused.fetchAdd(1, .acq_rel);
            sendRefuse(a, stream, @splat(0), .bad_request, "expected prefill_req", srv.opts.io_timeout_ms);
            return;
        }
        const req = dw.decodePrefillRequest(a, req_frame.payload) catch |err| {
            _ = srv.refused.fetchAdd(1, .acq_rel);
            sendRefuse(a, stream, @splat(0), .bad_request, @errorName(err), srv.opts.io_timeout_ms);
            return;
        };
        const slot_idx = srv.active_slots.fetchAdd(1, .acq_rel);
        var slot_held = true;
        defer if (slot_held) {
            _ = srv.active_slots.fetchSub(1, .acq_rel);
        };
        if (slot_idx >= srv.opts.max_concurrent) {
            slot_held = false;
            _ = srv.active_slots.fetchSub(1, .acq_rel);
            _ = srv.refused.fetchAdd(1, .acq_rel);
            sendRefuse(a, stream, req.handoff_id, .capacity_full, "prefill handover slots full", srv.opts.io_timeout_ms);
            return;
        }
        const local_fp = srv.executor.fingerprint();
        local_fp.checkMatch(req.fingerprint) catch |err| {
            slot_held = false;
            _ = srv.active_slots.fetchSub(1, .acq_rel);
            _ = srv.refused.fetchAdd(1, .acq_rel);
            sendRefuse(a, stream, req.handoff_id, dw.refuseCodeFor(err), @errorName(err), srv.opts.io_timeout_ms);
            return;
        };
        var out = srv.executor.prefill(a, req.handoff_id, req.prompt, req.sampling, req.compute_first_token) catch |err| {
            slot_held = false;
            _ = srv.active_slots.fetchSub(1, .acq_rel);
            _ = srv.refused.fetchAdd(1, .acq_rel);
            sendRefuse(a, stream, req.handoff_id, .internal, @errorName(err), srv.opts.io_timeout_ms);
            return;
        };
        defer out.release();
        srv.streamOutput(a, stream, req, local_fp, &out) catch {
            _ = srv.refused.fetchAdd(1, .acq_rel);
            return;
        };
        _ = srv.completed.fetchAdd(1, .acq_rel);
    }

    fn streamOutput(srv: *PrefillServer, a: Allocator, stream: *tcp_frame.Stream, req: dw.PrefillRequest, fp: dw.Fingerprint, out: *PrefillOutput) !void {
        if (out.sources.len != out.manifest.layers.len) return error.SourceCountMismatch;
        const cap: usize = @intCast(@min(@min(req.max_chunk_bytes, srv.opts.max_chunk_bytes), dw.max_chunk_payload_bytes));
        var frames: resources.Frames = .{ .layers = out.manifest.layers, .cap = cap };
        var count: u32 = 0;
        var manifest = out.manifest;
        manifest.handoff = req.handoff_id;
        while (try frames.next()) |_| count = try std.math.add(u32, count, 1);
        manifest.frames = count;
        var manifest_out: std.Io.Writer.Allocating = .init(a);
        try fabric.manifest.write(manifest, &manifest_out.writer);
        const manifest_json = manifest_out.written();

        const scratch = try a.alloc(u8, cap);
        var whole = Sha256.init(.{});
        var total_bytes: u64 = 0;
        frames = .{ .layers = manifest.layers, .cap = cap };
        while (try frames.next()) |f| {
            const layer = manifest.layers[f.position];
            const expect = layer.frameBytes(f.row_start, f.rows) orelse return error.FrameSizeMismatch;
            if (expect > cap) return error.FrameTooLarge;
            const n = try out.sources[f.position].gather(f.row_start, f.rows, scratch);
            if (n != expect) return error.FrameSizeMismatch;
            whole.update(scratch[0..@intCast(n)]);
            total_bytes += n;
        }
        const state_sha = whole.finalResult();

        const meta_bytes = try dw.encodeHandoverMeta(a, .{
            .handoff_id = req.handoff_id,
            .fingerprint = fp,
            .prompt_len = @intCast(req.prompt.len),
            .prompt_sha256 = req.prompt_sha256,
            .state_tokens = out.state_tokens,
            .first_token = out.first_token,
            .total_chunks = count,
            .total_state_bytes = total_bytes,
            .state_sha256 = state_sha,
            .manifest_json = manifest_json,
        });
        try stream.sendFrame(@backingInt(dw.Kind.handover_meta), meta_bytes, tcp_frame.default_max_frame_bytes, srv.opts.io_timeout_ms);

        var chunks = resources.Chunks.init(srv.gpa);
        defer chunks.deinit();
        frames = .{ .layers = manifest.layers, .cap = cap };
        var idx: u32 = 0;
        while (try frames.next()) |f| : (idx += 1) {
            const layer = manifest.layers[f.position];
            const n = try out.sources[f.position].gather(f.row_start, f.rows, scratch);
            const slice = scratch[0..@intCast(n)];
            const digest = dw.chunkDigest(req.handoff_id, @intCast(idx), layer.index, layer.kind, f.row_start, f.rows, slice);
            const chunk_bytes = try dw.encodeStateChunk(chunks.next(), .{
                .handoff_id = req.handoff_id,
                .chunk_index = @intCast(idx),
                .layer_index = layer.index,
                .kind = layer.kind,
                .row_start = f.row_start,
                .rows = f.rows,
                .payload_sha256 = digest,
                .payload = slice,
            });
            try stream.sendFrame(@backingInt(dw.Kind.state_chunk), chunk_bytes, tcp_frame.default_max_frame_bytes, srv.opts.io_timeout_ms);
        }

        const ack = try stream.recvFrameAlloc(a, 1024, srv.opts.io_timeout_ms);
        if (ack.kind != @backingInt(dw.Kind.handover_commit)) return error.UnexpectedAck;
        const commit = try dw.decodeCommit(ack.payload);
        if (!std.mem.eql(u8, &commit.handoff_id, &req.handoff_id) or commit.accepted_chunks != count or
            commit.accepted_bytes != total_bytes or !std.crypto.timing_safe.eql([32]u8, commit.state_sha256, state_sha))
            return error.CommitMismatch;
    }
};

/// Pulls prefill + verified KV/recurrent state over authenticated TCP; aborts staging slot on any fault.
pub fn pullPrefill(gpa: Allocator, io: std.Io, host: []const u8, port: u16, secret: *const auth.Secret, handoff_id: [16]u8, prompt: []const u32, opts: ClientOptions, sink: DecodeSink) !HandoverResult {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stream = try tcp_frame.Stream.connect(io, host, port, secret, .disagg_kv, 1, 2, opts.connect_timeout_ms);
    defer stream.close();

    const local_fp = sink.fingerprint();
    const prompt_sha = dw.promptDigest(prompt);
    const req_bytes = try dw.encodePrefillRequest(a, .{
        .handoff_id = handoff_id,
        .fingerprint = local_fp,
        .prompt = prompt,
        .prompt_sha256 = prompt_sha,
        .sampling = opts.sampling,
        .compute_first_token = opts.compute_first_token,
        .max_chunk_bytes = opts.max_chunk_bytes,
    });
    try stream.sendFrame(@backingInt(dw.Kind.prefill_req), req_bytes, tcp_frame.default_max_frame_bytes, opts.io_timeout_ms);

    const first = try stream.recvFrameAlloc(a, tcp_frame.default_max_frame_bytes, opts.io_timeout_ms);
    if (first.kind == @backingInt(dw.Kind.handover_refuse)) {
        const ref = try dw.decodeRefuse(first.payload);
        return dw.errorFromRefuse(ref.code);
    }
    if (first.kind != @backingInt(dw.Kind.handover_meta)) return error.UnexpectedFrame;
    const meta = try dw.decodeHandoverMeta(first.payload);
    try local_fp.checkMatch(meta.fingerprint);
    if (!std.mem.eql(u8, &meta.handoff_id, &handoff_id)) return error.HandoffMismatch;
    if (meta.prompt_len != prompt.len or !std.crypto.timing_safe.eql([32]u8, meta.prompt_sha256, prompt_sha))
        return error.PromptMismatch;
    if (meta.state_tokens == 0 or meta.state_tokens > prompt.len) return error.InvalidStateLength;
    const parsed_manifest = try fabric.manifest.parseUpTo(a, meta.manifest_json, fabric.wire.recurrent_version);
    if (!std.mem.eql(u8, &parsed_manifest.handoff, &handoff_id) or parsed_manifest.frames != meta.total_chunks)
        return error.ManifestMismatch;
    if (parsed_manifest.prompt_tokens != meta.state_tokens) return error.ManifestMismatch;
    const expect_hex = fabric.wire.tokenSha256(prompt[0..meta.state_tokens]);
    if (!std.mem.eql(u8, &parsed_manifest.token_sha256, &expect_hex)) return error.PromptMismatch;

    const slot = try sink.begin_fn(sink.ptr, handoff_id, meta, parsed_manifest);
    var committed = false;
    defer if (!committed) sink.abort_fn(sink.ptr, slot);

    const next_row = try a.alloc(u64, parsed_manifest.layers.len);
    @memset(next_row, 0);
    var whole = Sha256.init(.{});
    var received_bytes: u64 = 0;

    var chunks = resources.Chunks.init(gpa);
    defer chunks.deinit();
    for (0..meta.total_chunks) |idx| {
        const frame = try stream.recvFrameAlloc(chunks.next(), @min(opts.max_chunk_bytes, dw.max_chunk_payload_bytes) + 128, opts.io_timeout_ms);
        if (frame.kind == @backingInt(dw.Kind.handover_refuse)) {
            const ref = try dw.decodeRefuse(frame.payload);
            return dw.errorFromRefuse(ref.code);
        }
        if (frame.kind != @backingInt(dw.Kind.state_chunk)) return error.UnexpectedFrame;
        const chunk = try dw.decodeStateChunk(frame.payload);
        if (!std.mem.eql(u8, &chunk.handoff_id, &handoff_id) or chunk.chunk_index != idx)
            return error.ChunkSequenceMismatch;
        const layer_pos = for (parsed_manifest.layers, 0..) |l, j| {
            if (l.index == chunk.layer_index) break j;
        } else return error.UnknownLayer;
        const layer = &parsed_manifest.layers[layer_pos];
        if (layer.kind != chunk.kind) return error.LayerKindMismatch;
        const fake_hdr: fabric.wire.Header = .{
            .kind = .data,
            .handoff = handoff_id,
            .layer = chunk.layer_index,
            .row_start = chunk.row_start,
            .rows = chunk.rows,
            .nbytes = chunk.payload.len,
        };
        if (!fabric.decoder.frameFits(layer, next_row[layer_pos], fake_hdr)) return error.InvalidChunkGeometry;
        try sink.put_chunk_fn(sink.ptr, slot, layer, chunk.row_start, chunk.rows, chunk.payload);
        next_row[layer_pos] += chunk.rows;
        received_bytes += chunk.payload.len;
        whole.update(chunk.payload);
    }

    for (parsed_manifest.layers, 0..) |l, j| if (next_row[j] != l.rows()) return error.TruncatedState;
    if (received_bytes != meta.total_state_bytes) return error.TruncatedState;
    if (!std.crypto.timing_safe.eql([32]u8, whole.finalResult(), meta.state_sha256)) return error.ChecksumMismatch;

    try sink.commit_fn(sink.ptr, slot, prompt, meta.first_token);
    committed = true;

    const commit_bytes = dw.encodeCommit(.{
        .handoff_id = handoff_id,
        .accepted_chunks = meta.total_chunks,
        .accepted_bytes = received_bytes,
        .state_sha256 = meta.state_sha256,
    });
    try stream.sendFrame(@backingInt(dw.Kind.handover_commit), &commit_bytes, 1024, opts.io_timeout_ms);
    return .{
        .handoff_id = handoff_id,
        .state_tokens = meta.state_tokens,
        .first_token = meta.first_token,
        .chunks = meta.total_chunks,
        .bytes = received_bytes,
        .state_sha256 = meta.state_sha256,
    };
}

fn sendRefuse(a: Allocator, stream: *tcp_frame.Stream, id: [16]u8, code: dw.RefuseCode, reason: []const u8, timeout_ms: u64) void {
    const body = dw.encodeRefuse(a, .{ .handoff_id = id, .code = code, .reason = reason }) catch return;
    stream.sendFrame(@backingInt(dw.Kind.handover_refuse), body, 4096, timeout_ms) catch {};
}

fn sleepMs(ms: u64) void {
    var ts: platform.c.timespec = .{ .sec = @intCast(ms / 1000), .nsec = @intCast((ms % 1000) * std.time.ns_per_ms) };
    _ = platform.c.nanosleep(&ts, null);
}
