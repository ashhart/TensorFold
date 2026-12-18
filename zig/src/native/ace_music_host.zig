//! Native Metal serving host for ACE-Music-V1-Flash: serial full-song generation behind engine_api.submit_music.
const std = @import("std");
const api = @import("engine_api");
const ace = @import("ace_music");
const mtl = @import("metal");
const cache_fit = @import("cache_fit.zig");
const Allocator = std.mem.Allocator;

pub const Options = struct {
    loop_depth: usize = 2,
    load_drafter: bool = true,
};

const Job = struct {
    id: api.Id,
    request: *const api.MusicRequest,
    sink: api.Sink,
};

pub const Host = struct {
    gpa: Allocator,
    io: std.Io,
    engine: *ace.pipeline.Engine,
    info_: api.Info = .{},
    mutex: std.Io.Mutex = .init,
    wake: std.Io.Condition = .init,
    worker: ?std.Thread = null,
    pending: ?Job = null,
    active_id: ?api.Id = null,
    cancel_flag: std.atomic.Value(bool) = .init(false),
    closing: bool = false,

    const vtable: api.Engine.VTable = .{
        .info = info,
        .submit = submitText,
        .submit_music = submitMusic,
        .cancel = cancel,
        .status = status,
        .memory = memory,
        .drain = drain,
    };

    fn self(p: *anyopaque) *Host {
        return @ptrCast(@alignCast(p));
    }

    fn info(p: *anyopaque) api.Info {
        return self(p).info_;
    }

    fn submitText(_: *anyopaque, _: api.Id, _: *const api.Request, _: api.Sink) api.SubmitError!void {
        return error.Closed;
    }

    fn submitMusic(p: *anyopaque, id: api.Id, r: *const api.MusicRequest, sink: api.Sink) api.MusicSubmitError!void {
        const h = self(p);
        if (r.caption.len == 0 or r.steps < 1 or r.steps > 100 or r.loop_depth < 1 or r.loop_depth > 3) {
            return error.InvalidRequest;
        }
        if (r.pcm.items.len != 0) return error.InvalidRequest;
        h.mutex.lockUncancelable(h.io);
        defer h.mutex.unlock(h.io);
        if (h.closing) return error.Closed;
        if (h.pending != null or h.active_id != null) return error.Busy;
        r.result.* = .{};
        h.pending = .{ .id = id, .request = r, .sink = sink };
        h.cancel_flag.store(false, .release);
        h.wake.signal(h.io);
    }

    fn cancel(p: *anyopaque, id: api.Id) void {
        const h = self(p);
        h.mutex.lockUncancelable(h.io);
        defer h.mutex.unlock(h.io);
        if (h.active_id == id) h.cancel_flag.store(true, .release);
        if (h.pending) |j| if (j.id == id) h.cancel_flag.store(true, .release);
    }

    fn status(p: *anyopaque, out: *api.Status, _: []u32) void {
        const h = self(p);
        h.mutex.lockUncancelable(h.io);
        defer h.mutex.unlock(h.io);
        const busy: u32 = if (h.active_id != null or h.pending != null) 1 else 0;
        out.* = .{ .running = busy, .waiting = 0 };
    }

    fn memory(_: *anyopaque, reset_peak: bool) ?api.Memory {
        return cache_fit.hostMemory(0, reset_peak);
    }

    fn drain(p: *anyopaque) void {
        const h = self(p);
        h.mutex.lockUncancelable(h.io);
        h.closing = true;
        h.cancel_flag.store(true, .release);
        h.wake.signal(h.io);
        const w = h.worker;
        h.worker = null;
        h.mutex.unlock(h.io);
        if (w) |thread| thread.join();
    }

    fn close(p: *anyopaque) void {
        const h = self(p);
        drain(p);
        h.engine.deinit();
        h.gpa.destroy(h);
    }

    fn run(h: *Host) void {
        while (true) {
            h.mutex.lockUncancelable(h.io);
            while (h.pending == null and !h.closing) {
                h.wake.waitUncancelable(h.io, &h.mutex);
            }
            const job = h.pending orelse {
                h.mutex.unlock(h.io);
                return;
            };
            h.pending = null;
            h.active_id = job.id;
            h.mutex.unlock(h.io);

            h.execute(job);

            h.mutex.lockUncancelable(h.io);
            h.active_id = null;
            h.cancel_flag.store(false, .release);
            h.mutex.unlock(h.io);
        }
    }

    fn execute(h: *Host, job: Job) void {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const r = job.request;
        var song = h.engine.generate(h.gpa, .{
            .caption = r.caption,
            .lyrics = r.lyrics,
            .duration = r.duration,
            .max_duration = r.max_duration,
            .bpm = r.bpm,
            .keyscale = r.keyscale,
            .timesignature = r.timesignature,
            .use_abc = r.use_abc,
            .score = r.score,
            .seed = r.seed,
            .steps = r.steps,
            .sampler = switch (r.sampler) {
                .ab3 => .ab3,
                .euler => .euler,
            },
            .loop_depth = r.loop_depth,
            .streaming = r.streaming,
            .use_drafter = r.use_drafter,
        }, &h.cancel_flag) catch |e| {
            const reason: api.Reason = if (e == error.Cancelled) .cancelled else .failed;
            r.result.reason = reason;
            const ev: api.Event = .{ .finished = .{ .reason = reason, .message = @errorName(e) } };
            job.sink.event(job.sink.ctx, job.id, &ev);
            return;
        };
        defer song.deinit(h.gpa);

        r.pcm.appendSlice(r.alloc, song.pcm) catch {
            r.result.reason = .failed;
            const ev: api.Event = .{ .finished = .{ .reason = .failed, .message = "out of memory" } };
            job.sink.event(job.sink.ctx, job.id, &ev);
            return;
        };
        r.result.samples = song.samples;
        r.result.music_frames = song.music_frames;
        r.result.duration_seconds = song.duration_seconds;
        r.result.lm_seconds = song.lm_seconds;
        r.result.dit_seconds = song.dit_seconds;
        r.result.decoder_seconds = song.decoder_seconds;
        const blen = @min(song.bpm.len, r.result.bpm.len);
        @memcpy(r.result.bpm[0..blen], song.bpm[0..blen]);
        r.result.bpm_len = blen;
        const klen = @min(song.keyscale.len, r.result.keyscale.len);
        @memcpy(r.result.keyscale[0..klen], song.keyscale[0..klen]);
        r.result.keyscale_len = klen;
        r.result.reason = .stop;

        const ev: api.Event = .{ .finished = .{ .reason = .stop } };
        job.sink.event(job.sink.ctx, job.id, &ev);
    }
};

pub fn open(gpa: Allocator, io: std.Io, dir: []const u8, opts: Options) !api.Opened {
    const eng = try ace.pipeline.Engine.open(gpa, io, dir, .{
        .loop_depth = opts.loop_depth,
        .load_drafter = opts.load_drafter,
    });
    errdefer eng.deinit();

    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);
    h.* = .{
        .gpa = gpa,
        .io = io,
        .engine = eng,
        .info_ = .{
            .name = ace.release.model_type,
            .text_generation = false,
            .reasoning = false,
            .thinking_budget = false,
            .lanes = 1,
            .music = .{
                .sample_rate = ace.release.sample_rate,
                .channels = 2,
                .max_duration_s = @intFromFloat(ace.prompt.max_duration_s),
                .default_steps = 15,
                .default_loop_depth = @intCast(opts.loop_depth),
                .has_drafter = eng.drafter != null,
            },
        },
    };
    h.worker = try std.Thread.spawn(.{}, Host.run, .{h});
    return .{
        .engine = .{ .ctx = h, .vtable = &Host.vtable },
        .close = Host.close,
        .ctx = h,
    };
}
