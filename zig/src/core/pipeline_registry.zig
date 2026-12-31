//! Diffusers pipelines this build admits: model_index.json classes, their subcomponents and their backend status.
const std = @import("std");
const Allocator = std.mem.Allocator;

/// The largest model_index.json any hub repository or checkpoint may carry.
pub const limit: usize = 1 << 20;
/// The diffusers class MOSS-Image serves; no other checkpoint opens as the picture engine.
pub const moss_image_class = "MOSSImagePipeline";
pub const ideogram46_class = "Ideogram46Pipeline";
pub const qwen_image21_class = "QwenImage21Pipeline";
pub const ltx2_class = "LTX2Pipeline";

/// What a pipeline makes, and so what the CLI reports and the backend must serve.
pub const Kind = enum { image, video };

/// One subcomponent directory: any one marker file proves the component is present.
pub const Component = struct {
    name: []const u8,
    markers: []const []const u8,
};

/// A registered model_index.json class: exact name, modality, backend status and required components.
pub const Pipeline = struct {
    class_name: []const u8,
    kind: Kind,
    backend_ready: bool,
    backend_note: []const u8,
    components: []const Component,
};

const config = &[_][]const u8{"config.json"};
const tokenizer_files = &[_][]const u8{ "tokenizer.json", "tokenizer_config.json" };
const scheduler_files = &[_][]const u8{"scheduler_config.json"};

/// Every Diffusers class this build admits by name, and the subcomponents each needs.
pub const pipelines = [_]Pipeline{
    .{
        .class_name = moss_image_class,
        .kind = .image,
        .backend_ready = true,
        .backend_note = "served natively on CUDA",
        .components = &.{
            .{ .name = "transformer", .markers = config },
            .{ .name = "text_encoder", .markers = config },
            .{ .name = "tokenizer", .markers = tokenizer_files },
            .{ .name = "vae", .markers = config },
            .{ .name = "scheduler", .markers = scheduler_files },
        },
    },
    .{
        .class_name = ideogram46_class,
        .kind = .image,
        .backend_ready = true,
        .backend_note = "served natively on CUDA",
        .components = &.{
            .{ .name = "transformer", .markers = config },
            .{ .name = "text_encoder", .markers = config },
            .{ .name = "tokenizer", .markers = tokenizer_files },
            .{ .name = "vae", .markers = config },
            .{ .name = "scheduler", .markers = scheduler_files },
        },
    },
    .{
        .class_name = qwen_image21_class,
        .kind = .image,
        .backend_ready = true,
        .backend_note = "served natively on CUDA",
        .components = &.{
            .{ .name = "transformer", .markers = config },
            .{ .name = "text_encoder", .markers = config },
            .{ .name = "vae", .markers = config },
            .{ .name = "scheduler", .markers = scheduler_files },
        },
    },
    .{ .class_name = "WanPipeline", .kind = .video, .backend_ready = false, .backend_note = "not served by this build yet", .components = &video_components },
    .{ .class_name = "WanImageToVideoPipeline", .kind = .video, .backend_ready = false, .backend_note = "not served by this build yet", .components = &wan_i2v_components },
    .{ .class_name = "LTXPipeline", .kind = .video, .backend_ready = false, .backend_note = "not served by this build yet", .components = &video_components },
    .{ .class_name = ltx2_class, .kind = .video, .backend_ready = true, .backend_note = "served natively on CUDA and Metal", .components = &video_components },
    .{ .class_name = "HunyuanVideoPipeline", .kind = .video, .backend_ready = false, .backend_note = "not served by this build yet", .components = &hunyuan_components },
    .{ .class_name = "CogVideoXPipeline", .kind = .video, .backend_ready = false, .backend_note = "not served by this build yet", .components = &video_components },
};

comptime {
    for (pipelines) |p| if (p.components.len > 64) @compileError(p.class_name ++ " registers more than 64 subcomponents");
}

const video_components = [_]Component{
    .{ .name = "scheduler", .markers = scheduler_files },
    .{ .name = "text_encoder", .markers = config },
    .{ .name = "tokenizer", .markers = tokenizer_files },
    .{ .name = "transformer", .markers = config },
    .{ .name = "vae", .markers = config },
};

const wan_i2v_components = video_components ++ [_]Component{
    .{ .name = "image_encoder", .markers = config },
    .{ .name = "image_processor", .markers = &[_][]const u8{"preprocessor_config.json"} },
};

const hunyuan_components = video_components ++ [_]Component{
    .{ .name = "text_encoder_2", .markers = config },
    .{ .name = "tokenizer_2", .markers = tokenizer_files },
};

/// What a model_index.json admitted: the registered spec and the class it named, both owned by the caller.
pub const Admission = struct { spec: *const Pipeline, class_name: []const u8 };

/// Why admission stopped, each case named so a caller prints the file and the entry it refused.
pub const Error = error{
    OutOfMemory,
    IndexUnreadable,
    IndexTooLarge,
    IndexNotObject,
    IndexMalformed,
    IndexMissingClassName,
    IndexUnknownClassName,
    IndexOutsideRoot,
    ComponentNameUnsafe,
    ComponentNotPair,
    ComponentMissing,
    ComponentNotDirectory,
    ComponentOutsideRoot,
    ComponentFileMissing,
    ComponentFileOutsideRoot,
    RemotePathUnsafe,
};

/// What a directory's model_index.json says, without requiring its subcomponents: for backend dispatch.
pub const Detection = union(enum) {
    none,
    known: *const Pipeline,
    unknown: []const u8,
    broken: []const u8,
};

pub fn find(class_name: []const u8) ?*const Pipeline {
    for (&pipelines) |*p| if (std.mem.eql(u8, p.class_name, class_name)) return p;
    return null;
}

pub fn isMossImage(p: *const Pipeline) bool {
    return std.mem.eql(u8, p.class_name, moss_image_class);
}

pub fn isIdeogram46(p: *const Pipeline) bool {
    return std.mem.eql(u8, p.class_name, ideogram46_class);
}

pub fn isQwenImage21(p: *const Pipeline) bool {
    return std.mem.eql(u8, p.class_name, qwen_image21_class);
}

pub fn isLtx2(p: *const Pipeline) bool {
    return std.mem.eql(u8, p.class_name, ltx2_class);
}

/// True when `dir` holds official Lightricks LTX-2.5 split safetensors without a model_index.json.
pub fn isOfficialLtx2Dir(a: Allocator, io: std.Io, dir: []const u8) bool {
    const te = std.fs.path.join(a, &.{ dir, "text_encoders", "gemma4-12b-with-proj-ltx-2.5-bf16.safetensors" }) catch return false;
    defer a.free(te);
    _ = std.Io.Dir.cwd().statFile(io, te, .{}) catch return false;
    for ([_][]const u8{ "ltx-2.5-22b-distilled-transformer-bf16.safetensors", "ltx-2.5-22b-dev-transformer-bf16.safetensors" }) |name| {
        const dit = std.fs.path.join(a, &.{ dir, "diffusion_models", name }) catch continue;
        defer a.free(dit);
        if (std.Io.Dir.cwd().statFile(io, dit, .{})) |_| return true else |_| {}
    }
    return false;
}

/// The registered class `dir`'s model_index.json names, its unknown class, or a broken index; `.none` without one.
pub fn detect(a: Allocator, io: std.Io, dir: []const u8) Detection {
    var problem: []const u8 = "";
    const text = readIndex(a, io, dir, &problem) catch |e| {
        if (e == error.OutOfMemory) return .{ .broken = "out of memory reading model_index.json" };
        return .{ .broken = if (problem.len > 0) problem else "model_index.json cannot be read" };
    };
    const bytes = text orelse return if (isOfficialLtx2Dir(a, io, dir)) .{ .known = find(ltx2_class).? } else .none;
    defer a.free(bytes);
    var parsed = std.json.parseFromSlice(std.json.Value, a, bytes, .{}) catch |e| {
        return .{ .broken = brokenMessage(a, "model_index.json is not valid JSON ({s}); refusing", .{@errorName(e)}) catch "out of memory reading model_index.json" };
    };
    defer parsed.deinit();
    if (parsed.value != .object) return .{ .broken = brokenMessage(a, "model_index.json must be a JSON object; refusing", .{}) catch "out of memory reading model_index.json" };
    const found = parsed.value.object.get("_class_name") orelse
        return .{ .broken = brokenMessage(a, "model_index.json has no _class_name; refusing", .{}) catch "out of memory reading model_index.json" };
    if (found != .string or found.string.len == 0)
        return .{ .broken = brokenMessage(a, "model_index.json's _class_name is not a string; refusing", .{}) catch "out of memory reading model_index.json" };
    if (find(found.string)) |p| return .{ .known = p };
    const name = a.dupe(u8, found.string) catch return .{ .broken = "out of memory reading model_index.json" };
    return .{ .unknown = name };
}

/// Whether `dir` is the MOSS-Image checkpoint: the registry's own recognition, unchanged.
pub fn recognizeMoss(gpa: Allocator, io: std.Io, dir: []const u8) bool {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    return switch (detect(arena_state.allocator(), io, dir)) {
        .known => |p| isMossImage(p),
        else => false,
    };
}

/// Admits `dir` when it holds a model_index.json: null when it holds none, else its class and validated tree.
pub fn admitDir(a: Allocator, io: std.Io, dir: []const u8, problem: *[]const u8) Error!?Admission {
    const text = (try readIndex(a, io, dir, problem)) orelse return null;
    defer a.free(text);
    const admitted = try admitText(a, text, problem);
    errdefer a.free(admitted.class_name);
    try checkTree(a, io, dir, admitted.spec, problem);
    return admitted;
}

/// Admits a model_index.json's bytes and the hub file list `paths` that downloads would bring.
pub fn admitRemote(a: Allocator, text: []const u8, paths: []const []const u8, problem: *[]const u8) Error!Admission {
    for (paths) |path| if (!remotePathOk(path)) {
        const shown = try shownName(a, path);
        defer a.free(shown);
        problem.* = try brokenMessage(a, "the hub tree names an unsafe path \"{s}\"; refusing", .{shown});
        return error.RemotePathUnsafe;
    };
    const admitted = try admitText(a, text, problem);
    errdefer a.free(admitted.class_name);
    for (admitted.spec.components) |c| {
        const prefix = try std.fmt.allocPrint(a, "{s}/", .{c.name});
        defer a.free(prefix);
        var present = false;
        for (paths) |path| if (std.mem.startsWith(u8, path, prefix)) {
            present = true;
            break;
        };
        if (!present) return remoteMissing(a, problem, admitted.spec, c);
        var found = false;
        for (c.markers) |marker| {
            const want = try std.fmt.allocPrint(a, "{s}/{s}", .{ c.name, marker });
            defer a.free(want);
            for (paths) |path| if (std.mem.eql(u8, path, want)) {
                found = true;
                break;
            };
            if (found) break;
        }
        if (!found) return remoteFileMissing(a, problem, admitted.spec, c);
    }
    return admitted;
}

/// Parses a model_index.json strictly and checks each required subcomponent entry.
pub fn admitText(a: Allocator, text: []const u8, problem: *[]const u8) Error!Admission {
    if (text.len > limit) {
        problem.* = try brokenMessage(a, "model_index.json is over the {d}-byte limit; refusing", .{limit});
        return error.IndexTooLarge;
    }
    var parsed = std.json.parseFromSlice(std.json.Value, a, text, .{}) catch |e| {
        problem.* = try brokenMessage(a, "model_index.json is not valid JSON ({s}); refusing", .{@errorName(e)});
        return error.IndexMalformed;
    };
    defer parsed.deinit();
    if (parsed.value != .object) {
        problem.* = try brokenMessage(a, "model_index.json must be a JSON object; refusing", .{});
        return error.IndexNotObject;
    }
    const object = parsed.value.object;
    const class_value = object.get("_class_name") orelse {
        problem.* = try brokenMessage(a, "model_index.json has no _class_name; refusing", .{});
        return error.IndexMissingClassName;
    };
    if (class_value != .string or class_value.string.len == 0) {
        problem.* = try brokenMessage(a, "model_index.json's _class_name is not a string; refusing", .{});
        return error.IndexMissingClassName;
    }
    const spec = find(class_value.string) orelse {
        const shown = try shownName(a, class_value.string);
        defer a.free(shown);
        problem.* = try brokenMessage(a, "model_index.json names _class_name \"{s}\", which is not a registered Diffusers pipeline; refusing", .{shown});
        return error.IndexUnknownClassName;
    };
    var seen: u64 = 0;
    for (object.keys(), object.values()) |key, value| {
        if (key.len > 0 and key[0] == '_') continue; // _class_name, _diffusers_version, _name_or_path
        if (!safeName(key)) {
            const shown = try shownName(a, key);
            defer a.free(shown);
            problem.* = try brokenMessage(a, "model_index.json entry \"{s}\" is not a safe single directory name; refusing", .{shown});
            return error.ComponentNameUnsafe;
        }
        const required = componentIndex(spec, key);
        if (value == .null) {
            if (required) |i| {
                seen |= @as(u64, 1) << @intCast(i);
                problem.* = try brokenMessage(a, "model_index.json marks \"{s}\" as null, and {s} needs it; refusing", .{ key, spec.class_name });
                return error.ComponentMissing;
            }
            continue;
        }
        if (value == .array) {
            if (required != null) {
                if (!componentPair(value)) {
                    problem.* = try brokenMessage(a, "model_index.json's \"{s}\" entry for {s} is not a [library, class] pair; refusing", .{ key, spec.class_name });
                    return error.ComponentNotPair;
                }
            } else if (!optionalPair(value)) {
                problem.* = try brokenMessage(a, "model_index.json's \"{s}\" entry is not null, [null, null] or a [library, class] pair; refusing", .{key});
                return error.ComponentNotPair;
            }
        } else if (required != null or !scalar(value)) {
            const why = if (required != null) "a required subcomponent" else "not a scalar config value";
            problem.* = try brokenMessage(a, "model_index.json's \"{s}\" entry is {s}; refusing", .{ key, why });
            return error.ComponentNotPair;
        }
        if (required) |i| seen |= @as(u64, 1) << @intCast(i);
    }
    for (spec.components, 0..) |c, i| if (seen & (@as(u64, 1) << @intCast(i)) == 0) {
        problem.* = try brokenMessage(a, "model_index.json has no \"{s}\" entry for {s}; refusing", .{ c.name, spec.class_name });
        return error.ComponentMissing;
    };
    const name = try a.dupe(u8, class_value.string);
    return .{ .spec = spec, .class_name = name };
}

/// A registered class the backend cannot serve yet: a named refusal, never a text-model attempt.
pub fn notServed(a: Allocator, spec: *const Pipeline) ![]const u8 {
    return try std.fmt.allocPrint(a, "{s} is a Diffusers {s} pipeline, and {s}: it never opens as a text model", .{ spec.class_name, @tagName(spec.kind), spec.backend_note });
}

/// A class no entry registers: a named refusal that says the model_index.json decided.
pub fn unknownClass(a: Allocator, class_name: []const u8) ![]const u8 {
    const shown = try shownName(a, class_name);
    defer a.free(shown);
    return try std.fmt.allocPrint(a, "model_index.json names _class_name \"{s}\", and no Diffusers pipeline in this build registers it: refusing to open it as a text model", .{shown});
}

/// The first token-engine flag a non-LLM Diffusers pipeline cannot honour, through `pipelineFlagRefusal`.
pub fn firstTextFlag(o: anytype) ?[]const u8 {
    if (o.drafter != null) return "--drafter";
    if (o.mtp_drafts != null or o.mtp_confidence != null) return "--mtp-drafts";
    if (o.prompt_cache_gib != null and o.prompt_cache_gib.? != 0) return "--prompt-cache-gib";
    if (o.prompt_cache_over_cap) return "--prompt-cache-over-cap";
    if (o.keep != null and o.keep.? != 0) return "--checkpoint-slots";
    if (o.spill != .off) return "--spill-gib";
    if (o.learn != null) return "--learn";
    if (o.learn_conversations) return "--learn-conversations";
    if (o.slide) return "--slide";
    if (o.recall) return "--recall";
    if (o.vision != null) return "--vision";
    if (o.tp != 1 or o.rank != 0) return "--tp";
    if (o.record != null) return "--record";
    if (o.kv8) return "--kv-cache";
    if (o.prompt_int8) return "--prompt-precision";
    if (o.context != null) return "--context";
    if (o.max_frames != null) return "--max-frames";
    if (o.cfg_enabled or o.cfg_batched) return "--cfg";
    if (o.lanes_fixed and o.lanes != 1) return "--parallel";
    if (o.segments != null and o.segments.? != 1) return "--segments";
    if (o.device != null and o.device.? != 0) return "--device";
    if (o.policy.len != 0) return "--policy";
    if (o.speed_up != null) return "--speed-up";
    if (o.decode_share != null) return "--decode-share";
    if (o.loops != null) return "--loops";
    if (o.precision != null) return "--precision";
    if (o.rope_yarn != null) return "--rope-yarn";
    return null;
}

/// A registered video or image pipeline refused a text-engine flag by name, or null for a bare open.
pub fn pipelineFlagRefusal(a: Allocator, spec: *const Pipeline, o: anytype) !?[]const u8 {
    const flag = firstTextFlag(o) orelse return null;
    return try std.fmt.allocPrint(a, "{s} is a Diffusers {s} pipeline with no token engine: serve it without {s}", .{ spec.class_name, @tagName(spec.kind), flag });
}

/// One refused flag: whether `o` asks for it, and the sentence that names what a picture engine cannot do with it.
const Refusal = struct { asked: bool, why: []const u8 };

/// Every text-engine option a MOSS-Image host refuses by name, or null when `o` only asks for a picture engine.
pub fn mossImageRefusal(o: anytype) ?[]const u8 {
    const refusals = [_]Refusal{
        .{ .asked = o.drafter != null, .why = "--drafter loads a separate draft model, and MOSS-Image drafts no tokens: serve it without --drafter" },
        .{ .asked = o.mtp_drafts != null or o.mtp_confidence != null, .why = "--mtp-drafts and --mtp-confidence tune a token family's MTP head, and MOSS-Image has none: serve it without them" },
        .{ .asked = o.prompt_cache_gib != null and o.prompt_cache_gib.? != 0, .why = "--prompt-cache-gib keeps prompt states between token requests, and MOSS-Image keeps none: serve it with --prompt-cache-gib 0 or without it" },
        .{ .asked = o.prompt_cache_over_cap, .why = "--prompt-cache-over-cap lifts a Mac's cache cap, and MOSS-Image keeps no prompt cache: serve it without --prompt-cache-over-cap" },
        .{ .asked = o.keep != null and o.keep.? != 0, .why = "--checkpoint-slots keeps prompt states between token requests, and MOSS-Image keeps none: serve it with --checkpoint-slots 0 or without it" },
        .{ .asked = o.spill != .off, .why = "--spill-gib writes evicted prompt states to disk, and MOSS-Image keeps no prompt states: serve it without --spill-gib" },
        .{ .asked = o.learn != null, .why = "--learn keeps shared prompt prefixes across sessions, and MOSS-Image has none: serve it without --learn, --learn-dir or --learn-gib" },
        .{ .asked = o.learn_conversations, .why = "--learn-conversations writes conversation states to disk, and MOSS-Image reads no conversations: serve it without --learn-conversations" },
        .{ .asked = o.slide, .why = "--slide learns into the served weights live, and this host loads MOSS-Image read-only: serve it without --slide" },
        .{ .asked = o.recall, .why = "--recall drafts from a record of token rows, and MOSS-Image drafts no tokens: serve it without --recall, --recall-dir or --recall-gib" },
        .{ .asked = o.vision != null, .why = "--vision loads a checkpoint's image tower, and MOSS-Image generates pictures and reads none of a request's: serve it without --vision" },
        .{ .asked = o.tp != 1 or o.rank != 0, .why = "--tp runs a token family over several ranks, and MOSS-Image's encoder, transformer and decoder load on one CUDA device: serve it without --tp" },
        .{ .asked = o.record != null, .why = "--record writes a token family's committed rows, and MOSS-Image commits no tokens: serve it without --record" },
        .{ .asked = o.kv8, .why = "--kv-cache fp8 keeps a token family's attention caches in fp8, and MOSS-Image keeps none: serve it without --kv-cache" },
        .{ .asked = o.prompt_int8, .why = "--prompt-precision int8 sets a token family's prompt matmul precision, and MOSS-Image's recipe is bf16: serve it without --prompt-precision" },
        .{ .asked = o.context != null, .why = "--context sizes a token family's window, and MOSS-Image takes a prompt's tokens from the request: serve it without --context" },
        .{ .asked = o.max_frames != null, .why = "--max-frames sizes a speech reply, and MOSS-Image serves pictures: serve it without --max-frames" },
        .{ .asked = o.cfg_enabled or o.cfg_batched, .why = "--cfg and --cfg-batched run a speech engine's guidance, and MOSS-Image's guidance is the request's --guidance: serve it without them" },
        .{ .asked = o.lanes_fixed and o.lanes != 1, .why = "--parallel sizes a token family's streams, and this host serves one picture at a time: serve it without --parallel" },
        .{ .asked = o.segments != null and o.segments.? != 1, .why = "--segments splits a token prompt into chunks, and MOSS-Image encodes a prompt whole: serve it with --segments 1" },
        .{ .asked = o.device != null and o.device.? != 0, .why = "--device: MOSS-Image's prompt encoder and image decoder load on CUDA device 0; serve it without --device or with 0" },
        .{ .asked = o.policy.len != 0, .why = "--policy runs a token engine's policy, and MOSS-Image serves one pipeline: serve it without --policy" },
        .{ .asked = o.speed_up != null, .why = "--speed-up links two Macs, and MOSS-Image serves on one CUDA device: serve it without --speed-up" },
        .{ .asked = o.decode_share != null, .why = "--decode-share splits a fill step between live token decoders, and MOSS-Image has none: serve it without --decode-share" },
        .{ .asked = o.loops != null, .why = "--loops sets a looped token model's recurrent passes, and MOSS-Image's transformer is fixed: serve it without --loops" },
        .{ .asked = o.precision != null, .why = "--precision picks a quantized token model's math, and MOSS-Image runs the checkpoint's bf16: serve it without --precision" },
        .{ .asked = o.rope_yarn != null, .why = "--rope-yarn stretches a token family's rope, and MOSS-Image's rotary is the checkpoint's: serve it without --rope-yarn" },
    };
    for (refusals) |r| if (r.asked) return r.why;
    return null;
}

fn readIndex(a: Allocator, io: std.Io, dir: []const u8, problem: *[]const u8) Error!?[]u8 {
    const path = try std.fs.path.join(a, &.{ dir, "model_index.json" });
    defer a.free(path);
    _ = std.Io.Dir.cwd().statFile(io, path, .{ .follow_symlinks = false }) catch |e| switch (e) {
        error.FileNotFound => return null,
        else => {
            problem.* = try brokenMessage(a, "model_index.json cannot be read ({s}); refusing", .{@errorName(e)});
            return error.IndexUnreadable;
        },
    };
    const real = std.Io.Dir.cwd().realPathFileAlloc(io, path, a) catch |e| switch (e) {
        error.FileNotFound => {
            problem.* = try brokenMessage(a, "model_index.json is a broken link; refusing", .{});
            return error.IndexUnreadable;
        },
        else => {
            problem.* = try brokenMessage(a, "model_index.json cannot be read ({s}); refusing", .{@errorName(e)});
            return error.IndexUnreadable;
        },
    };
    defer a.free(real);
    const root = std.Io.Dir.cwd().realPathFileAlloc(io, dir, a) catch |e| {
        problem.* = try brokenMessage(a, "the checkpoint folder cannot be resolved ({s}); refusing", .{@errorName(e)});
        return error.IndexUnreadable;
    };
    defer a.free(root);
    const blobs = try snapshotBlobs(a, io, root);
    defer if (blobs) |b| a.free(b);
    if (!targetAllowed(root, blobs, real)) {
        problem.* = try brokenMessage(a, "model_index.json resolves outside the checkpoint and its blobs; refusing", .{});
        return error.IndexOutsideRoot;
    }
    return std.Io.Dir.cwd().readFileAlloc(io, real, a, .limited(limit)) catch |e| switch (e) {
        error.FileNotFound => null,
        error.StreamTooLong => {
            problem.* = try brokenMessage(a, "model_index.json is over the {d}-byte limit; refusing", .{limit});
            return error.IndexTooLarge;
        },
        else => {
            problem.* = try brokenMessage(a, "model_index.json cannot be read ({s}); refusing", .{@errorName(e)});
            return error.IndexUnreadable;
        },
    };
}

fn checkTree(a: Allocator, io: std.Io, dir: []const u8, spec: *const Pipeline, problem: *[]const u8) Error!void {
    const root = std.Io.Dir.cwd().realPathFileAlloc(io, dir, a) catch |e| {
        problem.* = try brokenMessage(a, "{s}: the checkpoint folder cannot be resolved ({s}); refusing", .{ spec.class_name, @errorName(e) });
        return error.ComponentMissing;
    };
    defer a.free(root);
    const blobs = try snapshotBlobs(a, io, root);
    defer if (blobs) |b| a.free(b);
    for (spec.components) |c| {
        const component = try std.fs.path.join(a, &.{ dir, c.name });
        defer a.free(component);
        const stat = std.Io.Dir.cwd().statFile(io, component, .{ .follow_symlinks = false }) catch |e| switch (e) {
            error.FileNotFound => return treeMissing(a, problem, spec, c, dir),
            else => {
                problem.* = try brokenMessage(a, "{s} needs the checkpoint's {s}/ folder, and it cannot be read ({s}); refusing", .{ spec.class_name, c.name, @errorName(e) });
                return error.ComponentMissing;
            },
        };
        if (stat.kind != .directory and stat.kind != .sym_link) {
            problem.* = try brokenMessage(a, "{s} needs the checkpoint's {s}/ folder, and {s} is not a folder; refusing", .{ spec.class_name, c.name, c.name });
            return error.ComponentNotDirectory;
        }
        const real = std.Io.Dir.cwd().realPathFileAlloc(io, component, a) catch |e| {
            problem.* = try brokenMessage(a, "{s} needs the checkpoint's {s}/ folder, and it cannot be resolved ({s}); refusing", .{ spec.class_name, c.name, @errorName(e) });
            return error.ComponentMissing;
        };
        defer a.free(real);
        if (std.mem.eql(u8, real, root) or !pathWithin(root, real)) {
            problem.* = try brokenMessage(a, "{s}'s {s}/ folder resolves outside the checkpoint; refusing", .{ spec.class_name, c.name });
            return error.ComponentOutsideRoot;
        }
        const resolved = std.Io.Dir.cwd().statFile(io, component, .{}) catch |e| {
            problem.* = try brokenMessage(a, "{s} needs the checkpoint's {s}/ folder, and it cannot be read ({s}); refusing", .{ spec.class_name, c.name, @errorName(e) });
            return error.ComponentMissing;
        };
        if (resolved.kind != .directory) {
            problem.* = try brokenMessage(a, "{s} needs the checkpoint's {s}/ folder, and it resolves to a file; refusing", .{ spec.class_name, c.name });
            return error.ComponentNotDirectory;
        }
        var found = false;
        for (c.markers) |marker| {
            const path = try std.fs.path.join(a, &.{ component, marker });
            defer a.free(path);
            const file = std.Io.Dir.cwd().statFile(io, path, .{}) catch continue;
            if (file.kind != .file and file.kind != .sym_link) continue;
            const file_real = std.Io.Dir.cwd().realPathFileAlloc(io, path, a) catch continue;
            defer a.free(file_real);
            if (!targetAllowed(root, blobs, file_real)) {
                problem.* = try brokenMessage(a, "{s}'s {s}/{s} resolves outside the checkpoint and its blobs; refusing", .{ spec.class_name, c.name, marker });
                return error.ComponentFileOutsideRoot;
            }
            found = true;
            break;
        }
        if (!found) return fileMissing(a, problem, spec, c, c.markers);
    }
}

/// The canonical sibling `blobs/` of a genuine HF snapshot `<repo>/snapshots/<rev>`, or null.
fn snapshotBlobs(a: Allocator, io: std.Io, root: []const u8) Error!?[:0]u8 {
    const parent = std.fs.path.dirname(root) orelse return null;
    if (!std.mem.eql(u8, std.fs.path.basename(parent), "snapshots")) return null;
    const repo = std.fs.path.dirname(parent) orelse return null;
    const blobs = try std.fs.path.join(a, &.{ repo, "blobs" });
    defer a.free(blobs);
    const stat = std.Io.Dir.cwd().statFile(io, blobs, .{ .follow_symlinks = false }) catch return null;
    if (stat.kind != .directory) return null; // a symlinked blobs/ is never a snapshot's own store
    const real = std.Io.Dir.cwd().realPathFileAlloc(io, blobs, a) catch return null;
    if (!pathWithin(repo, real)) {
        a.free(real);
        return null;
    }
    return real;
}

/// Whether canonical `path` is `root` or below it; both arguments must already be canonical.
pub fn pathWithin(root: []const u8, path: []const u8) bool {
    if (std.mem.eql(u8, root, path)) return true;
    if (path.len <= root.len) return false;
    if (!std.mem.eql(u8, path[0..root.len], root)) return false;
    return std.fs.path.isSep(root[root.len - 1]) or std.fs.path.isSep(path[root.len]);
}

/// Whether a canonical file target stays in the checkpoint or, for a real HF snapshot, its sibling blobs.
pub fn targetAllowed(root: []const u8, blobs: ?[]const u8, target: []const u8) bool {
    if (pathWithin(root, target)) return true;
    if (blobs) |b| return pathWithin(b, target);
    return false;
}

/// A hub file path that a snapshot may hold: relative, ASCII-printable, and no traversal or reserved segment.
pub fn remotePathOk(path: []const u8) bool {
    if (path.len == 0 or path[0] == '/') return false;
    for (path) |ch| if (ch < 0x20 or ch >= 0x7f or ch == '\\' or ch == ':' or ch == 0) return false;
    var it = std.mem.splitScalar(u8, path, '/');
    while (it.next()) |c| {
        if (c.len == 0 or c[c.len - 1] == '.' or c[c.len - 1] == ' ') return false;
        if (std.mem.eql(u8, c, ".") or std.mem.eql(u8, c, "..")) return false;
    }
    return true;
}

fn remoteMissing(a: Allocator, problem: *[]const u8, spec: *const Pipeline, c: Component) Error {
    problem.* = try std.fmt.allocPrint(a, "{s} needs a {s}/ folder, and the hub tree has none; refusing", .{ spec.class_name, c.name });
    return error.ComponentMissing;
}

fn treeMissing(a: Allocator, problem: *[]const u8, spec: *const Pipeline, c: Component, dir: []const u8) Error {
    problem.* = try std.fmt.allocPrint(a, "{s} needs the checkpoint's {s}/ folder, and {s} has none; refusing", .{ spec.class_name, c.name, dir });
    return error.ComponentMissing;
}

fn remoteFileMissing(a: Allocator, problem: *[]const u8, spec: *const Pipeline, c: Component) Error {
    problem.* = try std.fmt.allocPrint(a, "{s}'s {s}/ has none of {s}; refusing", .{ spec.class_name, c.name, c.markers[0] });
    return error.ComponentFileMissing;
}

fn fileMissing(a: Allocator, problem: *[]const u8, spec: *const Pipeline, c: Component, markers: []const []const u8) Error {
    problem.* = try std.fmt.allocPrint(a, "{s}'s {s}/ has none of {s}; refusing", .{ spec.class_name, c.name, markers[0] });
    return error.ComponentFileMissing;
}

fn brokenMessage(a: Allocator, comptime format: []const u8, args: anytype) Error![]const u8 {
    return try std.fmt.allocPrint(a, format, args);
}

const helpers = @import("pipeline_registry_helpers.zig");
const shownName = helpers.shownName;
const safeName = helpers.safeName;
const componentPair = helpers.componentPair;
const optionalPair = helpers.optionalPair;
const scalar = helpers.scalar;

fn componentIndex(spec: *const Pipeline, name: []const u8) ?usize {
    for (spec.components, 0..) |c, i| if (std.mem.eql(u8, c.name, name)) return i;
    return null;
}

test {
    _ = @import("pipeline_registry_test.zig");
}
