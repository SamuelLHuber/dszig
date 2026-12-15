//! Production-shaped self-improving support-triage service.
//!
//! The model is deterministic so the whole loop runs offline: serve traffic
//! with tracing, evaluate, compile an optimized version, save/load immutable
//! program artifacts, use production feedback as a new labeled example, then
//! re-optimize and roll forward. OTLP spans are captured by an in-memory sink
//! in place of a collector; deployment only swaps that sink for `otel.HttpSink`.
//!
//!     zig build self_improving

const std = @import("std");
const dszig = @import("dszig");
const Allocator = std.mem.Allocator;

var workspace_buffer: [4 * 1024 * 1024]u8 = undefined;
var workspace: dszig.Workspace = .init(&workspace_buffer);

const Triage = dszig.Signature(struct {
    pub const instructions = "Classify a customer support message as billing, account, or technical.";
    pub const Input = struct { text: []const u8 };
    pub const Output = struct { label: []const u8 };
    pub const descriptions = .{ .text = "customer message", .label = "one exact support queue label" };
});

pub const SupportTriage = struct {
    classify: dszig.Predict(Triage) = .{},
    compiled: bool = false,

    pub const Input = Triage.Input;
    pub const Output = Triage.Output;

    pub fn forward(self: *const SupportTriage, ctx: dszig.Context, input: Input) anyerror!Output {
        const prediction = try dszig.call(&self.classify, ctx, input);
        return prediction.fields().*;
    }
};

const TriageLM = struct {
    history: ?*dszig.lm.History = null,

    fn lm(self: *TriageLM) dszig.LM {
        return .{ .ptr = self, .vtable = &.{ .complete = complete } };
    }

    fn complete(ptr: *anyopaque, arena: Allocator, request: dszig.lm.Request) dszig.lm.Error![]const dszig.lm.Completion {
        const self: *TriageLM = @ptrCast(@alignCast(ptr));
        if (request.decision != null) return error.LMFailure;
        if (self.history) |history| try history.record(request);
        const out = try arena.alloc(dszig.lm.Completion, request.options.n);
        const response = try arena.dupe(u8, respond(request.messages));
        for (out) |*completion| completion.* = .{ .text = response };
        return out;
    }

    fn respond(messages: []const dszig.adapter.Message) []const u8 {
        const last = messages[messages.len - 1].content;
        // XML adapter places demonstrations as prior user/assistant turns.
        const has_examples = messages.len > 2;
        var payment_feedback = false;
        for (messages[0 .. messages.len - 1]) |message| {
            if (message.content.contains("payment failed")) payment_feedback = true;
        }
        const label = if (last.contains("invoice missing"))
            "billing"
        else if (last.contains("refund request") and has_examples)
            "billing"
        else if (last.contains("payment failed") and payment_feedback)
            "billing"
        else if (last.contains("password reset"))
            "account"
        else
            "technical";
        return switch (label[0]) {
            'b' => "<label>\nbilling\n</label>",
            'a' => "<label>\naccount\n</label>",
            else => "<label>\ntechnical\n</label>",
        };
    }
};

const CallbackStats = struct {
    module_starts: std.atomic.Value(u32) = .init(0),
    module_ends: std.atomic.Value(u32) = .init(0),
    lm_calls: std.atomic.Value(u32) = .init(0),
    evaluate_starts: std.atomic.Value(u32) = .init(0),
    compile_starts: std.atomic.Value(u32) = .init(0),
    compile_outputs: std.atomic.Value(u32) = .init(0),

    fn callback(self: *CallbackStats) dszig.Callback {
        return .{ .context = self, .on_event = onEvent };
    }

    fn onEvent(ptr: *anyopaque, event: *const dszig.callback.Event) void {
        const self: *CallbackStats = @ptrCast(@alignCast(ptr));
        switch (event.phase) {
            .start => |start| switch (start) {
                .module => _ = self.module_starts.fetchAdd(1, .monotonic),
                .lm => _ = self.lm_calls.fetchAdd(1, .monotonic),
                .evaluate => _ = self.evaluate_starts.fetchAdd(1, .monotonic),
                .compile => _ = self.compile_starts.fetchAdd(1, .monotonic),
                else => {},
            },
            .end => |end| switch (end) {
                .module => _ = self.module_ends.fetchAdd(1, .monotonic),
                .compile => |outcome| switch (outcome) {
                    .output => _ = self.compile_outputs.fetchAdd(1, .monotonic),
                    .failure => {},
                },
                else => {},
            },
        }
    }
};

const MemoryOtlpSink = struct {
    frames: usize = 0,
    bytes: usize = 0,

    fn sink(self: *MemoryOtlpSink) dszig.otel.Sink {
        return .{ .ptr = self, .send = send };
    }

    fn send(ptr: *anyopaque, body: []const u8) anyerror!void {
        const self: *MemoryOtlpSink = @ptrCast(@alignCast(ptr));
        if (body.len == 0) return error.EmptyOtlpFrame;
        self.frames += 1;
        self.bytes += body.len;
    }
};

fn makeExample(arena: Allocator, text: []const u8, label: []const u8) !dszig.Example {
    var record: dszig.value.Record = .empty;
    try record.put(arena, "text", .{ .string = text });
    try record.put(arena, "label", .{ .string = label });
    return .{ .record = record, .input_keys = &.{"text"} };
}

fn metric(_: Allocator, example: *const dszig.Example, prediction: ?*const dszig.optimize.RecordPrediction, _: ?*const dszig.Trace) dszig.value.ParseError!f64 {
    const pred = prediction orelse return 0;
    const got = (pred.get("label") orelse return 0).string;
    return if (std.mem.eql(u8, got, example.record.get("label").?.string)) 1 else 0;
}

fn evaluate(program: *const SupportTriage, ctx: dszig.Context, trainset: []const dszig.Example) !f64 {
    const result = try dszig.optimize.evaluate(SupportTriage, ctx, program, trainset, metric, 10);
    return result.score;
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    dszig.enableLogging();

    const artifact_dir = try std.Io.Dir.cwd().createDirPathOpen(init.io, "zig-out", .{});
    artifact_dir.close(init.io);

    var stdout_buffer: [8192]u8 = undefined;
    var stdout_file = std.Io.File.stdout().writer(init.io, &stdout_buffer);
    var log_stream: dszig.logging.Stream = .{ .target = &stdout_file.interface };
    try log_stream.writeAll("self-improving-service: logging enabled\n");

    var history: dszig.lm.History = .{ .arena = arena };
    var model: TriageLM = .{ .history = &history };
    var stats: CallbackStats = .{};
    var otlp_memory: MemoryOtlpSink = .{};
    var exporter = try dszig.otel.Exporter.init(arena, init.io, otlp_memory.sink(), .{
        .service_name = "dszig-self-improving-example",
        .spans_max = 96,
        .span_bytes_max = 8 * 1024,
        .batch_bytes_max = 128 * 1024,
        .value_bytes_max = 4 * 1024,
    });
    defer exporter.deinit();
    const callbacks = [_]dszig.Callback{ stats.callback(), exporter.callback() };

    const initial_trainset = try arena.alloc(dszig.Example, 2);
    initial_trainset[0] = try makeExample(arena, "invoice missing", "billing");
    initial_trainset[1] = try makeExample(arena, "refund request", "billing");

    var trace: dszig.Trace = .{ .arena = arena };
    const ctx: dszig.Context = .{
        .arena = arena,
        .workspace = &workspace,
        .lm = model.lm(),
        .trace = &trace,
        .callbacks = &callbacks,
    };

    var student: SupportTriage = .{};
    const baseline_score = try evaluate(&student, ctx, initial_trainset);
    try log_stream.print("evaluation: baseline {d:.1}%\n", .{baseline_score});

    var first_optimizer: dszig.BootstrapFewShot = .{
        .metric = metric,
        .max_bootstrapped_demos = 1,
        .max_labeled_demos = 0,
    };
    const first = try first_optimizer.compile(SupportTriage, arena, ctx, .{}, null, initial_trainset);
    const first_score = try evaluate(&first.program, ctx, initial_trainset);
    const first_artifact = try dszig.state.saveAlloc(arena, &first.program);
    try std.Io.Dir.cwd().writeFile(init.io, .{ .sub_path = "zig-out/self_improving_v1.json", .data = first_artifact });
    try log_stream.print("optimization: v1 {d:.1}% saved zig-out/self_improving_v1.json ({d} bytes)\n", .{ first_score, first_artifact.len });

    // Deploy means loading the immutable artifact into a fresh program value.
    var deployed: SupportTriage = .{};
    try dszig.state.load(arena, &deployed, first_artifact, .{});

    var production_trace: dszig.Trace = .{ .arena = arena };
    var production_ctx = ctx;
    production_ctx.trace = &production_trace;
    const production_output = try dszig.call(&deployed, production_ctx, .{ .text = "payment failed" });
    try log_stream.print("serve: payment failed -> {s} (trace steps {d})\n", .{ production_output.fields().label, production_trace.steps.items.len });

    const feedback = try makeExample(arena, "payment failed", "billing");
    const retrainset = try arena.alloc(dszig.Example, 3);
    // Newest reviewed production feedback is eligible as the labeled example.
    retrainset[0] = feedback;
    retrainset[1] = initial_trainset[0];
    retrainset[2] = initial_trainset[1];

    const drifted_score = try evaluate(&deployed, ctx, retrainset);
    var second_optimizer: dszig.BootstrapFewShot = .{
        .metric = metric,
        .max_bootstrapped_demos = 1,
        .max_labeled_demos = 4,
    };
    const second = try second_optimizer.compile(SupportTriage, arena, ctx, deployed, null, retrainset);
    const second_score = try evaluate(&second.program, ctx, retrainset);
    const second_artifact = try dszig.state.saveAlloc(arena, &second.program);
    try std.Io.Dir.cwd().writeFile(init.io, .{ .sub_path = "zig-out/self_improving_v2.json", .data = second_artifact });
    try log_stream.print("re-optimization: v2 {d:.1}% from feedback (v1 drifted to {d:.1}%)\n", .{ second_score, drifted_score });

    var rolled_forward: SupportTriage = .{};
    try dszig.state.load(arena, &rolled_forward, second_artifact, .{});
    var corrected_trace: dszig.Trace = .{ .arena = arena };
    var corrected_ctx = ctx;
    corrected_ctx.trace = &corrected_trace;
    const corrected = try dszig.call(&rolled_forward, corrected_ctx, .{ .text = "payment failed" });
    try log_stream.print("serve: rolled-forward payment failed -> {s}\n", .{corrected.fields().label});

    exporter.flush();
    try log_stream.print(
        "summary: baseline={d:.1} v1={d:.1} drifted={d:.1} v2={d:.1} artifacts={d},{d} callbacks=m{d}/{d},lm{d},eval{d},compile{d}/{d} otlp={d} frames/{d} bytes trace={d} history={d}\n",
        .{
            baseline_score,
            first_score,
            drifted_score,
            second_score,
            first_artifact.len,
            second_artifact.len,
            stats.module_starts.load(.monotonic),
            stats.module_ends.load(.monotonic),
            stats.lm_calls.load(.monotonic),
            stats.evaluate_starts.load(.monotonic),
            stats.compile_starts.load(.monotonic),
            stats.compile_outputs.load(.monotonic),
            otlp_memory.frames,
            otlp_memory.bytes,
            production_trace.steps.items.len + corrected_trace.steps.items.len,
            history.requests.items.len,
        },
    );
    try log_stream.flush();
}
