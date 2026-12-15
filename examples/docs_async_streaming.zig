//! Offline executable counterpart of DSPy's async and streaming tutorials.
//!
//! Python coroutines/async generators map to explicit Zig std.Io concurrency
//! and pull-based typed event streams. The implementation is deterministic so
//! CI verifies behavior without a provider.
//!
//!     zig build docs_async_streaming

const std = @import("std");
const dszig = @import("dszig");
const Allocator = std.mem.Allocator;

const QA = dszig.Signature(struct {
    pub const Input = struct { question: []const u8 };
    pub const Output = struct { answer: []const u8 };
});

const Simplify = dszig.Signature(struct {
    pub const Input = struct { answer: []const u8 };
    pub const Output = struct { simplified_answer: []const u8 };
});

const Program = struct {
    qa: dszig.Predict(QA) = .{},
    compiled: bool = false,

    pub const Input = QA.Input;
    pub const Output = QA.Output;

    pub fn forward(self: *const Program, ctx: dszig.Context, input: Input) anyerror!Output {
        const prediction = try dszig.call(&self.qa, ctx, input);
        return prediction.fields().*;
    }
};

const ChainProgram = struct {
    first: dszig.Predict(QA) = .{},
    second: dszig.Predict(Simplify) = .{},
    compiled: bool = false,

    pub const Input = QA.Input;
    pub const Output = Simplify.Output;

    pub fn forward(self: *const ChainProgram, ctx: dszig.Context, input: Input) anyerror!Output {
        const answer = try dszig.call(&self.first, ctx, input);
        const simplified = try dszig.call(&self.second, ctx, .{ .answer = answer.fields().answer });
        return simplified.fields().*;
    }
};

const rules = [_]dszig.lm.KeywordLM.Rule{
    .{ .scope = .any, .needle = "<simplified_answer>", .response = "<simplified_answer>\nBecause it was hungry.\n</simplified_answer>" },
    .{ .scope = .any, .needle = "<answer>", .response = "<answer>\nTo get to the other side of the kitchen.\n</answer>" },
};

const AnswerScore = dszig.Signature(struct {
    pub const Input = struct { question: []const u8, candidate_answer: []const u8 };
    pub const Output = struct { answer: []const u8, score: []const u8 };
});

const DuplicateProgram = struct {
    predict1: dszig.Predict(QA) = .{},
    predict2: dszig.Predict(AnswerScore) = .{},
    compiled: bool = false,

    pub const Input = QA.Input;
    pub const Output = AnswerScore.Output;

    pub fn forward(self: *const DuplicateProgram, ctx: dszig.Context, input: Input) anyerror!Output {
        const answer = try dszig.call(&self.predict1, ctx, input);
        const scored = try dszig.call(&self.predict2, ctx, .{ .question = input.question, .candidate_answer = answer.fields().answer });
        return scored.fields().*;
    }
};

const dup_first_chunks = [_][]const u8{ "<ans", "wer>To get", " to the other side", " of the recipe!</ans", "wer>" };
const dup_first_full = "<answer>To get to the other side of the recipe!</answer>";
const dup_second_chunks = [_][]const u8{ "<ans", "wer>I'm ready", " to assist you!</ans", "wer><score>N/A</score>" };
const dup_second_full = "<answer>I'm ready to assist you!</answer><score>N/A</score>";

const DuplicateStreamModel = struct {
    fn responseFor(request: dszig.lm.Request) struct { chunks: []const []const u8, full: []const u8 } {
        if (requestHasText(request, "<score>")) return .{ .chunks = &dup_second_chunks, .full = dup_second_full };
        return .{ .chunks = &dup_first_chunks, .full = dup_first_full };
    }

    fn complete(ptr: *anyopaque, arena: Allocator, request: dszig.lm.Request) dszig.lm.Error![]const dszig.lm.Completion {
        _ = ptr;
        const response = responseFor(request);
        const completions = try arena.alloc(dszig.lm.Completion, 1);
        completions[0] = .{ .text = response.full };
        return completions;
    }

    fn completeStream(ptr: *anyopaque, arena: Allocator, request: dszig.lm.Request, sink: dszig.lm.OpenAI.StreamSink) dszig.lm.Error!dszig.lm.Completion {
        _ = ptr;
        _ = arena;
        const response = responseFor(request);
        if (sink.on_event(sink.context, .{ .start = .{ .id = "docs-dup-stream", .model = "mock/docs-dup-stream", .adaptations = &.{} } }) == .stop) return error.LMFailure;
        for (response.chunks) |chunk| {
            if (sink.on_event(sink.context, .{ .delta = .{ .part_index = "0", .data = .{ .text = .{ .text = chunk } } } }) == .stop) return error.LMFailure;
        }
        if (sink.on_event(sink.context, .{ .end = .{ .finish_reason = .stop, .usage = null, .provider_data = null } }) == .stop) return error.LMFailure;
        return .{ .text = response.full };
    }

    fn handle(self: *DuplicateStreamModel) dszig.lm.LM {
        return .{ .ptr = self, .vtable = &.{ .complete = complete, .complete_stream = completeStream } };
    }
};

fn fetchUserInfo(ctx: dszig.Context, args: *const dszig.value.Record) dszig.react.ToolError!dszig.Value {
    const user_name = args.get("user_name") orelse return error.InvalidArguments;
    if (user_name != .string) return error.InvalidArguments;
    var object: dszig.value.Record = .empty;
    try object.put(ctx.arena, "name", user_name);
    try object.put(ctx.arena, "birthday", .{ .string = "2009-05-16" });
    return .{ .object = object };
}

fn getSportsNews(_: dszig.Context, args: *const dszig.value.Record) dszig.react.ToolError!dszig.Value {
    const year = args.get("year") orelse return error.InvalidArguments;
    if (year != .integer) return error.InvalidArguments;
    if (year.integer == 2009) return .{ .string = "Usane Bolt broke the world record in the 100m race." };
    return .null;
}

const fetch_user_tool: dszig.Tool = .{
    .name = "fetch_user_info",
    .desc = "Get user information like name and birthday.",
    .args = &.{dszig.react.Arg.typed("user_name", []const u8)},
    .func = fetchUserInfo,
};
const sports_news_tool: dszig.Tool = .{
    .name = "get_sports_news",
    .desc = "Get sports news for a given year.",
    .args = &.{dszig.react.Arg.typed("year", i64)},
    .func = getSportsNews,
};

const react_first_chunks = [_][]const u8{
    "<next_th",                                                                            "ought>I need Adam's ", "birth year.</next_thought><tool_calls>",
    "{\"tool_calls\":[{\"name\":\"fetch_user_info\",\"args\":{\"user_name\":\"Adam\"}}]}", "</tool_calls>",
};
const react_second_chunks = [_][]const u8{
    "<next_th",                                                                   "ought>Now I need ", "2009 sports news.</next_thought><tool_calls>",
    "{\"tool_calls\":[{\"name\":\"get_sports_news\",\"args\":{\"year\":2009}}]}", "</tool_calls>",
};
const react_third_chunks = [_][]const u8{
    "<next_th",                                                                                                               "ought>I can answer ", "with the 2009 sports news.</next_thought><tool_calls>",
    "{\"tool_calls\":[{\"name\":\"submit\",\"args\":{\"answer\":\"Usane Bolt broke the world record in the 100m race.\"}}]}", "</tool_calls>",
};
const react_first_full = "<next_thought>I need Adam's birth year.</next_thought><tool_calls>{\"tool_calls\":[{\"name\":\"fetch_user_info\",\"args\":{\"user_name\":\"Adam\"}}]}</tool_calls>";
const react_second_full = "<next_thought>Now I need 2009 sports news.</next_thought><tool_calls>{\"tool_calls\":[{\"name\":\"get_sports_news\",\"args\":{\"year\":2009}}]}</tool_calls>";
const react_third_full = "<next_thought>I can answer with the 2009 sports news.</next_thought><tool_calls>{\"tool_calls\":[{\"name\":\"submit\",\"args\":{\"answer\":\"Usane Bolt broke the world record in the 100m race.\"}}]}</tool_calls>";

const ReActStreamModel = struct {
    index: usize = 0,

    fn response(self: *ReActStreamModel) struct { chunks: []const []const u8, full: []const u8 } {
        return switch (self.index) {
            0 => .{ .chunks = &react_first_chunks, .full = react_first_full },
            1 => .{ .chunks = &react_second_chunks, .full = react_second_full },
            else => .{ .chunks = &react_third_chunks, .full = react_third_full },
        };
    }

    fn complete(ptr: *anyopaque, arena: Allocator, request: dszig.lm.Request) dszig.lm.Error![]const dszig.lm.Completion {
        _ = request;
        const self: *ReActStreamModel = @ptrCast(@alignCast(ptr));
        const current = self.response();
        self.index += 1;
        const completions = try arena.alloc(dszig.lm.Completion, 1);
        completions[0] = .{ .text = current.full };
        return completions;
    }

    fn completeStream(ptr: *anyopaque, arena: Allocator, request: dszig.lm.Request, sink: dszig.lm.OpenAI.StreamSink) dszig.lm.Error!dszig.lm.Completion {
        _ = arena;
        _ = request;
        const self: *ReActStreamModel = @ptrCast(@alignCast(ptr));
        const current = self.response();
        self.index += 1;
        if (sink.on_event(sink.context, .{ .start = .{ .id = "docs-react-stream", .model = "mock/docs-react-stream", .adaptations = &.{} } }) == .stop) return error.LMFailure;
        for (current.chunks) |chunk| {
            if (sink.on_event(sink.context, .{ .delta = .{ .part_index = "0", .data = .{ .text = .{ .text = chunk } } } }) == .stop) return error.LMFailure;
        }
        if (sink.on_event(sink.context, .{ .end = .{ .finish_reason = .stop, .usage = null, .provider_data = null } }) == .stop) return error.LMFailure;
        return .{ .text = current.full };
    }

    fn handle(self: *ReActStreamModel) dszig.lm.LM {
        return .{ .ptr = self, .vtable = &.{ .complete = complete, .complete_stream = completeStream } };
    }
};

const MultiProgram = struct {
    predict1: dszig.Predict(QA) = .{},
    predict2: dszig.Predict(Simplify) = .{},
    compiled: bool = false,

    pub const Input = QA.Input;
    pub const Output = Simplify.Output;

    pub fn forward(self: *const MultiProgram, ctx: dszig.Context, input: Input) anyerror!Output {
        const answer = try dszig.call(&self.predict1, ctx, input);
        const simplified = try dszig.call(&self.predict2, ctx, .{ .answer = answer.fields().answer });
        return simplified.fields().*;
    }
};

fn requestHasText(request: dszig.lm.Request, needle: []const u8) bool {
    for (request.messages) |message| {
        switch (message.content) {
            .text => |text| if (std.mem.indexOf(u8, text, needle) != null) return true,
            .parts => {},
        }
    }
    return false;
}

fn double(ctx: dszig.Context, args: *const dszig.value.Record) dszig.react.ToolError!dszig.Value {
    _ = ctx;
    const x = args.get("x") orelse return error.InvalidArguments;
    if (x != .integer) return error.InvalidArguments;
    return .{ .integer = x.integer * 2 };
}

const double_tool: dszig.Tool = .{
    .name = "double_the_number",
    .desc = "Double a number.",
    .args = &.{dszig.react.Arg.typed("x", i64)},
    .func = double,
};

const ToolProgram = struct {
    pub const Input = struct { x: i64 };
    pub const Output = struct { result: i64 };

    pub fn forward(_: *const ToolProgram, ctx: dszig.Context, input: Input) anyerror!Output {
        var record: dszig.value.Record = .empty;
        try record.put(ctx.arena, "x", .{ .integer = input.x });
        const output = try double_tool.call(ctx, &record);
        return .{ .result = output.integer };
    }
};

const ToolLMProgram = struct {
    qa: dszig.Predict(QA) = .{},
    compiled: bool = false,

    pub const Input = struct { x: i64 };
    pub const Output = QA.Output;

    pub fn forward(self: *const ToolLMProgram, ctx: dszig.Context, input: Input) anyerror!Output {
        var record: dszig.value.Record = .empty;
        try record.put(ctx.arena, "x", .{ .integer = input.x });
        const doubled = try double_tool.call(ctx, &record);
        const question = try std.fmt.allocPrint(ctx.arena, "What is the result for {d}?", .{doubled.integer});
        const prediction = try dszig.call(&self.qa, ctx, .{ .question = question });
        return prediction.fields().*;
    }
};

const multi_first_chunks = [_][]const u8{ "<ans", "wer>To get", " to the other", " side of the recipe!</ans", "wer>" };
const multi_first_full = "<answer>To get to the other side of the recipe!</answer>";
const multi_second_chunks = [_][]const u8{ "<simplified_ans", "wer>To reach", " the other", " side of the recipe!</simplified_ans", "wer>" };
const multi_second_full = "<simplified_answer>To reach the other side of the recipe!</simplified_answer>";

const MultiStreamModel = struct {
    fn responseFor(request: dszig.lm.Request) struct { chunks: []const []const u8, full: []const u8 } {
        if (requestHasText(request, "<simplified_answer>")) return .{ .chunks = &multi_second_chunks, .full = multi_second_full };
        return .{ .chunks = &multi_first_chunks, .full = multi_first_full };
    }

    fn complete(ptr: *anyopaque, arena: Allocator, request: dszig.lm.Request) dszig.lm.Error![]const dszig.lm.Completion {
        _ = ptr;
        const response = responseFor(request);
        const completions = try arena.alloc(dszig.lm.Completion, 1);
        completions[0] = .{ .text = response.full };
        return completions;
    }

    fn completeStream(ptr: *anyopaque, arena: Allocator, request: dszig.lm.Request, sink: dszig.lm.OpenAI.StreamSink) dszig.lm.Error!dszig.lm.Completion {
        _ = ptr;
        _ = arena;
        const response = responseFor(request);
        if (sink.on_event(sink.context, .{ .start = .{ .id = "docs-multi-stream", .model = "mock/docs-multi-stream", .adaptations = &.{} } }) == .stop) return error.LMFailure;
        for (response.chunks) |chunk| {
            if (sink.on_event(sink.context, .{ .delta = .{ .part_index = "0", .data = .{ .text = .{ .text = chunk } } } }) == .stop) return error.LMFailure;
        }
        if (sink.on_event(sink.context, .{ .end = .{ .finish_reason = .stop, .usage = null, .provider_data = null } }) == .stop) return error.LMFailure;
        return .{ .text = response.full };
    }

    fn handle(self: *MultiStreamModel) dszig.lm.LM {
        return .{ .ptr = self, .vtable = &.{ .complete = complete, .complete_stream = completeStream } };
    }
};

const StatusState = struct { buffer: [256]u8 = undefined };

fn statusText(state: *StatusState, comptime fmt: []const u8, args: anytype) []const u8 {
    return std.fmt.bufPrint(&state.buffer, fmt, args) catch "status formatting failed";
}

fn provideDocsStatus(ptr: *anyopaque, event: dszig.stream_status.Event) ?dszig.StatusMessage {
    const state: *StatusState = @ptrCast(@alignCast(ptr));
    return switch (event) {
        .tool_start => |tool| blk: {
            const x = if (tool.input.get("x")) |value| if (value == .integer) value.integer else 0 else 0;
            break :blk .{ .prefix = "Calling Tool ", .text = statusText(state, "{s} with x={d}...", .{ tool.name, x }) };
        },
        .tool_end => |end| switch (end) {
            .output => |output| if (output == .integer)
                .{ .text = statusText(state, "Tool finished with output: {d}!", .{output.integer}) }
            else
                .{ .text = "Tool finished!" },
            .failure => .{ .text = "Tool failed!" },
        },
        .lm_start => .{ .text = "Calling LM with the tool result..." },
        .lm_end => .{ .text = "LM finished!" },
        else => null,
    };
}

const StreamModel = struct {
    chunks: []const []const u8,
    full: []const u8,

    fn complete(ptr: *anyopaque, arena: Allocator, request: dszig.lm.Request) dszig.lm.Error![]const dszig.lm.Completion {
        _ = request;
        const self: *StreamModel = @ptrCast(@alignCast(ptr));
        const completions = try arena.alloc(dszig.lm.Completion, 1);
        completions[0] = .{ .text = self.full };
        return completions;
    }

    fn completeStream(ptr: *anyopaque, arena: Allocator, request: dszig.lm.Request, sink: dszig.lm.OpenAI.StreamSink) dszig.lm.Error!dszig.lm.Completion {
        _ = arena;
        _ = request;
        const self: *StreamModel = @ptrCast(@alignCast(ptr));
        if (sink.on_event(sink.context, .{ .start = .{ .id = "docs-stream", .model = "mock/docs-stream", .adaptations = &.{} } }) == .stop) return error.LMFailure;
        for (self.chunks) |chunk| {
            if (sink.on_event(sink.context, .{ .delta = .{ .part_index = "0", .data = .{ .text = .{ .text = chunk } } } }) == .stop) return error.LMFailure;
        }
        if (sink.on_event(sink.context, .{ .end = .{ .finish_reason = .stop, .usage = null, .provider_data = null } }) == .stop) return error.LMFailure;
        return .{ .text = self.full };
    }

    fn handle(self: *StreamModel) dszig.lm.LM {
        return .{ .ptr = self, .vtable = &.{ .complete = complete, .complete_stream = completeStream } };
    }
};

const stream_chunks = [_][]const u8{ "<ans", "wer>To get", " to the other", " side of the frying pan!</ans", "wer>" };
const stream_full = "<answer>To get to the other side of the frying pan!</answer>";

fn fieldStream(io: std.Io, arena: Allocator, out: *std.Io.Writer, label: []const u8) !void {
    var model: StreamModel = .{ .chunks = &stream_chunks, .full = stream_full };
    var program: Program = .{};
    var pending: [512]u8 = undefined;
    var output: [512]u8 = undefined;
    var marker: [128]u8 = undefined;
    var xml_fields: [QA.output_fields_list.len]dszig.lm.XmlStreamListener.Field = undefined;
    var listeners = [_]dszig.StreamListener{.{
        .field_name = "answer",
        .marker_storage = &marker,
        .pending_storage = &pending,
        .output_storage = &output,
        .xml_fields = xml_fields[0..],
    }};
    var bindings: [1]dszig.stream.Binding = undefined;
    var source: dszig.AsyncProgram(Program) = .{};
    try source.start(io, &program, .{ .arena = arena, .lm = model.handle(), .adapter = .xml }, .{ .question = "Why did a chicken cross the kitchen?" }, .{
        .listeners = &listeners,
        .bindings = &bindings,
    });
    var token_count: usize = 0;
    var final_answer: ?[]const u8 = null;
    while (try source.next()) |event| {
        switch (event) {
            .field => |fragment| {
                token_count += 1;
                try out.print("{s}-token: field={s} text='{s}' last={}\n", .{ label, fragment.field_name, fragment.text, fragment.is_last_chunk });
            },
            .prediction => |prediction| final_answer = prediction.fields().answer,
            else => {},
        }
    }
    try out.print("{s}-final: tokens={d} answer='{s}'\n", .{ label, token_count, final_answer orelse "<missing>" });
}

fn duplicateFieldStream(io: std.Io, arena: Allocator, out: *std.Io.Writer) !void {
    var model: DuplicateStreamModel = .{};
    var program: DuplicateProgram = .{};
    var pending1: [512]u8 = undefined;
    var output1: [512]u8 = undefined;
    var marker1: [128]u8 = undefined;
    var xml_fields1: [QA.output_fields_list.len]dszig.lm.XmlStreamListener.Field = undefined;
    var pending2: [512]u8 = undefined;
    var output2: [512]u8 = undefined;
    var marker2: [128]u8 = undefined;
    var xml_fields2: [AnswerScore.output_fields_list.len]dszig.lm.XmlStreamListener.Field = undefined;
    var listeners = [_]dszig.StreamListener{
        .{ .field_name = "answer", .predictor = &program.predict1.state, .predictor_name = "predict1", .marker_storage = &marker1, .pending_storage = &pending1, .output_storage = &output1, .xml_fields = xml_fields1[0..] },
        .{ .field_name = "answer", .predictor = &program.predict2.state, .predictor_name = "predict2", .marker_storage = &marker2, .pending_storage = &pending2, .output_storage = &output2, .xml_fields = xml_fields2[0..] },
    };
    var bindings: [2]dszig.stream.Binding = undefined;
    var source: dszig.AsyncProgram(DuplicateProgram) = .{};
    try source.start(io, &program, .{ .arena = arena, .lm = model.handle(), .adapter = .xml }, .{ .question = "why did a chicken cross the kitchen?" }, .{
        .listeners = &listeners,
        .bindings = &bindings,
    });
    var predict1_tokens: usize = 0;
    var predict2_tokens: usize = 0;
    var final_score: ?[]const u8 = null;
    while (try source.next()) |event| {
        switch (event) {
            .field => |fragment| {
                const name = fragment.predictor_name orelse "<unknown>";
                if (std.mem.eql(u8, name, "predict1")) predict1_tokens += 1 else predict2_tokens += 1;
                if (!fragment.is_last_chunk) try out.print("duplicate-stream-token: predictor={s} field={s} text='{s}'\n", .{ name, fragment.field_name, fragment.text });
            },
            .prediction => |prediction| final_score = prediction.fields().score,
            else => {},
        }
    }
    try out.print("duplicate-stream-final: predict1_tokens={d} predict2_tokens={d} score='{s}'\n", .{ predict1_tokens, predict2_tokens, final_score orelse "<missing>" });
}

fn reactStream(io: std.Io, arena: Allocator, out: *std.Io.Writer) !void {
    var model: ReActStreamModel = .{};
    var program = try dszig.ReAct(QA, &.{ fetch_user_tool, sports_news_tool }).init(arena);
    program.max_iters = 3;
    var pending: [1024]u8 = undefined;
    var output: [1024]u8 = undefined;
    var marker: [160]u8 = undefined;
    var xml_fields: [8]dszig.lm.XmlStreamListener.Field = undefined;
    var listeners = [_]dszig.StreamListener{.{
        .field_name = "next_thought",
        .allow_reuse = true,
        .marker_storage = &marker,
        .pending_storage = &pending,
        .output_storage = &output,
        .xml_fields = xml_fields[0..],
    }};
    var bindings: [1]dszig.stream.Binding = undefined;
    var source: dszig.AsyncProgram(@TypeOf(program)) = .{};
    try source.start(io, &program, .{ .arena = arena, .lm = model.handle(), .adapter = .xml }, .{ .question = "What sports news happened in the year Adam was born?" }, .{
        .listeners = &listeners,
        .bindings = &bindings,
    });
    var chunks: usize = 0;
    var final_answer: ?[]const u8 = null;
    while (try source.next()) |event| {
        switch (event) {
            .field => |fragment| {
                chunks += 1;
                if (fragment.is_last_chunk) {
                    try out.print("react-stream-thought-final: '{s}'\n", .{fragment.text});
                } else {
                    try out.print("react-stream-thought: '{s}'\n", .{fragment.text});
                }
            },
            .prediction => |prediction| final_answer = prediction.fields().answer,
            else => {},
        }
    }
    try out.print("react-stream-final: thought_chunks={d} answer='{s}'\n", .{ chunks, final_answer orelse "<missing>" });
}

fn multiFieldStream(io: std.Io, arena: Allocator, out: *std.Io.Writer) !void {
    var model: MultiStreamModel = .{};
    var program: MultiProgram = .{};
    var pending1: [512]u8 = undefined;
    var output1: [512]u8 = undefined;
    var marker1: [128]u8 = undefined;
    var xml_fields1: [QA.output_fields_list.len]dszig.lm.XmlStreamListener.Field = undefined;
    var pending2: [512]u8 = undefined;
    var output2: [512]u8 = undefined;
    var marker2: [160]u8 = undefined;
    var xml_fields2: [Simplify.output_fields_list.len]dszig.lm.XmlStreamListener.Field = undefined;
    var listeners = [_]dszig.StreamListener{
        .{ .field_name = "answer", .marker_storage = &marker1, .pending_storage = &pending1, .output_storage = &output1, .xml_fields = xml_fields1[0..] },
        .{ .field_name = "simplified_answer", .marker_storage = &marker2, .pending_storage = &pending2, .output_storage = &output2, .xml_fields = xml_fields2[0..] },
    };
    var bindings: [2]dszig.stream.Binding = undefined;
    var source: dszig.AsyncProgram(MultiProgram) = .{};
    try source.start(io, &program, .{ .arena = arena, .lm = model.handle(), .adapter = .xml }, .{ .question = "why did a chicken cross the kitchen?" }, .{
        .listeners = &listeners,
        .bindings = &bindings,
    });
    var answer_tokens: usize = 0;
    var simplified_tokens: usize = 0;
    var final_answer: ?[]const u8 = null;
    while (try source.next()) |event| {
        switch (event) {
            .field => |fragment| {
                if (std.mem.eql(u8, fragment.field_name, "answer")) answer_tokens += 1 else simplified_tokens += 1;
                if (!fragment.is_last_chunk) try out.print("multi-stream-token: field={s} text='{s}'\n", .{ fragment.field_name, fragment.text });
            },
            .prediction => |prediction| final_answer = prediction.fields().simplified_answer,
            else => {},
        }
    }
    try out.print("multi-stream-final: answer_tokens={d} simplified_tokens={d} final='{s}'\n", .{ answer_tokens, simplified_tokens, final_answer orelse "<missing>" });
}

fn statusStream(io: std.Io, arena: Allocator, out: *std.Io.Writer) !void {
    var model: StreamModel = .{ .chunks = &stream_chunks, .full = stream_full };
    var program: ToolLMProgram = .{};
    var pending: [512]u8 = undefined;
    var output: [512]u8 = undefined;
    var marker: [128]u8 = undefined;
    var xml_fields: [QA.output_fields_list.len]dszig.lm.XmlStreamListener.Field = undefined;
    var listeners = [_]dszig.StreamListener{.{
        .field_name = "answer",
        .marker_storage = &marker,
        .pending_storage = &pending,
        .output_storage = &output,
        .xml_fields = xml_fields[0..],
    }};
    var bindings: [1]dszig.stream.Binding = undefined;
    var status_state: StatusState = .{};
    var source: dszig.AsyncProgram(ToolLMProgram) = .{};
    try source.start(io, &program, .{ .arena = arena, .lm = model.handle(), .adapter = .xml }, .{ .x = 3 }, .{
        .listeners = &listeners,
        .bindings = &bindings,
        .status_provider = .{ .context = &status_state, .provide = provideDocsStatus },
    });
    var statuses: usize = 0;
    var tokens: usize = 0;
    var final_answer: ?[]const u8 = null;
    while (try source.next()) |event| {
        switch (event) {
            .status_message => |message| {
                statuses += 1;
                try out.writeAll("status-stream: ");
                try message.write(out);
                try out.writeAll("\n");
            },
            .field => |fragment| {
                tokens += 1;
                if (fragment.is_last_chunk) try out.print("status-stream-token-final: field={s}\n", .{fragment.field_name});
            },
            .prediction => |prediction| final_answer = prediction.fields().answer,
            else => {},
        }
    }
    try out.print("status-stream-final: statuses={d} tokens={d} answer='{s}'\n", .{ statuses, tokens, final_answer orelse "<missing>" });
}

fn sseStream(io: std.Io, arena: Allocator, out: *std.Io.Writer) !void {
    var model: StreamModel = .{ .chunks = &stream_chunks, .full = stream_full };
    var program: Program = .{};
    var source: dszig.AsyncProgram(Program) = .{};
    try source.start(io, &program, .{ .arena = arena, .lm = model.handle(), .adapter = .xml }, .{ .question = "Why did a chicken cross the kitchen?" }, .{});
    var serializer: dszig.streaming_response.Serializer(Program, 32, 64, 256, 256) = .{};
    var sse: std.Io.Writer.Allocating = .init(arena);
    var frames: usize = 0;
    var final_answer: ?[]const u8 = null;
    while (try source.next()) |event| {
        if (try serializer.writeEvent(arena, &sse.writer, event)) {
            frames += 1;
            if (event == .prediction) final_answer = event.prediction.fields().answer;
        }
    }
    try dszig.streaming_response.Serializer(Program, 32, 64, 256, 256).writeDone(&sse.writer);
    const written = sse.written();
    try out.print("streaming-response: frames={d} bytes={d} done={} final='{s}' prefix='{s}'\n", .{
        frames,
        written.len,
        std.mem.endsWith(u8, written, "data: [DONE]\n\n"),
        final_answer orelse "<missing>",
        written[0..@min(16, written.len)],
    });
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    var stdout_buffer: [8192]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &stdout_buffer);
    const out = &stdout.interface;

    var model: dszig.lm.KeywordLM = .{ .rules = &rules, .default = "<answer>\nNo answer.\n</answer>" };
    var program: Program = .{};
    var first_buffer: [64 * 1024]u8 = undefined;
    var second_buffer: [64 * 1024]u8 = undefined;
    var first_fixed: std.heap.FixedBufferAllocator = .init(&first_buffer);
    var second_fixed: std.heap.FixedBufferAllocator = .init(&second_buffer);
    var runner: dszig.AsyncRunner(Program, 2) = .{};
    const first_job = try runner.start(init.io, &program, .{ .arena = first_fixed.allocator(), .lm = model.lm() }, .{ .question = "Why did a chicken cross the kitchen?" });
    const second_job = try runner.start(init.io, &program, .{ .arena = second_fixed.allocator(), .lm = model.lm() }, .{ .question = "Why did a chicken cross the kitchen?" });
    const first = try first_job.wait();
    const second = try second_job.wait();
    try out.print("asyncify: capacity=2 answers='{s}' / '{s}'\n", .{ first.fields().answer, second.fields().answer });

    var chain: ChainProgram = .{};
    var chain_buffer: [64 * 1024]u8 = undefined;
    var chain_fixed: std.heap.FixedBufferAllocator = .init(&chain_buffer);
    const chained = try dszig.syncify(init.io, &chain, .{ .arena = chain_fixed.allocator(), .lm = model.lm() }, ChainProgram.Input{ .question = "Why did a chicken cross the kitchen?" });
    try out.print("custom-async-module: {s}\n", .{chained.fields().simplified_answer});

    var tool_program: ToolProgram = .{};
    var tool_buffer: [1024]u8 = undefined;
    var tool_fixed: std.heap.FixedBufferAllocator = .init(&tool_buffer);
    var tool_runner: dszig.AsyncRunner(ToolProgram, 1) = .{};
    const tool_job = try tool_runner.start(init.io, &tool_program, .{ .arena = tool_fixed.allocator() }, .{ .x = 5 });
    const tool_result = try tool_job.wait();
    try out.print("async-tool: x=5 result={d}\n", .{tool_result.fields().result});

    var sync_tool_buffer: [1024]u8 = undefined;
    var sync_tool_fixed: std.heap.FixedBufferAllocator = .init(&sync_tool_buffer);
    var sync_args: dszig.value.Record = .empty;
    try sync_args.put(sync_tool_fixed.allocator(), "x", .{ .integer = 5 });
    const sync_tool_result = try double_tool.call(.{ .arena = sync_tool_fixed.allocator() }, &sync_args);
    try out.print("sync-tool-conversion: result={d} (Zig functions are not async-colored)\n", .{sync_tool_result.integer});

    try fieldStream(init.io, arena, out, "streamify");
    try fieldStream(init.io, arena, out, "sync-stream");
    try duplicateFieldStream(init.io, arena, out);
    try reactStream(init.io, arena, out);
    try multiFieldStream(init.io, arena, out);
    try statusStream(init.io, arena, out);
    try sseStream(init.io, arena, out);
    try out.writeAll("summary: asyncify=ok custom-module=ok tool=ok syncify=ok streamify=ok multi-field-streaming=ok react-reuse-streaming=ok duplicate-field-streaming=ok apply-sync-streaming=ok status-streaming=ok streaming-response=ok\n");
    try out.flush();
}
