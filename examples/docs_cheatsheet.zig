//! Executable Zig walkthrough of the DSPy cheatsheet documentation.
//!
//!     zig build docs_cheatsheet

const std = @import("std");
const Allocator = std.mem.Allocator;
const dszig = @import("dszig");

var workspace_buffer: [4 * 1024 * 1024]u8 = undefined;
var workspace: dszig.Workspace = .init(&workspace_buffer);

const BasicQA = dszig.Signature(struct {
    pub const Input = struct { question: []const u8 };
    pub const Output = struct { answer: []const u8 };
});

const QAProgram = dszig.Predict(BasicQA);

fn metric(_: Allocator, example: *const dszig.Example, prediction: ?*const dszig.optimize.RecordPrediction, _: ?*const dszig.Trace) dszig.value.ParseError!f64 {
    const pred = prediction orelse return 0;
    const got = (pred.get("answer") orelse return 0).string;
    return if (std.mem.indexOf(u8, got, example.record.get("answer").?.string) != null) 1 else 0;
}

fn makeExample(arena: Allocator, question: []const u8, answer: []const u8) !dszig.Example {
    var record: dszig.value.Record = .empty;
    try record.put(arena, "question", .{ .string = question });
    try record.put(arena, "answer", .{ .string = answer });
    return .{ .record = record, .input_keys = &.{"question"} };
}

fn oneWordReward(_: dszig.Context, _: *const QAProgram.Input, output: *const QAProgram.Output) anyerror!f64 {
    var words: usize = 0;
    var it = std.mem.tokenizeAny(u8, output.answer, " \t\n");
    while (it.next()) |_| words += 1;
    return if (words == 1) 1.0 else 0.0;
}

fn parseIntegerAnswer(answer: []const u8) ?i64 {
    var lines = std.mem.splitScalar(u8, answer, '\n');
    const first = lines.next() orelse return null;
    const trimmed = std.mem.trim(u8, first, " \t");
    if (trimmed.len == 0) return null;
    if (!std.ascii.isDigit(trimmed[0]) and trimmed[0] != '-') return null;
    return std.fmt.parseInt(i64, trimmed, 10) catch null;
}

// Compact SIMBA demo mock: feedback for introspection prompts, correct answers otherwise.
const SimbaDemoLM = struct {
    const advice = "Answer questions with short factoid answers.";
    const feedback = "<discussion>\nThe worse run guessed.\n</discussion>\n\n<module_advice>\n<predict>\n" ++ advice ++ "\n</predict>\n</module_advice>";

    fn lm(self: *SimbaDemoLM) dszig.LM {
        return .{ .ptr = self, .vtable = &.{ .complete = complete } };
    }

    fn complete(ptr: *anyopaque, arena: Allocator, request: dszig.lm.Request) dszig.lm.Error![]const dszig.lm.Completion {
        _ = ptr;
        const out = try arena.alloc(dszig.lm.Completion, 1);
        const system = request.messages[0].content.text;
        if (std.mem.indexOf(u8, system, "module_advice") != null) {
            out[0] = .{ .text = feedback };
            return out;
        }
        out[0] = .{ .text = "<plan>\nr\n</plan>\n\n<answer>\nBlue\n</answer>" };
        return out;
    }
};

const searchTool: dszig.Tool = .{
    .name = "wikipedia_search",
    .desc = "Look up a concise encyclopedia entry.",
    .args = &.{.{ .name = "title", .schema_type = "string" }},
    .func = wikiSearch,
};

fn wikiSearch(ctx: dszig.Context, args: *const dszig.value.Record) dszig.react.ToolError!dszig.Value {
    _ = args;
    var list: dszig.Array = .init(ctx.arena);
    try list.append(.{ .string = "The sky appears blue because of Rayleigh scattering." });
    return .{ .array = list };
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    var stdout_buffer: [8192]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &stdout_buffer);
    const out = &stdout.interface;

    // --- Forcing fresh LM outputs -------------------------------------------
    // Cheatsheet: predict(question=..., config={"rollout_id": 1, "temperature": 1.0})
    {
        var model: dszig.lm.ScriptedLM = .{ .responses = &.{"<answer>\n2\n</answer>"} };
        const ctx: dszig.Context = .{
            .arena = arena,
            .workspace = &workspace,
            .lm = model.lm(),
            .adapter = .xml,
            .json_fallback = false,
            .lm_options = .{ .temperature = 1.0, .rollout_id = .{ .integer = 1 } },
        };
        const program: QAProgram = .{};
        const pred = try program.forward(ctx, .{ .question = "1+1" });
        try out.print("fresh-outputs: answer='{s}'\n", .{pred.answer});
    }

    // --- dspy.Signature --------------------------------------------------------
    // Cheatsheet: class BasicQA(dspy.Signature) with input/output fields.
    {
        var model: dszig.lm.ScriptedLM = .{ .responses = &.{"<answer>\nBlue\n</answer>"} };
        const ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = model.lm(), .adapter = .xml, .json_fallback = false };
        const program: QAProgram = .{};
        const pred = try program.forward(ctx, .{ .question = "What is the color of the sky?" });
        try out.print("signature: answer='{s}'\n", .{pred.answer});
    }

    // --- dspy.ChainOfThought ----------------------------------------------------
    {
        var model: dszig.lm.ScriptedLM = .{ .responses = &.{"<plan>\nObserve the sky on a clear day.\n</plan>\n\n<answer>\nBlue\n</answer>"} };
        const ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = model.lm(), .adapter = .xml, .json_fallback = false };
        const cot: dszig.ChainOfThought(BasicQA) = .{};
        const pred = try cot.forward(ctx, .{ .question = "What is the color of the sky?" });
        try out.print("chain-of-thought: answer='{s}'\n", .{pred.answer});
    }

    // --- dspy.ReAct -------------------------------------------------------------
    {
        const react_text = "<next_thought>\nLook up why the sky is blue.\n</next_thought>\n<tool_calls>\n{\"tool_calls\":[{\"name\":\"wikipedia_search\",\"args\":{\"title\":\"sky\"}}]}\n</tool_calls>";
        const react_finish = "<next_thought>\nThe entry explains Rayleigh scattering; submit.\n</next_thought>\n<tool_calls>\n{\"tool_calls\":[{\"name\":\"submit\",\"args\":{\"answer\":\"Blue\"}}]}\n</tool_calls>";
        var model: dszig.lm.ScriptedLM = .{ .responses = &.{ react_text, react_finish } };
        const ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = model.lm() };
        var agent = try dszig.ReAct(BasicQA, &.{searchTool}).init(arena);
        agent.max_iters = 2;
        const output = try agent.forward(ctx, .{ .question = "What is the color of the sky?" });
        try out.print("react: answer='{s}'\n", .{output.answer});
    }

    // --- Custom metric: parse integer answer ------------------------------------
    // Cheatsheet: parse_integer_answer(answer, only_first_line=True)
    {
        const parsed_one = parseIntegerAnswer("42\nextra detail");
        const parsed_none = parseIntegerAnswer("no digits here");
        try out.print("custom-metric: parse_integer_answer('42...')={d} 'no digits'={}\n", .{ parsed_one.?, parsed_none != null });
    }

    // --- dspy.evaluate.Evaluate ---------------------------------------------------
    {
        var model: dszig.lm.ScriptedLM = .{ .responses = &.{
            "<answer>\nBlue\n</answer>",
            "<answer>\nBlue\n</answer>",
        } };
        const ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = model.lm(), .adapter = .xml, .json_fallback = false };
        const devset = try arena.alloc(dszig.Example, 2);
        devset[0] = try makeExample(arena, "What is the color of the sky?", "Blue");
        devset[1] = try makeExample(arena, "What is the color of the sky at noon?", "Blue");
        var program: QAProgram = .{};
        const result = try dszig.optimize.evaluate(QAProgram, ctx, &program, devset, metric, 1);
        try out.print("evaluate: score={d:.1}%\n", .{result.score});
    }

    // --- LabeledFewShot ------------------------------------------------------------
    // Cheatsheet: teleprompter.compile(student, trainset=trainset)
    {
        const trainset = try arena.alloc(dszig.Example, 1);
        trainset[0] = try makeExample(arena, "What is the color of the sky?", "Blue");
        const optimizer: dszig.LabeledFewShot = .{ .k = 4 };
        const student: QAProgram = .{};
        const compiled = try optimizer.compile(QAProgram, arena, student, trainset, .{});
        var model: dszig.lm.ScriptedLM = .{ .responses = &.{"<answer>\nBlue\n</answer>"} };
        const ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = model.lm(), .adapter = .xml, .json_fallback = false };
        const pred = try compiled.forward(ctx, .{ .question = "What is the color of the sky?" });
        try out.print("labeled-few-shot: answer='{s}' demos={d}\n", .{ pred.answer, compiled.state.demos.len });
    }

    // --- Saving / loading -----------------------------------------------------------
    {
        var model: dszig.lm.ScriptedLM = .{ .responses = &.{"<answer>\nBlue\n</answer>"} };
        const ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = model.lm(), .adapter = .xml, .json_fallback = false };
        var program: QAProgram = .{};
        const artifact = try dszig.state.saveAlloc(arena, &program);
        var loaded: QAProgram = .{};
        try dszig.state.load(arena, &loaded, artifact, .{});
        const pred = try loaded.forward(ctx, .{ .question = "What is the color of the sky?" });
        try out.print("save-load: bytes={d} answer='{s}'\n", .{ artifact.len, pred.answer });
    }

    // --- dspy.Refine / BestOfN ---------------------------------------------------------
    // Cheatsheet: refine = dspy.Refine(module=qa, N=3, reward_fn=one_word_answer, threshold=1.0)
    {
        var model: dszig.lm.ScriptedLM = .{ .responses = &.{
            "<answer>\nBlue sky color\n</answer>",
            "<answer>\nBlue\n</answer>",
            "<answer>\nBlue\n</answer>",
            "<answer>\nBlue\n</answer>",
            "<answer>\nBlue\n</answer>",
        } };
        const ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = model.lm(), .adapter = .xml, .json_fallback = false };
        var refine = dszig.Refine(QAProgram).init(.{}, .{
            .n = 3,
            .reward_fn = oneWordReward,
            .threshold = .{ .float = 1.0 },
            .module_code = "module",
            .reward_code = "one_word_answer",
        });
        const output = try refine.forward(ctx, .{ .question = "What is the color of the sky?" });
        try out.print("refine: answer='{s}'\n", .{(output orelse return error.MissingOutput).answer});
    }
    {
        var model: dszig.lm.ScriptedLM = .{ .responses = &.{
            "<answer>\nBlue sky color\n</answer>",
            "<answer>\nBlue\n</answer>",
            "<answer>\nBlue\n</answer>",
        } };
        const ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = model.lm(), .adapter = .xml, .json_fallback = false };
        var best_of_n = dszig.BestOfN(QAProgram).init(.{}, .{
            .n = 3,
            .reward_fn = oneWordReward,
            .threshold = .{ .float = 1.0 },
        });
        const output = try best_of_n.forward(ctx, .{ .question = "What is the color of the sky?" });
        try out.print("best-of-n: answer='{s}'\n", .{(output orelse return error.MissingOutput).answer});
    }

    // --- BootstrapFewShot -------------------------------------------------------------
    // Cheatsheet: fewshot_optimizer.compile(student=your_dspy_program, trainset=trainset)
    {
        var model: dszig.lm.ScriptedLM = .{ .responses = &.{
            "<answer>\nBlue\n</answer>",
            "<answer>\nBlue\n</answer>",
            "<answer>\nBlue\n</answer>",
        } };
        const ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = model.lm(), .adapter = .xml, .json_fallback = false };
        const trainset = try arena.alloc(dszig.Example, 1);
        trainset[0] = try makeExample(arena, "What is the color of the sky?", "Blue");
        var optimizer: dszig.BootstrapFewShot = .{
            .metric = metric,
            .max_bootstrapped_demos = 4,
            .max_labeled_demos = 16,
            .max_rounds = 1,
        };
        const student: QAProgram = .{};
        const result = try optimizer.compile(QAProgram, arena, ctx, student, null, trainset);
        try out.print("bootstrap-few-shot: bootstrapped={d} errors={d}\n", .{ result.report.bootstrapped, result.report.errors });
    }

    // --- BootstrapFewShot with teacher_settings ------------------------------------------
    // Cheatsheet: teacher_settings=dict(lm=gpt4)
    {
        var student_model: dszig.lm.ScriptedLM = .{ .responses = &.{"<answer>\nBlue\n</answer>"} };
        var teacher_model: dszig.lm.ScriptedLM = .{ .responses = &.{
            "<answer>\nBlue\n</answer>",
            "<answer>\nBlue\n</answer>",
        } };
        const ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = student_model.lm(), .adapter = .xml, .json_fallback = false };
        const trainset = try arena.alloc(dszig.Example, 1);
        trainset[0] = try makeExample(arena, "What is the color of the sky?", "Blue");
        var optimizer: dszig.BootstrapFewShot = .{
            .metric = metric,
            .max_bootstrapped_demos = 4,
            .max_labeled_demos = 16,
            .max_rounds = 1,
            .teacher_settings = .{ .lm = teacher_model.lm() },
        };
        const student: QAProgram = .{};
        const result = try optimizer.compile(QAProgram, arena, ctx, student, null, trainset);
        try out.print("bootstrap-teacher-settings: bootstrapped={d}\n", .{result.report.bootstrapped});
    }

    // --- compile with an explicit teacher program ------------------------------------------
    // Cheatsheet: teleprompter.compile(program, teacher=compiled, trainset=trainset)
    {
        var model: dszig.lm.ScriptedLM = .{ .responses = &.{
            "<answer>\nBlue\n</answer>",
            "<answer>\nBlue\n</answer>",
        } };
        const ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = model.lm(), .adapter = .xml, .json_fallback = false };
        const trainset = try arena.alloc(dszig.Example, 1);
        trainset[0] = try makeExample(arena, "What is the color of the sky?", "Blue");
        var optimizer: dszig.BootstrapFewShot = .{
            .metric = metric,
            .max_bootstrapped_demos = 4,
            .max_labeled_demos = 16,
            .max_rounds = 1,
        };
        const student: QAProgram = .{};
        const teacher_program: QAProgram = .{};
        const result = try optimizer.compile(QAProgram, arena, ctx, student, teacher_program, trainset);
        try out.print("bootstrap-explicit-teacher: bootstrapped={d}\n", .{result.report.bootstrapped});
    }

    // --- BootstrapFewShotWithRandomSearch -----------------------------------------------------
    {
        var model: dszig.lm.ScriptedLM = .{ .responses = &.{
            "<answer>\nBlue\n</answer>",
            "<answer>\nBlue\n</answer>",
            "<answer>\nBlue\n</answer>",
            "<answer>\nBlue\n</answer>",
            "<answer>\nBlue\n</answer>",
            "<answer>\nBlue\n</answer>",
            "<answer>\nBlue\n</answer>",
            "<answer>\nBlue\n</answer>",
        } };
        const ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = model.lm(), .adapter = .xml, .json_fallback = false };
        const trainset = try arena.alloc(dszig.Example, 1);
        trainset[0] = try makeExample(arena, "What is the color of the sky?", "Blue");
        const optimizer: dszig.BootstrapFewShotWithRandomSearch = .{
            .metric = metric,
            .max_bootstrapped_demos = 2,
            .num_candidate_programs = 2,
        };
        const student: QAProgram = .{};
        const result = try optimizer.compile(QAProgram, arena, arena, ctx, student, null, trainset, null, .{});
        try out.print("bootstrap-random-search: candidates={d} best_score={d:.1}\n", .{ result.candidates.len, result.candidates[0].score });
    }

    // --- COPRO ----------------------------------------------------------------------
    // Cheatsheet: copro_teleprompter = COPRO(prompt_model=..., metric=..., breadth=..., depth=...)
    {
        const copro_rules = [_]dszig.lm.KeywordLM.Rule{
            .{ .needle = "proposed_instruction", .scope = .any, .response = "<proposed_instruction>\nAnswer questions with short factoid answers.\n</proposed_instruction>\n<proposed_prefix_for_output_field>\nAnswer:\n</proposed_prefix_for_output_field>" },
            .{ .needle = "question", .scope = .any, .response = "<answer>\nBlue\n</answer>" },
        };
        var model: dszig.lm.KeywordLM = .{ .rules = &copro_rules, .default = "<answer>\nBlue\n</answer>" };
        const ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = model.lm(), .adapter = .xml, .json_fallback = false };
        const trainset = try arena.alloc(dszig.Example, 1);
        trainset[0] = try makeExample(arena, "What is the color of the sky?", "Blue");
        const optimizer: dszig.COPRO = .{
            .metric = metric,
            .breadth = 2,
            .depth = 1,
        };
        const student: QAProgram = .{};
        const result = try optimizer.compile(QAProgram, arena, ctx, null, student, trainset);
        try out.print("copro: candidates={d} best_score={d:.1}\n", .{ result.candidates.len, result.candidates[0].score });
    }

    // --- BootstrapFewShotWithOptuna -------------------------------------------------------
    {
        var model: dszig.lm.ScriptedLM = .{ .responses = &.{
            "<answer>\nBlue\n</answer>",
            "<answer>\nBlue\n</answer>",
            "<answer>\nBlue\n</answer>",
            "<answer>\nBlue\n</answer>",
            "<answer>\nBlue\n</answer>",
            "<answer>\nBlue\n</answer>",
            "<answer>\nBlue\n</answer>",
            "<answer>\nBlue\n</answer>",
            "<answer>\nBlue\n</answer>",
            "<answer>\nBlue\n</answer>",
            "<answer>\nBlue\n</answer>",
            "<answer>\nBlue\n</answer>",
        } };
        const ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = model.lm(), .adapter = .xml, .json_fallback = false };
        const trainset = try arena.alloc(dszig.Example, 1);
        trainset[0] = try makeExample(arena, "What is the color of the sky?", "Blue");
        const optimizer: dszig.BootstrapFewShotWithOptuna = .{
            .metric = metric,
            .num_candidate_programs = 2,
        };
        const student: QAProgram = .{};
        const result = try optimizer.compile(QAProgram, arena, init.io, ctx, student, null, 2, trainset, null);
        try out.print("bootstrap-optuna: trials={d} demos={d}\n", .{ result.trials.len, result.program.state.demos.len });
    }

    // --- SIMBA ----------------------------------------------------------------------
    // Cheatsheet: simba = SIMBA(metric=..., max_steps=12, max_demos=10)
    {
        var simba_lm: SimbaDemoLM = .{};
        const ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = simba_lm.lm(), .adapter = .xml, .json_fallback = false };
        const trainset = try arena.alloc(dszig.Example, 1);
        trainset[0] = try makeExample(arena, "What is the color of the sky?", "Blue");
        const optimizer: dszig.SIMBA = .{
            .metric = metric,
            .bsize = 1,
            .num_candidates = 1,
            .max_steps = 1,
            .max_demos = 1,
        };
        const student: QAProgram = .{};
        const result = try optimizer.compile(QAProgram, arena, ctx, student, trainset, .{ .program_code = "predict" });
        try out.print("simba: scores={d}\n", .{result.scores.len});
    }

    // --- Ensemble ----------------------------------------------------------------------
    // Cheatsheet: ensembled_program = Ensemble(reduce=reduce_fn)(programs)
    {
        var model: dszig.lm.ScriptedLM = .{ .responses = &.{
            "<answer>\nBlue\n</answer>",
            "<answer>\nBlue\n</answer>",
            "<answer>\nBlue\n</answer>",
        } };
        const ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = model.lm(), .adapter = .xml, .json_fallback = false };
        var rng: dszig.pyrandom.Random = .init(0);
        const first: QAProgram = .{};
        const second: QAProgram = .{};
        const ensemble: dszig.Ensemble(QAProgram, 2) = .{ .programs = .{ first, second }, .rng = &rng };
        const output = try ensemble.forward(ctx, .{ .question = "What is the color of the sky?" });
        try out.print("ensemble: answer='{s}'\n", .{output.answer});
    }

    // --- dspy.Parallel ----------------------------------------------------------------------
    // Cheatsheet: parallel = dspy.Parallel(num_threads=2); parallel([(predict, example), ...])
    {
        const parallel_count = 2;
        const Pool = dszig.Parallel(dszig.parallel.ProgramResult(QAProgram), .{
            .workers = 2,
            .tasks = parallel_count,
            .attempts = parallel_count,
            .failures = parallel_count,
        });
        var pool: Pool = undefined;
        try pool.init(init.io, .{});
        defer pool.deinit();
        var scratch: [parallel_count]std.heap.FixedBufferAllocator = undefined;
        var buffers: [parallel_count][64 * 1024]u8 = undefined;
        var models: [parallel_count]dszig.lm.ScriptedLM = undefined;
        var contexts: [parallel_count]dszig.Context = undefined;
        var calls: [parallel_count]Pool.Program(QAProgram) = undefined;
        var tasks: [parallel_count]Pool.Task = undefined;
        const program: QAProgram = .{};
        const questions = [parallel_count][]const u8{ "1+1", "2+2" };
        for (0..parallel_count) |index| {
            scratch[index] = .init(&buffers[index]);
            models[index] = .{ .responses = &.{"<answer>\n4\n</answer>"} };
            contexts[index] = .{ .arena = scratch[index].allocator(), .lm = models[index].lm(), .adapter = .xml, .json_fallback = false };
            calls[index] = .{
                .program = &program,
                .arguments = .{ .input = .{ .question = questions[index] } },
                .contexts = &contexts,
            };
            tasks[index] = calls[index].task();
        }
        const report = try pool.forward(&tasks, .{ .straggler_timeout_ns = 0 });
        var completed: usize = 0;
        for (report.results) |slot| {
            if (slot == .value) completed += 1;
        }
        try out.print("parallel: completed={d}/{d}\n", .{ completed, parallel_count });
    }

    try out.writeAll("summary: fresh-outputs=ok signature=ok chain-of-thought=ok react=ok custom-metric=ok evaluate=ok labeled-few-shot=ok save-load=ok refine=ok best-of-n=ok bootstrap=ok\n");
    try out.flush();
}
