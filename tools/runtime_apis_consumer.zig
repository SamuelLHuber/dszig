const std = @import("std");
const dszig = @import("dszig");
const Value = dszig.Value;

fn reqField(obj: Value, key: []const u8) !Value {
    if (obj != .object) return error.InvalidOracle;
    return obj.object.get(key) orelse error.InvalidOracle;
}

fn expectBool(label: []const u8, expected: bool, actual: bool) !void {
    if (expected != actual) {
        std.debug.print("mismatch {s}: expected {} got {}\n", .{ label, expected, actual });
        return error.OracleMismatch;
    }
}

fn expectStr(label: []const u8, expected: []const u8, actual: []const u8) !void {
    if (!std.mem.eql(u8, expected, actual)) {
        std.debug.print("mismatch {s}: expected '{s}' got '{s}'\n", .{ label, expected, actual });
        return error.OracleMismatch;
    }
}

pub fn main(init: std.process.Init) !void {
    var arena_state: std.heap.ArenaAllocator = .init(init.gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const args = try init.minimal.args.toSlice(arena);
    if (args.len != 2) return error.InvalidArguments;

    const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, args[1], arena, .limited(4 * 1024 * 1024));
    const root = try std.json.parseFromSliceLeaky(Value, arena, bytes, .{});

    // 1. Logging
    {
        const log_row = try reqField(root, "logging");
        defer dszig.enableLogging();
        dszig.enableLogging();
        try expectBool("logging.start_enabled", (try reqField(log_row, "start_enabled")).bool, dszig.isLoggingEnabled());
        var buf: [64]u8 = undefined;
        var fixed: std.Io.Writer = .fixed(&buf);
        const stream: dszig.logging.Stream = .{ .target = &fixed };
        try stream.writeAll("a");
        dszig.disableLogging();
        try expectBool("logging.disabled_flag", (try reqField(log_row, "disabled_flag")).bool, dszig.isLoggingEnabled());
        try stream.writeAll("b");
        dszig.enableLogging();
        try expectBool("logging.reenabled_flag", (try reqField(log_row, "reenabled_flag")).bool, dszig.isLoggingEnabled());
        try stream.writeAll("c");
        try expectStr("logging.written", (try reqField(log_row, "written")).string, fixed.buffered());
    }

    // 2. LiteLLM logging
    {
        const litellm_row = try reqField(root, "litellm_logging");
        const supported = (try reqField(litellm_row, "supported")).bool;
        const native_supported = if (dszig.enableLitellmLogging()) true else |_| false;
        try expectBool("litellm_logging.supported", supported, native_supported);
    }

    // 3. FinalOutput
    {
        const rows = try reqField(root, "final_output");
        const sentinel = dszig.FinalOutput.init(.{ .string = "__sentinel_different__" });
        for (rows.array.items) |row| {
            const val = try reqField(row, "value");
            const fo = dszig.FinalOutput.init(val);
            var out: std.Io.Writer.Allocating = .init(arena);
            try fo.formatRepr(&out.writer);
            try expectStr("final_output.repr", (try reqField(row, "repr")).string, out.written());
            try expectBool("final_output.eq_self", (try reqField(row, "eq_self")).bool, fo.eql(dszig.FinalOutput.init(val)));
            try expectBool("final_output.eq_other", (try reqField(row, "eq_other")).bool, fo.eql(sentinel));
            const res = fo.asResult();
            if (res != .submit) return error.OracleMismatch;
        }
    }

    // 4. Provider
    {
        const prov_row = try reqField(root, "provider");
        const base = dszig.Provider.default;
        const openai_p = dszig.Provider.openai;
        try expectBool("provider.base_finetunable", (try reqField(prov_row, "base_finetunable")).bool, base.finetunable);
        try expectBool("provider.base_reinforceable", (try reqField(prov_row, "base_reinforceable")).bool, base.reinforceable);
        try expectBool("provider.base_is_openai", (try reqField(prov_row, "base_is_openai")).bool, base.isProviderModel("openai/gpt-4o-mini"));
        try expectBool("provider.openai_finetunable", (try reqField(prov_row, "openai_finetunable")).bool, openai_p.finetunable);
        try expectBool("provider.openai_reinforceable", (try reqField(prov_row, "openai_reinforceable")).bool, openai_p.reinforceable);
        try expectBool("provider.openai_matches_openai", (try reqField(prov_row, "openai_matches_openai")).bool, openai_p.isProviderModel("openai/gpt-4o-mini"));
        try expectBool("provider.openai_matches_anthropic", (try reqField(prov_row, "openai_matches_anthropic")).bool, openai_p.isProviderModel("anthropic/claude-3-5-sonnet"));

        var dummy_job: dszig.TrainingJob = undefined;
        var dummy_lm: dszig.lm.OpenAI = .{ .client = undefined, .model = "gpt-4o-mini", .base_url = "" };
        const base_unsupported = if (base.finetune(&dummy_job, &dummy_lm, .{ .data = &.{}, .format = null })) false else |err| err == error.UnsupportedFeature;
        try expectBool("provider.base_finetune_unsupported", (try reqField(prov_row, "base_finetune_unsupported")).bool, base_unsupported);
    }

    // 5. ReActV2 alias identity
    {
        const rv2_row = try reqField(root, "react_v2");
        try expectBool("react_v2.is_react_subclass", (try reqField(rv2_row, "is_react_subclass")).bool, dszig.ReActV2 == dszig.ReAct);
    }

    // 6. TrainingJob + Status
    {
        const tj_row = try reqField(root, "training_job");
        const statuses = (try reqField(tj_row, "statuses")).array.items;
        for (statuses) |s| {
            const parsed = std.meta.stringToEnum(dszig.training.Status, s.string) orelse {
                std.debug.print("unknown TrainingStatus: {s}\n", .{s.string});
                return error.OracleMismatch;
            };
            const is_term = std.mem.eql(u8, s.string, "succeeded") or
                std.mem.eql(u8, s.string, "failed") or
                std.mem.eql(u8, s.string, "cancelled");
            try expectBool("training_job.terminal", is_term, parsed.terminal());
        }
        try expectBool("training_job.not_started_not_terminal", !(try reqField(tj_row, "initial_done")).bool, !dszig.training.Status.not_started.terminal());
        try expectBool("training_job.cancelled_terminal", (try reqField(tj_row, "cancelled_done")).bool, dszig.training.Status.cancelled.terminal());
    }
}
