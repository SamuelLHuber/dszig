//! Executable Zig walkthrough of the DSPy DataLoader documentation.
//!
//!     zig build docs_data_loading

const std = @import("std");
const dszig = @import("dszig");
const common = @import("docs_common.zig");

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const io = init.io;
    common.setupOut(io);
    const out = common.out;

    _ = try std.Io.Dir.cwd().createDirPathOpen(io, "zig-out/dataloader", .{});
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = "zig-out/dataloader/sample_dataset.csv",
        .data = "instruction,context,response,score\n" ++
            "Summarize,The sky is blue,A blue sky,10\n" ++
            "Translate,Hello world,Bonjour le monde,20\n",
    });
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = "zig-out/dataloader/sample_dataset.json",
        .data = "{\"instruction\": \"Summarize\", \"context\": \"The sky is blue\", \"response\": \"A blue sky\"}\n" ++
            "{\"instruction\": \"Translate\", \"context\": \"Hello world\", \"response\": \"Bonjour le monde\"}\n",
    });

    const dl = dszig.DataLoader.init();

    // --- dl.from_csv with field selection and input keys ----------------------
    // Docs: csv_dataset = dl.from_csv("sample_dataset.csv", fields=(...), input_keys=(...))
    {
        const rows = try dl.fromCsv(arena, io, "zig-out/dataloader/sample_dataset.csv", &.{ "instruction", "context", "response" }, &.{ "instruction", "context" });
        const first = rows[0];
        try out.print("csv: rows={d} first_instruction='{s}' response='{s}'\n", .{
            rows.len,
            first.record.get("instruction").?.string,
            first.record.get("response").?.string,
        });
        try out.print("csv-inputs: is_instruction={} is_response={}\n", .{
            first.isInput("instruction"),
            first.isInput("response"),
        });
    }

    // --- CSV type inference ----------------------------------------------------
    // Integer/bool/float columns infer dtypes exactly like the reference loader.
    {
        const rows = try dl.fromCsv(arena, io, "zig-out/dataloader/sample_dataset.csv", null, &.{});
        const score = rows[0].record.get("score").?;
        try out.print("csv-inference: score_is_int={} value={d}\n", .{ score == .integer, score.integer });
    }

    // --- dl.from_json ----------------------------------------------------------
    // Docs: json_dataset = dl.from_json("sample_dataset.json", fields=(...), input_keys=(...))
    {
        const rows = try dl.fromJson(arena, io, "zig-out/dataloader/sample_dataset.json", &.{ "instruction", "context", "response" }, &.{ "instruction", "context" });
        try out.print("json: rows={d} first_context='{s}'\n", .{ rows.len, rows[0].record.get("context").?.string });
    }

    // --- dl.sample and train_test_split -----------------------------------------
    // Docs: dl.sample(dataset, n) and dl.train_test_split(dataset, train_size=0.75)
    {
        try std.Io.Dir.cwd().writeFile(io, .{
            .sub_path = "zig-out/dataloader/big.csv",
            .data = "v\n" ++ "0\n1\n2\n3\n4\n5\n6\n7\n8\n9\n10\n11\n12\n13\n14\n15\n16\n17\n18\n19\n",
        });
        const big = try dl.fromCsv(arena, io, "zig-out/dataloader/big.csv", null, &.{});
        var rng = dszig.pyrandom.Random.init(42);
        const sampled = try dl.sample(arena, big, 3, &rng);
        try out.print("sample: n={d} first={d}\n", .{ sampled.len, sampled[0].record.get("v").?.integer });
        var split_rng = dszig.pyrandom.Random.init(42);
        const split = try dl.trainTestSplit(arena, big, .{ .float = 0.75 }, null, &split_rng);
        try out.print("split: train={d} test={d}\n", .{ split.train.len, split.@"test".len });
    }

    try out.writeAll("summary: csv=ok json=ok sample=ok split=ok\n");
    try out.flush();
}
