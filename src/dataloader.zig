//! Native `dspy.datasets.DataLoader`: CSV/JSON-lines dataset loading, sampling
//! and train/test splitting with HF-datasets/pandas type inference and CPython
//! `random` semantics.
//!
//! Upstream (DSPy 3.5.1): dspy/datasets/dataloader.py. `from_huggingface`,
//! `from_pandas` and `from_parquet` require the external Python data ecosystem
//! and are out of scope; `from_rm` depends on a live retrieval module. The
//! reference reads the process-global `random` module; here the caller passes
//! an explicit seeded `pyrandom.Random` so runs stay reproducible.
//!
//! CSV inference mirrors the reference's `datasets` csv loader: blank lines are
//! dropped, quoted fields follow Python csv quoting with embedded newlines,
//! pandas NA spellings become null, columns infer bool/int/float/str over the
//! whole column and integer columns with missing cells widen to float. Rows
//! with a uniform one-cell overflow are interpreted as an index column
//! (`__index_level_0__`), matching pandas.

const std = @import("std");
const optimize = @import("optimize.zig");
const pyrandom = @import("pyrandom.zig");
const runtime_value = @import("runtime_value.zig");

const Allocator = std.mem.Allocator;
const Example = optimize.Example;
const Record = @import("value.zig").Record;
const Value = runtime_value.Value;

pub const LoadError = error{
    DatasetEmpty,
    DatasetGeneration,
    InvalidTrainSize,
    InvalidTestSize,
    TrainTestSizeOverflow,
    InvalidDatasetType,
    SampleOutOfRange,
    MissingField,
    InvalidJsonRow,
};

pub const Error = LoadError || Allocator.Error || error{FileNotFound};

/// pandas' default NA spellings (pandas._libs.parsers.STR_NA_VALUES).
const na_values = [_][]const u8{
    "",       "#N/A",    "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan",
    "1.#IND", "1.#QNAN", "<NA>",     "N/A", "NA",      "NULL",     "NaN",  "None",
    "n/a",    "nan",     "null",
};

fn isNa(text: []const u8) bool {
    for (na_values) |na| if (std.mem.eql(u8, text, na)) return true;
    return false;
}

fn isBoolLiteral(text: []const u8) ?bool {
    if (std.ascii.eqlIgnoreCase(text, "true")) return true;
    if (std.ascii.eqlIgnoreCase(text, "false")) return false;
    return null;
}

fn trimAscii(text: []const u8) []const u8 {
    return std.mem.trim(u8, text, " \t\n\r\x0b\x0c");
}

/// Python float() syntax on a whitespace-trimmed token: optional sign, digits
/// with at most one dot, optional exponent, or inf/infinity/nan words. No
/// underscores or hex, matching pandas' numeric inference.
fn parsePythonFloat(text: []const u8) ?f64 {
    const trimmed = trimAscii(text);
    if (trimmed.len == 0) return null;
    var rest = trimmed;
    if (rest[0] == '+' or rest[0] == '-') rest = rest[1..];
    if (rest.len == 0) return null;
    if (std.ascii.eqlIgnoreCase(rest, "inf") or std.ascii.eqlIgnoreCase(rest, "infinity")) {
        return if (trimmed[0] == '-') -std.math.inf(f64) else std.math.inf(f64);
    }
    if (std.ascii.eqlIgnoreCase(rest, "nan")) return std.math.nan(f64);
    var saw_digit = false;
    var saw_dot = false;
    var saw_exp = false;
    var idx: usize = 0;
    while (idx < rest.len) : (idx += 1) {
        const c = rest[idx];
        if (std.ascii.isDigit(c)) {
            saw_digit = true;
        } else if (c == '.' and !saw_dot and !saw_exp) {
            saw_dot = true;
        } else if ((c == 'e' or c == 'E') and saw_digit and !saw_exp) {
            saw_exp = true;
            saw_digit = false;
            if (idx + 1 < rest.len and (rest[idx + 1] == '+' or rest[idx + 1] == '-')) idx += 1;
            if (idx + 1 >= rest.len or !std.ascii.isDigit(rest[idx + 1])) return null;
        } else return null;
    }
    if (!saw_digit) return null;
    return std.fmt.parseFloat(f64, trimmed) catch null;
}

const IntParse = union(enum) {
    invalid,
    overflow,
    value: i64,
};

/// Whitespace-trimmed optional-sign ASCII digits, like pandas' integer
/// inference. Leading zeros are fine; underscores are not.
fn parsePandasInt(text: []const u8) IntParse {
    const trimmed = trimAscii(text);
    if (trimmed.len == 0) return .invalid;
    var rest = trimmed;
    const negative = rest[0] == '-';
    if (rest[0] == '+' or rest[0] == '-') rest = rest[1..];
    if (rest.len == 0) return .invalid;
    for (rest) |c| if (!std.ascii.isDigit(c)) return .invalid;
    const magnitude = std.fmt.parseInt(u64, rest, 10) catch return .overflow;
    if (!negative) {
        if (magnitude > std.math.maxInt(i64)) return .overflow;
        return .{ .value = @intCast(magnitude) };
    }
    if (magnitude > @as(u64, std.math.maxInt(i64)) + 1) return .overflow;
    if (magnitude == @as(u64, std.math.maxInt(i64)) + 1) return .{ .value = std.math.minInt(i64) };
    return .{ .value = -@as(i64, @intCast(magnitude)) };
}

const ColumnKind = enum { bool, integer, float, string };

const Cell = union(enum) {
    missing,
    text: []const u8,
};

const CsvRow = struct {
    cells: [][]const u8,
};

/// Python csv module scanning: comma-separated, double-quote quoting with ""
/// escapes, embedded newlines inside quotes, CRLF handling. Physical blank
/// lines are skipped like pandas does.
fn scanCsv(arena: Allocator, bytes: []const u8) Allocator.Error![]CsvRow {
    var rows: std.ArrayList(CsvRow) = .empty;
    var fields: std.ArrayList([]const u8) = .empty;
    var field: std.ArrayList(u8) = .empty;
    var idx: usize = 0;
    var in_quotes = false;
    var field_started = false;
    var row_has_content = false;

    while (idx < bytes.len) {
        const c = bytes[idx];
        if (in_quotes) {
            if (c == '"') {
                if (idx + 1 < bytes.len and bytes[idx + 1] == '"') {
                    try field.append(arena, '"');
                    idx += 2;
                    continue;
                }
                in_quotes = false;
                idx += 1;
                continue;
            }
            try field.append(arena, c);
            idx += 1;
            continue;
        }
        if (c == '"' and !field_started) {
            in_quotes = true;
            field_started = true;
            row_has_content = true;
            idx += 1;
            continue;
        }
        if (c == ',') {
            try fields.append(arena, try arena.dupe(u8, field.items));
            field.clearRetainingCapacity();
            field_started = false;
            row_has_content = true;
            idx += 1;
            continue;
        }
        if (c == '\n' or c == '\r') {
            if (c == '\r' and idx + 1 < bytes.len and bytes[idx + 1] == '\n') idx += 1;
            try fields.append(arena, try arena.dupe(u8, field.items));
            field.clearRetainingCapacity();
            field_started = false;
            idx += 1;
            const blank = fields.items.len == 1 and !row_has_content;
            if (!blank) {
                try rows.append(arena, .{ .cells = try arena.dupe([]const u8, fields.items) });
            }
            fields.clearRetainingCapacity();
            row_has_content = false;
            continue;
        }
        try field.append(arena, c);
        field_started = true;
        row_has_content = true;
        idx += 1;
    }
    if (field.items.len > 0 or fields.items.len > 0 or in_quotes) {
        try fields.append(arena, try arena.dupe(u8, field.items));
        try rows.append(arena, .{ .cells = try arena.dupe([]const u8, fields.items) });
    }
    return rows.items;
}

fn columnKind(cells: []const Cell) ColumnKind {
    var all_bool = true;
    var all_int = true;
    var all_numeric = true;
    var saw_value = false;
    for (cells) |cell| {
        const text = switch (cell) {
            .missing => continue,
            .text => |t| t,
        };
        saw_value = true;
        if (isBoolLiteral(text) == null) all_bool = false;
        if (parsePandasInt(text) != .value) all_int = false;
        if (parsePythonFloat(text) == null) all_numeric = false;
    }
    if (!saw_value) return .string;
    if (all_bool) return .bool;
    if (all_int) return .integer;
    if (all_numeric) return .float;
    return .string;
}

fn cellValue(arena: Allocator, kind: ColumnKind, cell: Cell) error{OutOfMemory}!Value {
    const text = switch (cell) {
        .missing => return .null,
        .text => |t| t,
    };
    return switch (kind) {
        .bool => .{ .bool = isBoolLiteral(text).? },
        .integer => .{ .integer = parsePandasInt(text).value },
        .float => .{ .float = parsePythonFloat(text).? },
        .string => .{ .string = try arena.dupe(u8, text) },
    };
}

pub const Size = union(enum) { float: f64, integer: usize };

pub const Split = struct {
    train: []Example,
    @"test": []Example,
};

pub const DataLoader = struct {
    pub fn init() DataLoader {
        return .{};
    }

    /// `DataLoader.from_csv(file_path, fields=None, input_keys=())`.
    pub fn fromCsv(
        self: DataLoader,
        arena: Allocator,
        io: std.Io,
        path: []const u8,
        fields: ?[]const []const u8,
        input_keys: []const []const u8,
    ) ![]Example {
        _ = self;
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, arena, .unlimited);
        if (bytes.len == 0) return error.DatasetGeneration;
        const scanned = try scanCsv(arena, bytes);
        if (scanned.len < 2) return error.DatasetEmpty;

        const header_raw = scanned[0].cells;
        const data_rows = scanned[1..];
        const width = header_raw.len;

        // pandas consumes a leading index column when the first data row
        // carries exactly one extra cell: values shift left and the consumed
        // cell never becomes a field, except for a lone data row where it
        // reappears as a trailing `__index_level_0__` column.
        const indexed = data_rows[0].cells.len == width + 1;
        const single_row_quirk = indexed and data_rows.len == 1;
        var names: std.ArrayList([]const u8) = .empty;
        for (header_raw) |h| try names.append(arena, h);
        if (single_row_quirk) try names.append(arena, "__index_level_0__");
        const column_count = names.items.len;

        var columns = try arena.alloc(std.ArrayList(Cell), column_count);
        for (columns) |*col| col.* = .empty;
        for (data_rows) |row| {
            var c: usize = 0;
            while (c < column_count) : (c += 1) {
                const is_quirk_col = single_row_quirk and c == column_count - 1;
                const source_index = if (is_quirk_col) 0 else if (indexed) c + 1 else c;
                const cell: Cell = if (source_index < row.cells.len and !isNa(row.cells[source_index]))
                    .{ .text = row.cells[source_index] }
                else
                    .missing;
                try columns[c].append(arena, cell);
            }
        }

        const kinds = try arena.alloc(ColumnKind, column_count);
        const missing = try arena.alloc(bool, column_count);
        for (columns, 0..) |col, c| {
            kinds[c] = columnKind(col.items);
            missing[c] = false;
            var overflow = false;
            for (col.items) |cell| {
                switch (cell) {
                    .missing => missing[c] = true,
                    .text => |text| {
                        if (parsePandasInt(text) == .overflow) overflow = true;
                    },
                }
            }
            // Integer columns widen to float when any cell is missing, and
            // digit-shaped values exceeding int64 abort the numeric load.
            if (kinds[c] == .integer and missing[c]) kinds[c] = .float;
            if ((kinds[c] == .integer or kinds[c] == .float) and overflow) return error.DatasetGeneration;
        }

        var selected: std.ArrayList(usize) = .empty;
        if (fields) |wanted| {
            for (wanted) |name| {
                var found: ?usize = null;
                for (names.items, 0..) |col_name, c| {
                    if (std.mem.eql(u8, col_name, name)) found = c;
                }
                try selected.append(arena, found orelse return error.MissingField);
            }
        } else {
            for (0..column_count) |c| try selected.append(arena, c);
        }

        const examples = try arena.alloc(Example, data_rows.len);
        for (data_rows, 0..) |_, r| {
            var record: Record = .empty;
            for (selected.items) |c| {
                const val = try cellValue(arena, kinds[c], columns[c].items[r]);
                try record.put(arena, names.items[c], val);
            }
            examples[r] = .{ .record = record, .input_keys = input_keys };
        }
        return examples;
    }

    /// `DataLoader.from_json(file_path, fields=None, input_keys=())`: JSON-lines
    /// rows with native types; keys absent from a row load as null.
    pub fn fromJson(
        self: DataLoader,
        arena: Allocator,
        io: std.Io,
        path: []const u8,
        fields: ?[]const []const u8,
        input_keys: []const []const u8,
    ) ![]Example {
        _ = self;
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, arena, .unlimited);
        var rows: std.ArrayList(Value) = .empty;
        var keys: std.ArrayList([]const u8) = .empty;
        var it = std.mem.splitScalar(u8, bytes, '\n');
        while (it.next()) |line_raw| {
            const line = std.mem.trimEnd(u8, line_raw, "\r");
            if (trimAscii(line).len == 0) continue;
            const parsed = std.json.parseFromSliceLeaky(Value, arena, line, .{}) catch return error.InvalidJsonRow;
            if (parsed != .object) return error.InvalidJsonRow;
            var obj_it = parsed.object.iterator();
            while (obj_it.next()) |entry| {
                var known = false;
                for (keys.items) |k| {
                    if (std.mem.eql(u8, k, entry.key_ptr.*)) known = true;
                }
                if (!known) try keys.append(arena, entry.key_ptr.*);
            }
            try rows.append(arena, parsed);
        }
        if (rows.items.len == 0) return error.DatasetEmpty;

        var selected: std.ArrayList([]const u8) = .empty;
        if (fields) |wanted| {
            for (wanted) |name| {
                var known = false;
                for (keys.items) |k| {
                    if (std.mem.eql(u8, k, name)) known = true;
                }
                if (!known) return error.MissingField;
                try selected.append(arena, name);
            }
        } else {
            for (keys.items) |k| try selected.append(arena, k);
        }

        const examples = try arena.alloc(Example, rows.items.len);
        for (rows.items, 0..) |row, r| {
            var record: Record = .empty;
            for (selected.items) |name| {
                const val = row.object.get(name) orelse Value.null;
                try record.put(arena, name, val);
            }
            examples[r] = .{ .record = record, .input_keys = input_keys };
        }
        return examples;
    }

    /// `DataLoader.sample(dataset, n)`: CPython `random.sample` selection order.
    pub fn sample(
        self: DataLoader,
        arena: Allocator,
        dataset: []const Example,
        n: usize,
        rng: *pyrandom.Random,
    ) ![]Example {
        _ = self;
        if (n > dataset.len) return error.SampleOutOfRange;
        const out = try arena.alloc(usize, n);
        const scratch = try arena.alloc(usize, dataset.len);
        rng.sampleIndices(dataset.len, out, scratch);
        const result = try arena.alloc(Example, n);
        for (out, 0..) |src, i| result[i] = dataset[src];
        return result;
    }

    /// `DataLoader.train_test_split(dataset, train_size, test_size)` with
    /// CPython shuffle order and exact sizing validation.
    pub fn trainTestSplit(
        self: DataLoader,
        arena: Allocator,
        dataset: []const Example,
        train_size: ?Size,
        test_size: ?Size,
        rng: *pyrandom.Random,
    ) (LoadError || Allocator.Error)!Split {
        _ = self;
        const shuffled = try arena.alloc(Example, dataset.len);
        @memcpy(shuffled, dataset);
        rng.shuffle(Example, shuffled);

        const train_end: usize = if (train_size) |ts| switch (ts) {
            .float => |f| blk: {
                if (!(f > 0 and f < 1)) return error.InvalidTrainSize;
                break :blk @intFromFloat(@as(f64, @floatFromInt(dataset.len)) * f);
            },
            .integer => |n| n,
        } else @intFromFloat(@as(f64, @floatFromInt(dataset.len)) * 0.75);

        var test_end: usize = undefined;
        if (test_size) |ts| {
            test_end = switch (ts) {
                .float => |f| blk: {
                    if (!(f > 0 and f < 1)) return error.InvalidTestSize;
                    break :blk @intFromFloat(@as(f64, @floatFromInt(dataset.len)) * f);
                },
                .integer => |n| n,
            };
            if (train_end + test_end > dataset.len) return error.TrainTestSizeOverflow;
        } else {
            test_end = if (train_end > dataset.len) 0 else dataset.len - train_end;
        }

        const train_len = @min(train_end, shuffled.len);
        const test_len = @min(train_end + test_end, shuffled.len);
        return .{
            .train = shuffled[0..train_len],
            .@"test" = shuffled[train_len..test_len],
        };
    }
};
