#!/usr/bin/env python3
"""Differential oracle for dspy.datasets.DataLoader CSV/JSON loading, sampling
and train/test splitting against DSZig (src/dataloader.zig)."""

import json
import os
import pathlib
import random
import subprocess
import sys
import tempfile

from dspy.datasets import DataLoader


def tagged(value):
    if value is None:
        return {"t": "null"}
    if isinstance(value, bool):
        return {"t": "bool", "v": value}
    if isinstance(value, int):
        return {"t": "int", "v": value}
    if isinstance(value, float):
        return {"t": "float", "v": repr(value)}
    if isinstance(value, str):
        return {"t": "str", "v": value}
    if isinstance(value, list):
        return {"t": "list", "v": [tagged(v) for v in value]}
    if isinstance(value, dict):
        return {"t": "dict", "v": {k: tagged(v) for k, v in value.items()}}
    return {"t": type(value).__name__, "v": repr(value)}


def rows_of(examples):
    return [
        {
            "fields": {k: tagged(v) for k, v in ex._store.items()},
            "input_keys": sorted(ex._input_keys) if ex._input_keys else [],
        }
        for ex in examples
    ]


CSVS = {
    "basic.csv": "question,answer,score,ratio,flag\nwhat is 2+2?,4,10,0.5,true\nwhat is 3+3?,6,20,1.5,false\nempty,,7,,x\n",
    "types.csv": "i,f,b,s\n4,1.5,true,abc\n7,2.0,false,def\n",
    "mixed.csv": "x\n4\nabc\n",
    "floatint.csv": "x\n4\n1.5\n",
    "sci.csv": "x\n1e5\n",
    "boolcase.csv": "x\nTrue\ntrue\nFALSE\n",
    "zeroone.csv": "x\n0\n1\n",
    "boolint.csv": "x\nTrue\n1\n",
    "zeropad.csv": "x\n007\n",
    "quoted.csv": 'x,y\n"a,b",2\n"say ""hi""",3\n',
    "multiline.csv": 'x,y\n"line1\nline2",2\n',
    "missing.csv": "x,y\n1\n",
    "intna.csv": "x,y\n4,1\n,2\n7,3\n",
    "boolna.csv": "x,y\ntrue,1\n,2\nfalse,3\n",
    "na_variants.csv": "x\nN/A\nNULL\nNone\ntrue\nNaN\n",
    "blanklines.csv": "x,y\n1,2\n\n3,4\n",
    "crlf.csv": "a,b\r\n1,2\r\n",
    "ws.csv": "x,y\n 5 ,2\n",
    "strws.csv": "x,y\n hello ,2\n",
    "inf.csv": "x\ninf\n-infinity\nInfinity\n",
    "overflow.csv": "x\n99999999999999999999\n",
    "index.csv": "a,b\n1,2,3\n4,5,6\n",
    "underscore.csv": "x\n1_000\n",
    "big.csv": "v\n" + "\n".join(str(i) for i in range(20)) + "\n",
    "indexone.csv": "a,b\n1,2,3\n",
    "ragged.csv": "a,b\n1,2,3\n4,5\n",
}

JSONS = {
    "basic.json": '{"question": "q1", "answer": 4, "tags": ["a", "b"], "meta": {"x": 1}, "f": 2.5, "n": null, "b": true}\n{"question": "q2", "answer": null}\n',
    "floats.json": '{"a": 1.0, "b": 2.50, "c": 3}\n',
}

ERROR_MESSAGES = {
    "FileNotFound": "FileNotFoundError: Unable to find '{path}'",
    "DatasetEmpty": 'ValueError: Instruction "train" corresponds to no data!',
    "DatasetGeneration": "DatasetGenerationError: An error occurred while generating the dataset",
    "SampleOutOfRange": "ValueError: Sample larger than population or is negative",
}


def outcome(fn):
    try:
        return {"value": fn()}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def build_cases(fixtures):
    dl = DataLoader()
    cases = []
    for name, content in sorted(CSVS.items()):
        path = fixtures / name
        for label, fields in [("all", None), ("sel", None)]:
            pass

        def load(path=path, name=name):
            return rows_of(dl.from_csv(str(path), input_keys=()))

        cases.append({
            "name": "csv",
            "file": name,
            "input_keys": [],
            "expected": outcome(load),
        })

    # input keys and field selection on the basic fixture
    basic = fixtures / "basic.csv"
    cases.append({
        "name": "csv",
        "file": "basic.csv",
        "fields": ["answer", "score"],
        "input_keys": ["question"],
        "expected": outcome(lambda: rows_of(dl.from_csv(str(basic), fields=["answer", "score"], input_keys=("question",)))),
    })
    cases.append({
        "name": "csv",
        "file": "basic.csv",
        "fields": ["zzz"],
        "input_keys": [],
        "expected": outcome(lambda: rows_of(dl.from_csv(str(basic), fields=["zzz"]))),
    })
    cases.append({
        "name": "csv-missing-file",
        "file": "missing-file-does-not-exist.csv",
        "input_keys": [],
        "expected": outcome(lambda: rows_of(dl.from_csv(str(fixtures / "missing-file-does-not-exist.csv")))),
    })
    cases.append({
        "name": "csv-empty-file",
        "file": "empty.csv",
        "input_keys": [],
        "expected": outcome(lambda: rows_of(dl.from_csv(str(fixtures / "empty.csv")))),
    })

    for name in sorted(JSONS):
        path = fixtures / name
        cases.append({
            "name": "json",
            "file": name,
            "input_keys": ["question"],
            "expected": outcome(lambda path=path: rows_of(dl.from_json(str(path), input_keys=("question",)))),
        })

    # sample and split ordering on the big fixture
    big_path = fixtures / "big.csv"
    big = dl.from_csv(str(big_path))
    for seed in [0, 7, 42]:
        random.seed(seed)
        sampled = dl.sample(big, 5)
        cases.append({
            "name": "sample",
            "seed": seed,
            "n": 5,
            "dataset": "big.csv",
            "expected": {"value": rows_of(sampled)},
        })
        random.seed(seed)
        split = dl.train_test_split(big, train_size=0.75)
        cases.append({
            "name": "split",
            "seed": seed,
            "dataset": "big.csv",
            "train_size": {"float": 0.75},
            "test_size": None,
            "expected": {"value": {"train": rows_of(split["train"]), "test": rows_of(split["test"])}},
        })
    random.seed(3)
    split = dl.train_test_split(big, train_size=5, test_size=3)
    cases.append({
        "name": "split",
        "seed": 3,
        "dataset": "big.csv",
        "train_size": {"int": 5},
        "test_size": {"int": 3},
        "expected": {"value": {"train": rows_of(split["train"]), "test": rows_of(split["test"])}},
    })
    for kw, tag in [
        (dict(train_size=0.0), {"float": 0.0}),
        (dict(train_size=1.5), {"float": 1.5}),
    ]:
        cases.append({
            "name": "split",
            "seed": 3,
            "dataset": "big.csv",
            "train_size": tag,
            "test_size": None,
            "expected": outcome(lambda kw=kw: dl.train_test_split(big, **kw)),
        })
    cases.append({
        "name": "split",
        "seed": 3,
        "dataset": "big.csv",
        "train_size": {"int": 3},
        "test_size": {"int": 99},
        "expected": outcome(lambda: dl.train_test_split(big, train_size=3, test_size=99)),
    })
    cases.append({
        "name": "sample",
        "seed": 0,
        "n": 99,
        "dataset": "big.csv",
        "expected": outcome(lambda: dl.sample(big, 99)),
    })
    return cases


def corrupt(cases):
    for case in cases:
        if case["name"] == "csv" and "error" not in case["expected"] and case.get("file") == "types.csv":
            case["fixture_override"] = "i,f,b,s\n4,1.5,maybe,abc\n"
            return True
    return False


def main():
    negative = "--negative" in sys.argv
    argv = [arg for arg in sys.argv if arg != "--negative"]
    if len(argv) != 2:
        print("usage: dataloader_oracle.py <zig consumer> [--negative]", file=sys.stderr)
        return 2
    consumer = argv[1]

    with tempfile.TemporaryDirectory() as tmp:
        fixtures = pathlib.Path(tmp) / "fixtures"
        fixtures.mkdir()
        for name, content in {**CSVS, **JSONS}.items():
            (fixtures / name).write_text(content)
        (fixtures / "empty.csv").write_text("")

        # Python reads fixtures through paths relative to the fixture dir; the
        # consumer does the same, so FileNotFoundError messages match exactly.
        cwd = os.getcwd()
        os.chdir(fixtures)
        try:
            cases = build_cases(fixtures)
        finally:
            os.chdir(cwd)

        # Normalize fixture paths to the relative filenames both sides use.
        payload = {
            "fixtures": {**CSVS, **JSONS, "empty.csv": ""},
            "cases": cases,
        }
        text = json.dumps(payload).replace(str(fixtures) + "/", "")
        if negative:
            cases_obj = json.loads(text)
            if not corrupt(cases_obj["cases"]):
                print("error: negative-control setup found no success case to corrupt", file=sys.stderr)
                return 2
            text = json.dumps(cases_obj)

        case_file = pathlib.Path(tmp) / "cases.json"
        case_file.write_text(text)
        result = subprocess.run([consumer, str(case_file)], capture_output=True, text=True, cwd=fixtures)

    if negative:
        if result.returncode == 0:
            print("error: dataloader oracle negative control unexpectedly passed")
            return 1
        print("ok: dataloader oracle negative control rejected corrupted input")
        return 0
    if result.returncode != 0:
        sys.stdout.write(result.stdout)
        sys.stderr.write(result.stderr[-2000:])
        print("error: dataloader oracle mismatch")
        return 1
    print("ok: dataloader oracle cases match DSPy exactly")
    return 0


if __name__ == "__main__":
    sys.exit(main())
