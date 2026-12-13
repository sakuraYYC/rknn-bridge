"""Privacy, leakage, native adapter format, gates and replay. No weight download or SDK."""

import json
import threading
from contextlib import contextmanager
from copy import deepcopy

import numpy as np
import pytest

from rknn_bridge import cli, sdk_tune
from rknn_bridge.fingerprints import file_digest
from rknn_bridge.json_input import canonical_digest, read_json
from rknn_bridge.learning import (
    benchmark,
    corpus,
    evaluation,
    features,
    guide,
    head,
    insights,
    rounds,
    runtime,
    samples,
    selection,
)
from rknn_bridge.learning.pool import Pool
from rknn_bridge.learning.store import Store
from rknn_bridge.studio import review
from rknn_bridge.studio.files import atomic
from rknn_bridge.study import KIND, validate_study


def study(i=0):
    scale = 0.01 + i * 0.0001
    groups = [
        {"name": f"原始名字{i}_{j}", "layers": [f"secret_layer_{i}_{j}/{op}"]}
        for j, op in enumerate(("act", "mm", "int8"))
    ]
    rows = []
    for j, indices in enumerate([[], [0], [1], [2], [0, 1], [0, 2], [1, 2]]):
        rmse = scale * (0.6 if indices == [1, 2] else 1.0)
        rows.append(
            {
                "id": f"T{j:02d}",
                "groups": indices,
                "elapsed_ms": 1,
                "bytes": 100 + j,
                "rmse": {"private_output": rmse},
            }
        )
    return {
        "kind": KIND,
        "schema_version": 1,
        "target": "rk3588",
        "sdk_version": "2.5.0",
        "strategy": "sensitivity",
        "budget": 7,
        "model_sha256": canonical_digest(["m", i]),
        "resize": False,
        "groups": groups,
        "trials": rows,
        "splits": {
            p: {"sha256": canonical_digest([p, i]), "rows": 2} for p in ("calibration", "validation")
        },
        "confirmation": None,
        "limits": {"rmse": {"private_output": 0.2}, "fp16_groups": 2, "bytes": None},
    }


def example(i):
    return samples.observation(study(i))


def batch(start=0, n=10):
    return [("check" if i >= start + n else "train", example(i)) for i in range(start, start + 2 * n)]


def test_inputs_no_pair_outcome_text_or_holdout_in_prompt():
    src = study()
    data = samples.observation(src)
    prefix = samples.predict_inputs(src["groups"], src["trials"])
    measured = list(samples.pairs(data))
    assert [e.label for e in measured] == [0, 0, 1]
    assert measured[-1].gain == pytest.approx(0.4)
    assert all(e.label is None and e.gain is None for e in prefix)
    src["trials"][-1]["rmse"]["private_output"] = 0.5
    src["splits"]["holdout"] = {"sha256": "a" * 64, "rows": 10}
    src.update(
        budget=8,
        confirmation={
            "id": "T00",
            "validation": {"private_output": 1.0},
            "holdout": {"private_output": 2.0},
            "bytes": 999,
        },
    )
    altered = samples.observation(src)
    assert [e.label for e in samples.pairs(altered)] == [0, 0, 0]
    assert [e.prompt for e in prefix] == [e.prompt for e in samples.pairs(altered)]
    src["confirmation"]["holdout"]["private_output"] = 999.0
    assert altered == samples.observation(src)
    payload = json.dumps(altered, ensure_ascii=False) + "".join(e.prompt for e in measured)
    for name in ("secret_layer", "原始名字", "private_output", "a" * 64, "holdout", "confirmation"):
        assert name not in payload


def test_relative_gain_across_outputs_and_label_boundary():
    d = example(0)
    for row in d["trials"]:
        row["rmse"].append(10.0)
    d["limits"]["rmse"].append(None)
    assert list(samples.pairs(samples.validate(d)))[-1].label == 0
    d["trials"][-1]["rmse"][-1] = 8.0
    assert list(samples.pairs(d))[-1].label == 1
    d["trials"][1]["rmse"] = [0.0, 0.0]
    assert [e.pair for e in samples.pairs(d)] == [(1, 2)]


@pytest.mark.parametrize(
    "bad",
    [
        {"schema_version": True},
        {"sdk_version": "2.3.0"},
        {"target": "rk3566"},
        {"caption": "anything"},
        {"model": "a" * 65},
        {"groups": [{"count": 1, "ops": ["path"]}] * 3},
        {"inputs": ["a" * 64] * 2},
        {"limits": {"rmse": [None], "fp16_groups": 2, "bytes": None}},
    ],
)
def test_strict_summary_schema(bad):
    with pytest.raises(ValueError):
        samples.validate({**example(0), **bad})


@pytest.mark.parametrize("value", [0.0, float("inf"), float("nan"), -1.0, True, 1e-50])
def test_zero_and_non_finite_measurements_not_usable(value):
    src = study()
    src["trials"][0]["rmse"]["private_output"] = value
    with pytest.raises(ValueError):
        samples.observation(src)


def test_failed_or_missing_trials_do_not_become_false_negatives():
    src = study()
    for t in src["trials"][4:]:
        del t["rmse"], t["bytes"]
        t.update(error="RuntimeError")
    d = samples.observation(src)
    assert all(e.label is None for e in samples.pairs(d))
    with pytest.raises(ValueError, match="实测"):
        corpus.extend(corpus.empty(), [("train", d)])


@pytest.mark.parametrize("key", ["model", "calibration", "validation", "inputs", "prompt"])
def test_reject_leakage_by_graph_data_or_identical_prompt(key):
    a, b = example(1), example(2)
    if key == "inputs":
        a["inputs"] = ["1" * 64, "2" * 64]
        b["inputs"] = ["2" * 64, "3" * 64]
    elif key == "prompt":
        b["trials"] = a["trials"]
    else:
        b[key] = a[key]
    with pytest.raises(ValueError, match="共享|相同的提示"):
        corpus.extend(corpus.empty(), [("train", a), ("check", b)])


def test_transitive_scope_cannot_create_a_new_retest():
    a, b, c = example(1), example(2), example(3)
    b["model"] = a["model"]
    c["calibration"] = b["calibration"]
    _, check = corpus.split(corpus.extend(corpus.empty(), [("check", d) for d in (a, b, c)]))
    assert check.components == 1
    assert not rounds.fresh_ids(check, [canonical_digest(a)])


def test_repeated_prompt_and_its_descendants_are_not_new_retests():
    a, b, c, unrelated = [example(i) for i in range(4)]
    b["trials"] = a["trials"]
    c["validation"] = b["validation"]
    _, check = corpus.split(corpus.extend(corpus.empty(), [("check", d) for d in (a, b, c, unrelated)]))
    assert rounds.fresh_ids(check, [canonical_digest(a)]) == [canonical_digest(unrelated)]


def test_inputs_exact_and_no_path_updates(tmp_path):
    st = Store(tmp_path / "db")
    assert st.add(batch()) == {"train": 30, "check": 30}
    before = st.index.read_bytes()
    assert st.add(batch()) == {"train": 0, "check": 0}
    with pytest.raises(ValueError):
        st.add([("train", example(100)), ("check", example(0))])
    assert st.index.read_bytes() == before
    assert st.add([("auto", example(0))]) == {"train": 0, "check": 0}
    with pytest.raises(ValueError):
        st.switch("../arbitrary")
    assert not st.current()
    with st._writer(), pytest.raises(ValueError, match="正在写入"):
        st.add(batch())


def test_same_experiment_conflicting_labels_must_fail():
    a, b = example(7), example(7)
    b["trials"][-1]["rmse"][0] *= 2
    with pytest.raises(ValueError, match="冲突"):
        corpus.extend(corpus.empty(), [("train", a), ("train", b)])


def test_training_optimization_and_real_binary_head_format(tmp_path):
    X = np.zeros((10, runtime.WIDTH))
    X[:, 1] = 10.0
    X[:, 2] = np.arange(10) - 4.5
    y = [0] * 5 + [1] * 5
    z = np.ones(10)
    delta, history = head.fit(
        X, z, y, ranking=0.5, contrasts=[(i, j) for i in range(5, 10) for j in range(5)]
    )
    assert history["trained"]["log_loss"] < history["base"]["log_loss"]
    path = tmp_path / "pair.gguf"
    binary = head.encode(delta)
    path.write_bytes(binary)
    assert binary[:8] == b"GGUF\x03\0\0\0"
    assert b"output.weight.lora_a" in binary and b"output.weight.lora_b" in binary
    loaded = head.decode(path, file_digest(path))
    assert np.array_equal(delta, loaded)
    assert np.all((z + X @ loaded >= 0) == y)
    a = np.frombuffer(binary, dtype="<f2", count=head.LANES * runtime.WIDTH, offset=len(head._header()))
    b = np.frombuffer(binary[-head.LANES * runtime.VOCAB * 2 :], dtype="<f2").reshape(
        runtime.VOCAB, head.LANES
    )
    assert not a[runtime.WIDTH :].any() and np.count_nonzero(b) == 2
    assert b[runtime.YES, 0] == 0.5 and b[runtime.NO, 0] == -0.5
    path.write_bytes(binary[:-1] + b"\1")
    with pytest.raises(ValueError, match="双词元"):
        head.decode(path, file_digest(path))


def test_invalid_contrasts_or_bad_training_data():
    X = np.ones((4, runtime.WIDTH))
    y = [1, 0, 1, 0]
    with pytest.raises(ValueError, match="差异"):
        head.fit(X, np.ones(4), y)
    X[0, 0] = 0
    with pytest.raises(ValueError, match="排序"):
        head.fit(X, np.ones(4), y, ranking=0.4, contrasts=[(1, 2)])
    with pytest.raises(ValueError):
        head.fit(X, np.ones(4), [1] * 4)


def test_training_cv_never_selects_unacceptable_tradeoffs():
    options = [
        {"weight": 0.0, "balanced_accuracy": 0.8, "log_loss": 0.4, "hits": 12},
        {"weight": 0.25, "balanced_accuracy": 0.79, "log_loss": 0.41, "hits": 13},
        {"weight": 0.5, "balanced_accuracy": 0.77, "log_loss": 0.39, "hits": 20},
        {"weight": 0.75, "balanced_accuracy": 0.84, "log_loss": 0.44, "hits": 19},
    ]
    assert selection.choose(options) == 0.25


class TestEngine:
    __test__ = False

    def __init__(self, tmp_path):
        self.model = tmp_path / "test_model"
        self.model.write_bytes(b"fixed")
        self.opens = []
        self.closed = 0
        self.prompts = []

    def signature(self):
        return "b" * 64

    def verify(self, cancel=None):
        runtime.interrupted(cancel)
        return self.signature()

    @contextmanager
    def open(self, *, embeddings=False, adapter=None, cancel=None):
        self.opens.append((embeddings, bool(adapter)))
        self.embeddings = embeddings
        self.cancel = cancel
        self.delta = head.decode(adapter, file_digest(adapter)) if adapter else np.zeros(runtime.WIDTH)
        try:
            yield self
        finally:
            self.closed += 1

    def features(self, prompts):
        rows = np.zeros((len(prompts), runtime.WIDTH), dtype=np.float32)
        rows[:, 0] = 10.0
        for i, prompt in enumerate(prompts):
            rows[i, 1] = 3.0 if "mm，" in prompt and "int，" in prompt else -3.0
        return rows

    def logit(self, prompt):
        runtime.interrupted(self.cancel)
        self.prompts.append(prompt)
        return float(-1.0 + self.features([prompt])[0] @ self.delta)


@pytest.fixture
def trained(tmp_path):
    store = Store(tmp_path / "learning")
    store.add(batch())
    engine = TestEngine(tmp_path)
    version = store.train(engine=engine)
    assert not store.current()
    store.switch(version)
    return store, engine, version


def test_training_end_to_end_and_guards(trained):
    st, engine, version = trained
    r = st.checked(version)
    assert r["evaluation"]["passed"] and r["training"]["selection"]["folds"] == 5
    assert len(engine.opens) == engine.closed == 4
    assert engine.opens == [(True, False), (False, False), (False, False), (False, True)]
    assert {e.prompt for i in range(10) for e in samples.pairs(example(i))} == set(engine.prompts[:30])
    assert len(list((st.root / "cache").glob("*.bin"))) == 30
    assert st.retest(version, engine=engine)["reproduced"]
    assert engine.opens[-2:] == [(False, False), (False, True)]
    with pytest.raises(ValueError, match="没有新的"):
        st.train(engine=engine)
    st.add([("train", example(22))])
    with pytest.raises(ValueError, match="新的独立复测"):
        st.train(engine=engine)
    assert st.current()[0] == version
    st.switch("")
    assert st.current() is None
    st.switch(version)
    assert st.current()[0] == version


def test_review_uses_the_frozen_scope_not_current_data(trained):
    st, engine, version = trained
    original = st.review(version)
    assert original["models"] == 10
    assert original["comparison"]["sensitivity"]["gained"] == 10
    assert "previous" not in original["comparison"]
    assert all(r["choices"]["candidate"]["pair"] == [1, 2] for r in original["rows"])
    assert all(r["best_gain"]["gain"] == pytest.approx(0.4) for r in original["rows"])
    assert not any(word in json.dumps(original) for word in ("secret", "prompt", "private_output"))
    with pytest.raises(ValueError, match="范围"):
        st.review(version, "train")
    st.add(batch(40))
    second = st.train(engine=engine)
    assert st.review(version) == original
    assert st.review(second)["models"] == 20
    fresh = st.review(second, "fresh")
    assert fresh["models"] == 10
    assert not {r["model_sha256"] for r in fresh["rows"]} & {r["model_sha256"] for r in original["rows"]}
    assert fresh["comparison"]["previous"]["both"] == 10


def test_historical_regression_hidden_by_overall_gain(trained, monkeypatch, capsys):
    st, engine, first = trained
    before = st.review(first, "history")
    old = set(st.checked(first)["scores"])
    st.add(batch(40))

    def measured(_, check, arms, *args):
        assert set(arms) == {"base", "previous", "candidate"}
        # Lose one old hit, gain two new hits. Both existing gates should pass.
        positive = {k for k, e in check.examples.items() if e.label}
        previous = positive - set(sorted(positive - old)[:2])
        candidate = positive - set(sorted(positive & old)[:1])
        return {
            key: {
                "base": -1.0,
                "previous": 1.0 if key in previous else -1.0,
                "candidate": 3.0 if key in candidate else -3.0,
            }
            for key in check.examples
        }

    monkeypatch.setattr(evaluation, "measure", measured)
    second = st.train(engine=engine)
    assert st.checked(second)["evaluation"]["passed"]
    assert st.review(first, "history") == before
    assert before["reference"] == "base" and before["regressed"] == []
    report = st.review(second, "history")
    assert report["reference"] == "previous" and report["parent"] == first
    assert report["regressed"] == [1] and report["unassigned_records"] == 0
    previous, latest = report["batches"]
    assert previous["source"] == first and previous["delta"] == -1
    assert previous["comparison"]["previous"] == {"both": 9, "neither": 0, "gained": 0, "lost": 1}
    assert latest["source"] == second and latest["delta"] == 2
    assert previous["metrics"]["candidate"]["balanced_accuracy"] == pytest.approx(0.95)
    assert latest["rows"] == st.review(second, "fresh")["rows"]
    assert not any(word in json.dumps(report) for word in ("secret", "prompt", "private_output"))
    assert cli.main(["learn", "--store", str(st.root), "activate", second, "--protect-history"]) == 3
    outcome = json.loads(capsys.readouterr().out)
    assert outcome["active"] == first and "第 1 批" in outcome["reason"]
    assert st.current()[0] == first
    st.switch(second)
    assert st.current()[0] == second
    assert st.review(second, "history") == report


def test_history_protection_checks_reference_and_all_source_files(trained):
    st, engine, first = trained
    st.add(batch(40))
    second = st.train(engine=engine)
    assert st.checked(second)["evaluation"]["passed"]
    st.switch("")
    with pytest.raises(ValueError, match="不匹配"):
        st.switch(second, protect_history=True)
    assert not st.current()
    st.switch(first, protect_history=True)
    with pytest.raises(ValueError, match="布尔"):
        st.switch(second, protect_history="false")
    path = st.root / "runs" / first / "report.json"
    raw = path.read_bytes()
    path.write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="指纹"):
        st.switch(second, protect_history=True)
    assert st.read()["active"] == first
    path.write_bytes(raw)
    st.switch(second, protect_history=True)
    assert st.current()[0] == second


def test_unassigned_related_records_are_not_double_counted(trained):
    st, engine, first = trained
    linked = example(82)
    linked["model"] = example(12)["model"]
    st.add([("check", linked), *batch(40)])
    second = st.train(engine=engine)
    result = st.review(second, "history")
    assert result["unassigned_records"] == 1
    assert [b["models"] for b in result["batches"]] == [10, 10]
    r = st.checked(second)
    with pytest.raises(ValueError, match="重叠"):
        insights.history(st.read()["dataset"], r, [(first, r["fresh"]), (second, r["fresh"])])
    with pytest.raises(ValueError, match="不一致"):
        insights.history(st.read()["dataset"], r, [])


def test_readiness_tracks_remaining_fresh_and_training_requirements(trained):
    st, _, _ = trained
    st.configure({"collect": True, "auto_train": True, "minimum": 8})
    st.add([("train", example(40)), ("check", example(41))])
    need = st.status()["requirements"]
    assert need["pending"]["pairs"] == {"count": 3, "minimum": 8, "missing": 5}
    assert need["fresh"]["pairs"]["missing"] == 21
    assert need["fresh"]["positive"]["missing"] == 4
    assert need["policy"]["models"]["missing"] == 3
    assert need["policy"]["covered"]["missing"] == 0
    assert not any(v["missing"] for v in need["train"].values())


def test_workbench_retests_without_switching_and_refreshes_active_receipt(trained, monkeypatch):
    import time

    from rknn_bridge.learning.service import Learning
    from rknn_bridge.studio.workspace import Workspace

    st, engine, version = trained
    monkeypatch.setenv("RKNN_LEARN_HOME", str(st.root))
    monkeypatch.setattr(runtime.Runtime, "locate", lambda: engine)
    with Workspace(st.root.parent / "ws") as space:
        learning = Learning(space)
        try:
            before = st.index.read_bytes()
            assert learning.post("retest", {"version": version}) == {"queued": True}
            deadline = time.monotonic() + 8
            while learning.busy and time.monotonic() < deadline:
                time.sleep(0.02)
            result = learning.view()["activity"]
            assert result["reproduced"] and result["scores"]["candidate"]["flips"] == 0
            assert st.index.read_bytes() == before and st.current()[0] == version
            path = st.root / "runs" / version / "adapter.gguf"
            original = path.read_bytes()
            path.write_bytes(original[:-1])
            assert learning.view()["unreadable"] == [version]
            with pytest.raises(ValueError):
                learning.post("retest", {"version": version})
            path.write_bytes(original)
            assert learning.view()["unreadable"] == []
        finally:
            learning.close()


def test_failure_does_not_publish_or_replace_an_accepted_model(trained):
    st, engine, version = trained
    st.add(batch(100))
    cancel = threading.Event()

    def log(phase, i, n):
        if phase == "candidate":
            cancel.set()

    with pytest.raises(runtime.Cancelled):
        st.train(engine=engine, progress=log, cancel=cancel)
    assert engine.closed == len(engine.opens)
    assert st.current()[0] == version and len(st.status()["versions"]) == 1
    retry = st.train(engine=engine)
    assert st.checked(retry)["parent"] == version and st.current()[0] == version
    assert st.checked(retry)["evaluation"]["fresh"]["metrics"]["candidate"]["cases"] == 30


@pytest.mark.parametrize("mutate", ["adapter.gguf", "report.json", "catalog.json"])
def test_receipt_corruption_stops_use(trained, mutate):
    st, _, version = trained
    path = st.root / "runs" / version / mutate
    if mutate == "catalog.json":
        state = st.read()
        next(iter(state["dataset"]["train"].values()))["model"] = "b" * 64
        atomic(st.index, state)
    elif mutate == "adapter.gguf":
        path.write_bytes(path.read_bytes()[:-1] + b"\1")
    else:
        report = read_json(path)
        report["evaluation"]["passed"] = False
        atomic(path, report)
    with pytest.raises(ValueError):
        st.current()
    with pytest.raises(ValueError):
        st.review(version)


def test_activation_cache_bound_to_prompt_and_engine(tmp_path):
    engine = TestEngine(tmp_path)
    directory = tmp_path / "cache"

    def get():
        return features.training_inputs(
            directory, engine, engine.signature(), list(samples.pairs(example(0))), lambda *_: None, None
        )

    before = get()
    assert len(engine.opens) == 2
    item = next(directory.iterdir())
    item.write_bytes(item.read_bytes()[:-1] + b"\xff")
    assert all(np.array_equal(a, b) for a, b in zip(before, get(), strict=True))
    assert len(engine.opens) == 4
    get()
    assert len(engine.opens) == 4


def test_two_round_public_case_recomputed_not_trusted():
    actual = benchmark.prospective()
    assert (actual["models"], actual["control"], actual["guided"], actual["budget"]) == (28, 5, 14, 168)
    assert (actual["better"], actual["worse"], actual["equal"]) == (18, 3, 7)
    case = benchmark.replay()
    first, second = case["rounds"]
    a, b = benchmark.history()
    assert a["passed"] and not b["passed"]
    assert a["overall"]["first_pair"]["hits"] == {"sensitivity": 7, "base": 4, "candidate": 15}
    assert b["overall"]["passed"] and not b["fresh"]["passed"]
    assert (
        b["fresh"]["first_pair"]["hits"]["previous"] == 15
        and b["fresh"]["first_pair"]["hits"]["candidate"] == 13
    )
    tampered = deepcopy(second)
    tampered["evaluation"]["passed"] = True
    with pytest.raises(ValueError, match="逐条复测"):
        rounds.verify(case["observations"], tampered, first["data"]["check"])
    tampered["scores"].popitem()
    with pytest.raises(ValueError, match="覆盖"):
        rounds.verify(case["observations"], tampered, first["data"]["check"])


def test_guidance_uses_only_prefix_and_replays_actual_choice(trained):
    st, engine, version = trained
    src = study(45)
    request = guide.prefix(src)
    before = len(engine.opens)
    pool = Pool()
    try:
        for _ in range(2):
            proposal = guide.suggest(st, request, engine=engine, pool=pool)
        assert len(engine.opens) == before + 1 and engine.closed == before and pool.loads == 1
    finally:
        pool.release()
    assert engine.closed == len(engine.opens)
    assert proposal["version"] == version
    assert proposal["chosen"] == [1, 2] and proposal["default"] == [0, 1]
    src["guidance"] = proposal
    with pytest.raises(ValueError, match="编译次序"):
        validate_study(src)
    src["trials"][4], src["trials"][6] = src["trials"][6], src["trials"][4]
    for i, t in enumerate(src["trials"]):
        t["id"] = f"T{i:02d}"
    checked = validate_study(src)
    assert guide.outcome(checked)["benefit"] == 1
    message = review._answer("priority", "", None, {}, None, None, checked)
    assert "T04" in message and "40.00%" in message and version[:8] in message
    src["trials"][2]["bytes"] += 123
    with pytest.raises(ValueError, match="学习建议"):
        validate_study(src)


def test_equal_budget_matching_never_selects_by_improvement(trained):
    st, engine, _ = trained
    control = study(55)
    other = deepcopy(control)
    other["guidance"] = guide.suggest(st, guide.prefix(other), engine=engine)
    other["trials"][4], other["trials"][6] = other["trials"][6], other["trials"][4]
    for i, t in enumerate(other["trials"]):
        t["id"] = f"T{i:02d}"
        t["elapsed_ms"] += 10
    a, b = map(validate_study, (control, other))

    def key(study, strategy="sensitivity_only", image="image", project="a", config=None):
        config = config or {"strategy": strategy}
        job = {"project": project, "sources": "src", "config": config}
        result = {"config_sha256": canonical_digest(config), "image_id": image, "attempts": 7}
        return insights.experiment_key(job, result, study)

    matched = key(a)
    assert matched and matched == key(b, "sensitivity")
    assert key(a, "sensitivity") is None
    assert key(b, "sensitivity_only") is None
    assert matched != key(a, image="other")
    assert matched != key(a, project="b")
    assert matched != key(a, config={"strategy": "sensitivity_only", "mean": [125]})
    assert matched != key({**a, "budget": 8})
    assert matched != key({**a, "model_sha256": "b" * 64})
    assert matched != key({**a, "splits": study(56)["splits"]})
    different = deepcopy(a)
    different["trials"][1]["rmse"]["private_output"] *= 1.01
    assert matched != key(different)
    compare = insights.experiment_delta(a, b)
    assert compare["reduction"]["first"] == pytest.approx(0.4)
    assert compare["reduction"]["best"] == 0.0
    a["trials"][4]["rmse"]["private_output"] = 0.0
    assert matched == key(a)
    assert insights.experiment_delta(a, b)["reduction"] == {"first": None, "best": None}


def test_sdk_mailbox_fallback_and_invalid_pair(tmp_path):
    s = study()
    for i, chosen in enumerate(([0, 2], [-1, 0], [2, 1], [0, 3], [True, 2], [1, 1], "unsafe", None)):
        box = tmp_path / str(i)
        (box / "in").mkdir(parents=True)
        (box / "out").mkdir()
        if chosen is not None:
            atomic(box / "out/reply.json", {"default": [0, 1], "chosen": chosen})
        result = sdk_tune._priority(
            s["groups"],
            [dict(row, metrics={"private": 1}) for row in s["trials"][:4]],
            s["limits"],
            [0, 1],
            folder=box,
            timeout=1 if chosen is not None else 0,
        )
        assert result == (
            ([0, 2], "answered") if i == 0 else ([0, 1], "timeout" if chosen is None else "invalid")
        )
        assert "metrics" not in (box / "in/prefix.json").read_text()


def test_live_mailbox_drops_private_metrics(trained, tmp_path, monkeypatch):
    st, engine, _ = trained
    monkeypatch.setattr(runtime.Runtime, "locate", lambda: engine)
    s = study(50)
    with guide.listen(st.root, tmp_path) as folder:
        chosen, reason = sdk_tune._priority(
            s["groups"], s["trials"][:4], s["limits"], [0, 1], folder=folder, timeout=4
        )
        assert chosen == [1, 2] and reason == "answered"
        assert guide.finish(folder, {"priority": reason})["status"] == "used"
    assert engine.closed == len(engine.opens)


def test_safe_policy_with_no_confident_pair():
    assert evaluation.pick((0, 2), {(0, 1): 0.0, (0, 2): -2.0}) == (0, 2)
    assert evaluation.pick((0, 2), {(0, 1): 1.0, (0, 2): 1.0}) == (0, 2)


def test_unseen_operator_combination_avoids_inference(trained):
    st, engine, _ = trained
    original = len(engine.opens)
    src = study(88)
    src["groups"][0]["layers"] = ["never_seen/conv"]
    result = guide.suggest(st, guide.prefix(src), engine=engine)
    assert result == {"status": "fallback", "reason": "unseen"}
    assert len(engine.opens) == original
    assert "训练记录" in guide.outcome(validate_study(dict(src, guidance=result)))["message"]


def test_malformed_training_samples_and_prompt_suppression():
    s = study(1)
    s["learning_inputs"] = [str(i) * 64 for i in range(4)]
    assert samples.scope(samples.observation(s)) >= set(s["learning_inputs"])
    with pytest.raises(ValueError):
        validate_study(dict(s, learning_inputs=s["learning_inputs"] * 2))
    s["trials"][0]["rmse"]["private_output"] = 0
    assert guide._inputs(guide.prefix(s)) is None
    assert samples.predict_inputs([], []) == []


def test_nonfinite_runtime_output_and_cancel(monkeypatch, tmp_path):
    engine = runtime.Engine(0, "", None)

    def reply(route, data):
        return {
            "truncated": False,
            "completion_probabilities": [
                {"top_probs": [{"id": 32, "prob": 0.25}, {"id": 33, "prob": 0.75}]}
            ],
        }

    monkeypatch.setattr(engine, "request", reply)
    assert engine.logit("AB") == pytest.approx(np.log(1 / 3))
    bad = reply("", None)
    bad["completion_probabilities"][0]["top_probs"][0]["prob"] = float("nan")
    monkeypatch.setattr(engine, "request", lambda *_: bad)
    with pytest.raises(ValueError):
        engine.logit("x")
    local = tmp_path / "qwen"
    local.write_bytes(b"another model")
    runner = runtime.Runtime(local, local)
    with pytest.raises(ValueError, match="指纹"):
        runner.verify()
    event = threading.Event()
    event.set()
    with pytest.raises(runtime.Cancelled):
        runner.verify(event)


def test_optional_memory_handoff_releases_only_verified_local_alias(monkeypatch):
    from rknn_bridge import lab_help
    from rknn_bridge.learning import handoff

    calls = []

    def request(port, route, payload=None):
        calls.append((route, payload))
        if route == "/api/ps":
            return {"models": [{"name": "qwen3:8b"}, {"name": "unrelated"}]}
        return {"done": True}

    monkeypatch.setattr(handoff, "_call", request)
    monkeypatch.delenv("RKNN_LEARN_SHARE_OLLAMA", raising=False)
    with handoff.dedicated(runtime.BASE_SHA):
        assert not calls
    monkeypatch.setenv("RKNN_LEARN_SHARE_OLLAMA", "1")
    meta = {"modelfile": "FROM /blobs/sha256-" + runtime.BASE_SHA}
    for fake in ({**meta, "remote_host": "remote"}, {"modelfile": "FROM another"}):
        monkeypatch.setattr(lab_help, "model_info", lambda model, reply=fake: reply)
        with handoff.dedicated(runtime.BASE_SHA), pytest.raises(lab_help.ModelUnavailable):
            lab_help.chat("qwen3:8b", "system", "question")
        assert calls[-1][0] == "/api/ps"
    monkeypatch.setattr(lab_help, "model_info", lambda model: meta)
    with handoff.dedicated(runtime.BASE_SHA):
        assert calls[-1] == ("/api/generate", {"model": "qwen3:8b", "stream": False, "keep_alive": 0})
    assert not handoff.SLOT.locked()


def test_auto_training_starts_only_on_new_valid_evidence(tmp_path, monkeypatch):
    import time

    from rknn_bridge.learning.service import Learning
    from rknn_bridge.studio.workspace import Workspace

    engine = TestEngine(tmp_path)
    monkeypatch.setattr(runtime.Runtime, "locate", lambda: engine)
    with Workspace(tmp_path / "ws") as space:
        learning = Learning(space)
        try:
            learning.post("settings", {"collect": True, "auto_train": True, "minimum": 25})

            def load(start, n, part):
                return learning.post(
                    "import", {"studies": [study(k) for k in range(start, start + n)], "partition": part}
                )

            load(0, 8, "train")
            load(100, 8, "check")
            assert not learning.busy and not engine.opens
            load(8, 1, "train")
            deadline = time.monotonic() + 8
            while learning.busy and time.monotonic() < deadline:
                time.sleep(0.03)
            status = learning.view()
            assert status["activity"]["status"] == "success"
            assert not status["active"] and len(status["versions"]) == 1
            assert load(8, 1, "train")["added"] == {"check": 0, "train": 0}
            assert not learning.busy
            learning.post("switch", {"version": status["versions"][0]["id"]})
            assert learning.view()["active"] == status["versions"][0]["id"]
            with pytest.raises(ValueError):
                learning.post("switch", {"version": "../../x"})
        finally:
            learning.close()


def test_cli_local_import_bootstrap_and_proof(tmp_path, capsys):
    root = tmp_path / "store"
    src = tmp_path / "study.json"
    atomic(src, study())

    def call(*cmd, rc=0):
        assert cli.main(["learn", "--store", str(root), *cmd]) == rc
        out = capsys.readouterr()
        return json.loads(out.out) if rc == 0 else out.err

    assert call("demo")["rounds"][0]["passed"]
    fresh = call("review", "case-2", "--fresh")
    assert fresh["comparison"]["previous"] == {"gained": 0, "lost": 2, "both": 13, "neither": 13}
    assert len(fresh["rows"]) == 28
    history = call("review", "case-2", "--history")
    assert [b["delta"] for b in history["batches"]] == [2, -2]
    assert not history["regressed"]  # the newest cohort is covered by the existing gate
    assert not root.exists()
    assert call("bootstrap", "1")["added"] == {"check": 175, "train": 175}
    assert call("add", "--partition", "train", str(src))["added"]["train"] == 3
    assert call("status")["pending"] == 178
    assert "共享" in call("add", "--partition", "check", str(src), rc=1)
    assert call("disable") == {"active": ""}
    assert "未找到" in call("verify", "a" * 24, rc=1)
    assert call("bootstrap", "digits")["added"]["train"] == 24
