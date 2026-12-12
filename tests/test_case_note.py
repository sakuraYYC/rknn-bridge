import json

import pytest

from rknn_bridge import cli, lab_help, rag
from rknn_bridge.case_note import case_note
from rknn_bridge.json_input import read_json
from rknn_bridge.knowledge_base import KnowledgeBase, ROOT


def rejection():
    study = read_json(ROOT / "lab_study.json")
    # A passing second output must not hide the first output's holdout failure.
    study["confirmation"]["holdout"]["luma/result"] = 0.061
    study["decision"] = {"status": "confirmed", "recommended": "FORGED"}
    study["groups"][0]["layers"][0] = "internal/secret_conv"
    return study


def test_retrieved_case_keeps_failed_output_and_threshold_together(tmp_path):
    study = tmp_path / "study.json"
    study.write_text(json.dumps(rejection()))
    folder = tmp_path / "kb"
    path = folder / "trial.case.md"
    command = ["case-note", str(study), "--name", "Cedar17", "-o", str(path)]
    assert cli.main(command) == 0
    content = path.read_text(encoding="utf-8")
    assert "独立复核失败" in content and "FORGED" not in content
    for private in (str(tmp_path), "luma/result", "secret_conv", "edges"):
        assert private not in content
    answer = rag.ask(KnowledgeBase(folder), "Cedar17 为什么没有推荐模型，留出集 RMSE 是多少？", "")
    assert answer["sources"][0]["document"] == path.name
    assert answer["sources"][0]["kind"] == "case"
    assert "留出集 O01 RMSE 为 0.061，超过上限 0.05" in answer["answer"]
    assert cli.main(command) == 1
    assert content == path.read_text(encoding="utf-8")
    assert cli.main([*command[:-1], str(folder / "note.txt")]) == 1


@pytest.mark.parametrize("bad", ["", "<a>", "\n# New", "mem/path", "T" * 49, 42])
def test_no_markup_or_paths_in_titles(bad):
    with pytest.raises(ValueError):
        case_note(rejection(), bad)


def test_case_names_stable_and_no_match_does_not_publish_a_recommendation():
    study = rejection()
    study["limits"]["rmse"]["luma/result"] = 0.001
    study["confirmation"] = None
    note = case_note(study)
    assert case_note(study) == note
    assert note["filename"].endswith(".case.md")
    assert "最接近" in note["markdown"] and "未找到达标方案" in note["markdown"]
    assert "已推荐" not in note["markdown"]


def test_named_retrieval_cannot_mix_failure_from_similarly_named_record(tmp_path):
    success = read_json(ROOT / "lab_study.json")
    for name, raw in [("Cedar17", rejection()), ("Cedar18", success)]:
        note = case_note(raw, name)
        (tmp_path / (name + ".case.md")).write_text(note["markdown"], encoding="utf-8")
    kb = KnowledgeBase(tmp_path)
    for query in ("Cedar18 为什么没有推荐模型？", "看一下cedar18的失败原因", "@{Cedar18} 超限了吗"):
        hits = kb.search(query)
        assert hits and all(s["document"] == "Cedar18.case.md" for s in hits)
    assert "已推荐" in rag.ask(kb, "Cedar18 为什么没有推荐模型？", "")["answer"]
    for query in ("Cedar19 的留出集 RMSE", "Cedar17 跟 Cedar18 哪个达标", "@{BadID} 复核"):
        result = rag.ask(kb, query, "")
        assert result["status"] == "insufficient_evidence" and not result["sources"]
    (tmp_path / "collision.case.md").write_text(case_note(rejection(), "Cedar18")["markdown"], encoding="utf-8")
    assert not KnowledgeBase(tmp_path).search("Cedar18 怎么了")


def test_llm_can_cite_across_sections_of_one_case_but_never_a_second_case(monkeypatch):
    def pretend(*args):
        return {"mode": "llm", "model": "example", "elapsed_ms": 1,
                "answer": json.dumps({"evidence": ["K1.1", "K2.1", "K3.1"], "action": "none"})}

    monkeypatch.setattr(lab_help, "chat", pretend)
    sources = [
        {"kind": "case", "document": "a.case.md", "sha256": "a" * 64, "id": "K1", "title": "A", "excerpt": "A1"},
        {"kind": "case", "document": "a.case.md", "sha256": "a" * 64, "id": "K2", "title": "A", "excerpt": "A2"},
        {"kind": "case", "document": "b.case.md", "sha256": "b" * 64, "id": "K3", "title": "B", "excerpt": "B1"},
    ]
    answer = rag._generate("哪个失败了？", sources, "example")
    assert [c["text"] for c in answer["claims"]] == ["A1", "A2"]
