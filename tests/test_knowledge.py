import hashlib
import json
from unittest.mock import Mock

import pytest

from rknn_bridge import cli, lab_help, rag
from rknn_bridge.json_input import read_json
from rknn_bridge.knowledge_base import KnowledgeBase, ROOT, bundled, _sections
from rknn_bridge.study import validate_study
from rknn_bridge.study_assistant import TOOL_LABELS, advise


def check_schema(answer):
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.validate(answer, read_json(ROOT / "lab_contract.json"))


def test_user_notes_are_chunked_and_cited_by_line_without_absolute_paths(tmp_path):
    folder = tmp_path / "private"
    folder.mkdir()
    note = folder / "rk.md"
    note.write_text("# Camera\n## Lark8817\nLark8817 的相机预处理在图内完成。\n\n" + "长文档" * 500, encoding="utf-8")
    kb = KnowledgeBase(folder)
    hit = kb.search("Lark8817 的相机预处理", 1)[0]
    assert hit["document"] == "rk.md" and hit["kind"] == "local"
    assert hit["lines"] == [3, 3] and hit["sha256"] == hashlib.sha256(note.read_bytes()).hexdigest()
    assert all(len(item["excerpt"]) <= 480 for item in kb.chunks)
    assert str(tmp_path) not in json.dumps(kb.info())
    assert kb.search("Lark8817") == kb.search("Lark8817")
    note.write_text("Changed", encoding="utf-8")
    assert kb.search("Lark8817") and not KnowledgeBase(folder).search("Lark8817")


def test_kb_skips_hidden_files_and_links(tmp_path):
    (tmp_path / ".hidden.md").write_text("ignored-hidden999")
    (tmp_path / "only.txt").write_text("readable RKNN instructions")
    try:
        (tmp_path / "link.md").symlink_to(tmp_path / ".hidden.md")
    except OSError:
        pass
    kb = KnowledgeBase(tmp_path)
    assert not kb.search("hidden999")
    assert [d["document"] for d in kb.documents if d["kind"] == "local"] == ["only.txt"]


def test_optional_pdf_has_page_and_original_digest(tmp_path):
    pypdf = pytest.importorskip("pypdf")
    from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject
    doc = pypdf.PdfWriter()
    doc.add_blank_page(100, 100)
    page = doc.add_blank_page(100, 100)
    def mapping(**items):
        return DictionaryObject({NameObject("/" + k): v for k, v in items.items()})
    page[NameObject("/Resources")] = mapping(Font=mapping(
        F1=mapping(Type=NameObject("/Font"), Subtype=NameObject("/Type1"), BaseFont=NameObject("/Helvetica"))))
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 10 Tf 10 10 Td (BridgeX123 detector) Tj ET")
    page[NameObject("/Contents")] = stream
    pdf = tmp_path / "manual.pdf"
    doc.write(str(pdf))
    result = KnowledgeBase(tmp_path).search("BridgeX123")[0]
    assert result["page"] == 2 and result["document"] == "manual.pdf"
    assert result["sha256"] == hashlib.sha256(pdf.read_bytes()).hexdigest()


def test_pdf_joins_wrapped_prose_but_keeps_new_parameters_and_lines():
    content = ("在长段落里提到 conﬁg 配置的量化选项时，⽤⼾希望看完整的参数说\n明。\n"
               "do_quantization：是否开启量化。\n- 7 -")
    [(title, first, last, excerpt)] = _sections(content, "API", pdf=True)
    assert (title, first, last) == ("API", 1, 3)
    assert "config" in excerpt and "用户" in excerpt and "参数说明。\ndo_quantization" in excerpt
    assert "- 7 -" not in excerpt
    assert list(_sections(content, "API"))[0][-1] == content.strip()


def test_parameter_definition_ranks_above_an_incidental_call(tmp_path):
    (tmp_path / "params.md").write_text("# 调用\nrknn.build(do_quantization=True)\n" * 3
        + "# 说明\n参数 do_quantization：控制是否执行量化。\n", encoding="utf-8")
    assert KnowledgeBase(tmp_path).search("rknn.build 的 do_quantization 有什么作用？")[0]["title"] == "说明"


def test_bad_folder_limits_and_blank_input_are_explicit(tmp_path):
    with pytest.raises(ValueError):
        KnowledgeBase(tmp_path)
    with pytest.raises(ValueError):
        KnowledgeBase(tmp_path / "missing")
    (tmp_path / "notes.txt").write_text("  ")
    with pytest.raises(ValueError):
        KnowledgeBase(tmp_path)
    for k in (False, 0, 9):
        with pytest.raises(ValueError):
            bundled().search("INT8", k)
    with pytest.raises(ValueError):
        bundled().search("   ")


def test_unknown_topic_abstains_without_contacting_ollama(monkeypatch):
    model = Mock()
    monkeypatch.setattr(lab_help, "chat", model)
    data = rag.ask(bundled(), "今天的天气怎么样？", model="qwen3:8b")
    assert data["status"] == "insufficient_evidence" and not data["sources"] and not data["claims"]
    model.assert_not_called()
    check_schema(data)


def response(obj):
    return {"mode": "llm", "model": "qwen3:8b", "elapsed_ms": 25,
            "answer": json.dumps(obj) if isinstance(obj, dict) else obj}


def test_qwen_selects_sentence_ids_and_does_not_transcribe_numbers(monkeypatch):
    chat = Mock(return_value=response({"evidence": ["K1.2", "K1.2"], "action": "board"}))
    monkeypatch.setattr(lab_help, "chat", chat)
    data = rag.ask(bundled(), "为什么 FP16 文件更小", model="qwen3:8b")
    assert "39799" in data["answer"] and "28061" in data["answer"]
    assert data["claims"] == [{"ref": "K1", "text": data["answer"].removesuffix(" [K1]")}]
    assert data["claims"][0]["text"] in data["sources"][0]["excerpt"]
    assert chat.call_args.args[-1]["additionalProperties"] is False
    assert data["actions"][0]["id"] == "board" and data["status"] == "answered"
    check_schema(data)


@pytest.mark.parametrize("output", [
    "invalid", '{"evidence":[],"action":"board","action":"none"}',
    {"evidence": ["K90.1"], "action": "board"}, {"evidence": ["K1.1"], "action": "shell"},
    {"evidence": ["K1.1"], "action": "board", "answer": "invented"},
    {"evidence": [], "action": "inspect"}, {"evidence": [{}], "action": []},
])
def test_invalid_llm_payload_returns_only_real_local_material(monkeypatch, output):
    monkeypatch.setattr(lab_help, "chat", Mock(return_value=response(output)))
    data = rag.ask(bundled(), "校准集与验证集", "qwen3:8b")
    assert data["mode"] == "extractive" and data["status"] == "fallback"
    assert "invented" not in data["answer"] and data["action"] == "none"
    assert data["answer"].removesuffix(" [K1]") == data["sources"][0]["excerpt"]
    check_schema(data)


def test_cli_machine_exit_codes_and_schema(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("RKNN_LAB_OLLAMA_MODEL", raising=False)
    monkeypatch.setattr(lab_help, "chat", Mock(side_effect=ConnectionRefusedError))
    assert cli.main(["knowledge", "--schema"]) == 0
    assert json.loads(capsys.readouterr().out)["type"] == "object"
    assert cli.main(["knowledge", "编译次数预算", "--top-k", "1"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 1
    assert cli.main(["ask", "如何设定编译次数预算？", "--model", "offline", "--require-llm"]) == 4
    assert json.loads(capsys.readouterr().out)["status"] == "fallback"
    assert cli.main(["ask", "无关话题 xyz666"]) == 3
    assert json.loads(capsys.readouterr().out)["status"] == "insufficient_evidence"
    assert cli.main(["ask", "最多保留一个高精度分支", "--study", str(ROOT / "lab_study.json")]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["decision"]["selected"] == "T02" and not data["decision"]["recommended"]
    check_schema(data)


def test_cloud_models_never_contact_the_server(monkeypatch):
    client = Mock()
    monkeypatch.setattr(lab_help.http.client, "HTTPConnection", client)
    data = rag.ask(bundled(), "混合精度", model="qwen3:8b-cloud")
    assert data["status"] == "fallback" and "cloud" in data["fallback_reason"]
    client.assert_not_called()


@pytest.mark.parametrize("operation,status", [
    ("selection", "confirmed"), ("holdout", "confirmed"), ("one_group", "no_match"),
    ("ptq_size", "no_match"), ("interaction", "confirmed"), ("board", "confirmed"),
])
def test_llm_chooses_only_the_tool_python_recalculates_every_value(monkeypatch, operation, status):
    study = validate_study(read_json(ROOT / "lab_digits.json")["scales"]["32"]["study"])
    chat = Mock(return_value=response({"operation": TOOL_LABELS[operation]}))
    monkeypatch.setattr(lab_help, "chat", chat)
    answer = advise(bundled(), "帮我分析本次实验", study, study["limits"], "qwen3:8b")
    assert answer["mode"] == "llm" and answer["decision"]["status"] == status
    assert answer["operation"] == operation
    assert answer["decision"]["coverage"]["search_space"] == "7"
    assert "logits_mm" not in chat.call_args.args[2] and "51640" not in chat.call_args.args[2]
    if operation == "interaction":
        assert "0/3" in answer["answer"] and "T04" in answer["answer"]
        comparison = answer["ablation"]
        assert comparison["combination"] == "T04"
        first, second = comparison["removals"]
        assert first["removed_group"] == "encoder/*" and first["without"] == "T03"
        assert first["bytes_delta"] == 50373 - 51640
        assert first["rmse_delta"]["logits"] == pytest.approx(0.11852975859608385 - 0.006352953411467605)
        assert not second["feasible"] and second["without"] == "T01"
        assert "ΔRMSE" in answer["evidence"][2]["value"]
    if status == "no_match":
        assert answer["proposed_limits"] and not answer["decision"]["recommended"]
    check_schema(answer)


def test_no_ablation_values_are_invented_for_unmeasured_or_failed_trials():
    study = validate_study(read_json(ROOT / "lab_digits.json")["scales"]["32"]["study"])
    study["trials"][3]["groups"] = [1, 2]
    study["trials"][1] = {"id": "T01", "groups": [0], "elapsed_ms": 10, "error": "RuntimeError"}
    answer = advise(bundled(), "组合方案怎么选？", validate_study(study), study["limits"], "")
    first, second = answer["ablation"]["removals"]
    assert first["status"] == "unmeasured" and first["without"] is None
    assert second["status"] == "failed" and second["without"] == "T01"
    assert all("rmse_delta" not in row for row in (first, second))
    assert "缺少测量" in answer["answer"]
    check_schema(answer)
