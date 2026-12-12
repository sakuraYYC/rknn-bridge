from unittest.mock import Mock

import pytest

from rknn_bridge import lab_help, rag
from rknn_bridge.answer_check import check_answer
from rknn_bridge.json_input import read_json
from rknn_bridge.knowledge_base import ROOT, bundled
from rknn_bridge.lab_sweep import digits, sweep
from rknn_bridge.scale_evidence import DOCUMENT, METHODS, scale_notes
from rknn_bridge.study import validate_study
from rknn_bridge.study_assistant import advise


def test_table_generated_from_current_sweep():
    source = ROOT / "knowledge" / DOCUMENT
    assert source.read_text(encoding="utf-8") == scale_notes(sweep())
    assert bundled().info()["indexed_scales"] == list(sweep())


@pytest.mark.parametrize("scale", ["1", "2", "4", "8", "16", "32", "64", "128"])
@pytest.mark.parametrize("method", list(METHODS))
def test_exact_scale_and_method_require_the_right_line(scale, method):
    name = METHODS[method][0]
    q = f"在{scale}倍手写数字压力实验中，{name}答对几例？"
    kb = bundled()
    data = rag.ask(kb, q, "")
    metric = sweep()[scale]["comparison"]["methods"][method]
    source, = data["sources"]
    assert source["match"] == "scale" and source["score"] is None
    first, last = source["lines"]
    assert first == last
    text = (ROOT / "knowledge" / DOCUMENT).read_text(encoding="utf-8").splitlines()[first - 1]
    assert text == source["excerpt"]
    assert text.startswith(f"{scale} 倍") and f"{name} 答对 {metric['correct']}/245" in text
    assert str(metric["bytes"]) in text
    assert check_answer(kb, data, q)["passed"]
    if method == "cle-ptq" and scale == "64":
        jsonschema = pytest.importorskip("jsonschema")
        jsonschema.validate(data, read_json(ROOT / "lab_contract.json"))
        assert "65、185、240" in text


def test_wrong_quantization_case_cannot_supply_measurements_for_cle():
    kb = bundled()
    q = "为什么均衡后 PTQ 也可能新增错误？"
    sources = kb.search(q)
    assert "舍入误差" in sources[0]["excerpt"]
    assert not any("自动混合量化会引入" in src["title"] for src in sources)
    assert "新增错误 2 例" in kb.search("32x SDK 自动混合量化错了几例原本正确的？")[0]["excerpt"]
    assert "新增错误 1 例" in kb.search("４×均衡后 PTQ 产生了哪些错例？")[0]["excerpt"]
    assert all(s["document"] != DOCUMENT for s in kb.search("如何查询板端耗时？"))


def test_unmeasured_or_mixed_scales_abstain_and_study_cannot_silently_switch(monkeypatch):
    kb = bundled()
    chat = Mock()
    monkeypatch.setattr(lab_help, "chat", chat)
    for q in ("手写数字 3 倍压力实验答对几例？", "对比 16 倍和 32 倍的新增错误"):
        assert rag.ask(kb, q, model="qwen3:8b")["status"] == "insufficient_evidence"
    data, test, _ = digits("32")
    study = validate_study(data)
    with pytest.raises(ValueError, match="倍率不一致"):
        advise(kb, "64 倍时均衡后 PTQ 答对几例？", study, study["limits"], "qwen3:8b", benchmark=test)
    chat.assert_not_called()
    assert advise(kb, "文件上限允许 2 倍 PTQ 体积", study, study["limits"], "", benchmark=test)
