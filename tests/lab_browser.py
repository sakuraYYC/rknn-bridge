"""End-to-end browser regression with packaged studies, a public report and loopback."""

import argparse
import json
import threading
from importlib.resources import files
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from rknn_bridge.answer_check import check_answer
from rknn_bridge.knowledge_base import bundled
from rknn_bridge.lab_report import summarize_report
from rknn_bridge.lab_server import create_server
from rknn_bridge.lab_sweep import digits
from rknn_bridge.library import Library, report_record
from rknn_bridge.record_tools import check_record
from rknn_bridge.study import validate_study


def run(browser, url, output, require_llm):
    page = browser.new_page(viewport={"width": 1440, "height": 1024})
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.set_default_timeout(10000)
    page.goto(url)
    loc = page.locator
    expect(loc("#winnerTitle")).to_contain_text("T04")
    expect(loc("#studyFoot")).to_contain_text("235")
    expect(loc("#limitsNote")).to_contain_text("7 种")
    loc("#presets button").nth(1).click()
    expect(loc("#answer")).to_contain_text("0/3", timeout=130000)
    expect(loc("#evidence")).to_contain_text("ΔRMSE")
    if require_llm:
        expect(loc("#answerMode")).to_contain_text("本地模型")
    with page.expect_download() as response:
        loc("#downloadAnswer").click()
    study = validate_study(digits()[0])
    payload = json.loads(response.value.path().read_bytes())
    assert check_answer(
        bundled(),
        payload,
        loc("#asked").inner_text(),
        study=study,
        expect_operation="interaction",
        require_llm=require_llm,
    )["passed"]
    if output:
        output.mkdir(exist_ok=True, parents=True)
        page.screenshot(path=output / "lab-search.png", full_page=True)
    with page.expect_download() as result:
        loc("#export").click()
    assert "T04" in result.value.path().read_text(encoding="utf-8")
    loc("#saveCase summary").click()
    loc("#caseName").fill("Demo17")
    with page.expect_download() as result:
        loc("#saveCaseButton").click()
    note = result.value.path().read_text(encoding="utf-8")
    assert "T04" in note and "Demo17" in note and "logits_mm" not in note
    assert result.value.suggested_filename.endswith(".case.md")
    loc("#saveCase summary").click()
    loc("#reset").click()
    loc("#presets button").first.click()
    expect(loc("#actions button")).to_be_visible(timeout=130000)
    loc("#actions button").click()
    expect(loc("#decisionStatus")).to_contain_text("没有达标")
    expect(loc("#saveCase")).to_be_hidden()
    expect(loc("#studyFoot")).not_to_contain_text("235")
    loc("#restoreStudy").click()
    expect(loc("#decisionStatus")).to_have_text("独立复核通过")
    loc("#sweepPanel > summary").click()
    expect(loc("#sweepPlot polyline")).to_have_count(4)
    expect(loc("#sweepRows tr")).to_have_count(4)
    expect(loc("#balanceConclusion")).to_contain_text("4,659")
    loc("#balanceProof summary").click()
    expect(loc("#balanceExplanation")).to_contain_text("597")
    loc("#balanceProof summary").click()
    loc("#sweepLegend button").last.click()
    expect(loc("#sweepPlot polyline")).to_have_count(3)
    loc("#sweepLegend button").last.click()
    expect(loc("#sweepPlot polyline")).to_have_count(4)
    expect(loc("#sweepScales button")).to_have_count(8)
    loc("#presets button").nth(2).click()
    expect(loc("#answer")).to_contain_text("228", timeout=130000)
    if output:
        page.screenshot(path=output / "lab-sweep.png", full_page=True)
    with page.expect_download() as response:
        loc("#sweepPanel a").click()
    assert len(json.loads(response.value.path().read_bytes())["scales"]) == 8
    loc("#sweepMetric").select_option("regressed")
    loc("#sweepScales").get_by_text("64×", exact=True).click()
    expect(loc("#balanceConclusion")).to_contain_text("65、185、240")
    loc("#sweepMetric").select_option("validation_rmse")
    loc("#sweepScales").get_by_text("16×", exact=True).click()
    expect(loc("#studyCaption")).to_contain_text("16 倍")
    expect(loc("#sweepConclusion")).to_contain_text("贪心策略时，未找到达标方案")
    expect(loc("#answer")).to_be_empty()
    page.set_viewport_size({"width": 390, "height": 844})
    assert page.evaluate("document.body.scrollWidth<=window.innerWidth")
    page.set_viewport_size({"width": 1440, "height": 1024})
    loc("#sweepScales").get_by_text("1×", exact=True).click()
    expect(loc("#winnerTitle")).to_contain_text("T00")
    expect(loc("#studyCaption")).to_contain_text("原始模型")
    loc("#studyDemo").click()
    expect(loc("#sweepPanel")).to_be_hidden()
    expect(loc("#winnerTitle")).to_contain_text("T03")
    loc("#studyGroups").fill("1")
    expect(loc("#winnerTitle")).to_contain_text("T02")
    expect(loc("#decisionStatus")).to_have_text("条件预览")
    loc("#studyOutput").select_option("edges")
    loc("#studyRmse").fill("0.01")
    expect(loc("#decisionStatus")).to_contain_text("没有达标")
    loc("#studyOutput").select_option("luma/result")
    expect(loc("#studyRmse")).to_have_value("0.05")
    loc("#studyRmse").fill("-1")
    expect(loc("#studyNote")).to_contain_text("范围")
    expect(loc("#export")).to_be_disabled()
    loc("#restoreStudy").click()
    expect(loc("#decisionStatus")).to_have_text("独立复核通过")
    expect(loc("#winnerTitle")).to_contain_text("T03")
    loc("#context").select_option("manual")
    loc("#question").fill("两个分支都使用 FP16 后文件有多大？")
    loc("#askButton").click()
    expect(loc("#answer")).not_to_be_empty(timeout=130000)
    expect(loc("#answer")).to_contain_text("28061")
    loc("#sources details summary").first.click()
    expect(loc("#sources")).to_contain_text("cases.md")
    expect(loc("#sources mark").first).to_be_visible()
    with page.expect_download() as response:
        loc("#downloadAnswer").click()
    payload = json.loads(response.value.path().read_bytes())
    assert payload["kind"] == "knowledge" and payload["claims"][0]["ref"] == payload["sources"][0]["id"]
    assert check_answer(bundled(), payload, loc("#asked").inner_text(), require_llm=require_llm)["passed"]
    if output:
        page.screenshot(path=output / "lab-knowledge.png", full_page=True)
    for width in (390, 1024):
        page.set_viewport_size({"width": width, "height": 844})
        assert page.evaluate("document.body.scrollWidth<=window.innerWidth")
    loc("#reportTab").click()
    source = Path(__file__).resolve().parents[1] / "docs" / "benchmarks" / "drift-32.json"
    loc("#reportInput").set_input_files(source)
    expect(loc("#reportDriftRows")).to_contain_text("0.00950162")
    loc("#presets button").first.click()
    expect(loc("#answer")).to_contain_text("端到端 RMSE 0.0095016")
    with page.expect_download() as response:
        loc("#downloadAnswer").click()
    report = report_record(summarize_report(json.loads(source.read_bytes())))
    assert check_record(
        report,
        json.loads(response.value.path().read_bytes()),
        loc("#asked").inner_text(),
        expect_operation="drift",
        require_llm=require_llm,
    )["passed"]
    loc("#mnistReport").click()
    expect(loc("#recallRows tr")).to_have_count(10)
    expect(loc("#reportDrift")).to_be_hidden()
    expect(loc("#recallRows tr").first).to_contain_text("#3559 → 0")
    expect(loc("#errorShares")).to_contain_text("3.40%")
    with page.expect_download() as result:
        loc("#export").click()
    assert "3559" in result.value.path().read_text(encoding="utf-8")
    loc("#saveReportCase summary").click()
    with page.expect_download() as result:
        loc("#saveReportButton").click()
    assert "把 5 误判为 0" in result.value.path().read_text(encoding="utf-8")
    loc("#saveReportCase summary").click()
    page.set_viewport_size({"width": 390, "height": 844})
    assert page.evaluate("document.body.scrollWidth<=window.innerWidth")
    page.set_viewport_size({"width": 1440, "height": 1024})
    if output:
        page.screenshot(path=output / "lab-mnist.png", full_page=True)
    loc("#openMnistStudy").click()
    expect(loc("#decisionStatus")).to_have_text("独立复核未通过")
    expect(loc("#studyFoot")).to_contain_text("32.92%")
    expect(loc("#trialCount")).to_contain_text("13 / 13")
    loc("#reportTab").click()
    loc("#reportDemo").click()
    expect(loc("#outputs tr")).to_have_count(2)
    expect(loc("#recallPanel")).to_be_hidden()
    loc("#audioTab").click()
    expect(loc("#wave")).to_be_visible()
    loc("#studyTab").click()
    malicious = json.loads(files("rknn_bridge").joinpath("lab_study.json").read_bytes())
    malicious["groups"][0]["name"] = "<b>literal</b>"
    malicious["decision"] = {"recommended": "FORGED"}
    loc("#studyInput").set_input_files(
        {"name": "study.json", "mimeType": "application/json", "buffer": json.dumps(malicious).encode()}
    )
    expect(loc("#winnerTitle")).to_contain_text("<b>literal</b>")
    expect(loc("#winnerTitle b")).to_have_count(0)
    loc("#recordsTab").click()
    loc("#recordSelect").select_option("mnist")
    expect(loc("#recordSummary")).to_contain_text("32.92%")
    loc("#askRecord").click()
    expect(loc("#answer")).to_contain_text("0.2160%")
    with page.expect_download() as response:
        loc("#downloadAnswer").click()
    payload = json.loads(response.value.path().read_bytes())
    assert check_record(
        Library().get("mnist"),
        payload,
        loc("#asked").inner_text(),
        expect_operation="attribution",
        require_llm=require_llm,
    )["passed"]
    page.get_by_role("button", name="新增错例与混淆对").click()
    loc("#askRecord").click()
    expect(loc("#answer")).to_contain_text("3559")
    expect(loc("#answer")).not_to_contain_text("6561")
    page.get_by_role("button", name="板端错例复现").click()
    expect(loc("#boardRowNumber")).to_have_value("620")
    expect(loc("#rankPreview .tied")).to_have_count(1)
    page.get_by_role("button", name="#3559", exact=True).click()
    expect(loc("#rankPreview .tied")).to_have_count(2)
    page.get_by_role("button", name="#620", exact=True).click()
    page.get_by_role("button", name="核对预测").click()
    expect(loc("#answer")).to_contain_text("最高分并列")
    expect(loc("#answer")).to_contain_text("候选 8/1")
    expect(loc("#answer")).not_to_contain_text("3559")
    loc("#boardRowNumber").fill("9999")
    expect(loc("#rankPreview .rank-card")).to_have_count(0)
    page.get_by_role("button", name="核对预测").click()
    expect(loc("#rankPreview")).to_contain_text("#9999")
    loc("#recordSelect").select_option("schedule")
    expect(loc(".timing output")).to_contain_text("超时")
    expect(loc(".timing svg rect")).to_have_count(101)
    loc(".timing select").select_option(index=0)
    loc("#roundSlider").press("Home")
    expect(loc(".timing output")).to_contain_text("第 1 / 50 轮")
    expect(loc(".timing output")).to_contain_text("按时")
    page.get_by_role("button", name="同核与分核复测").click()
    expect(loc("#recordSummary")).to_contain_text("339/500")
    expect(loc(".paired output")).to_contain_text("第 8 / 10 组")
    loc("#pairSlider").press("Home")
    expect(loc(".paired output")).to_contain_text("分核超时 25/50")
    loc(".paired select").select_option(index=0)
    expect(loc(".paired output")).to_contain_text("分核超时 0/50")
    loc("#recordSelect").select_option("adapt")
    expect(loc("#recordSummary")).to_contain_text("0.115109")
    expect(loc(".score-bins svg rect")).to_have_count(29)
    expect(loc(".score-bins output")).to_contain_text("0.232475")
    loc("#softsignSlider").press("End")
    loc(".score-bins select").select_option(index=1)
    expect(loc(".score-bins output")).to_contain_text("Neg(x)) 0.003241")
    loc("#askRecord").click()
    expect(loc("#answer")).to_contain_text("0.149325")
    page.get_by_role("button", name="原图与补丁").click()
    expect(loc("#recordSummary")).to_contain_text("head/softsign")
    expect(loc("#recordSummary")).to_contain_text("T00")
    page.get_by_role("button", name="整批板端复核").click()
    expect(loc("#recordSummary")).to_contain_text("0.004950")
    loc("#recordSelect").select_option("learning")
    expect(loc("#recordSummary")).to_contain_text("17/28")
    page.get_by_role("button", name="新旧版本与退步案例").click()
    loc("#askRecord").click()
    expect(loc("#answer")).to_contain_text("保留首轮")
    loc("#recordSelect").select_option("deepseek-r1")
    expect(loc("#recordSummary")).to_contain_text("92.92%")
    expect(loc(".language-review")).to_contain_text("独立留出 · 24 题")
    loc("#recordSelect").select_option("smollm2")
    expect(loc("#recordSummary")).to_contain_text("92.91%")
    loc("#recordSelect").select_option("qwen")
    expect(loc("#recordSummary")).to_contain_text("90.70%")
    expect(loc(".language-review")).to_contain_text("独立留出 · 8 题")
    loc(".language-review").get_by_role("button", name="逐题移除").click()
    expect(loc(".language-review")).to_contain_text("剩余 7 题")
    loc("#recordSelect").select_option("qwen-confirmation")
    lang = loc(".language-review")
    expect(lang).to_contain_text("独立留出 · 24 题")
    lang.get_by_role("button", name="两批合并试算").click()
    expect(lang).to_contain_text("8 + 24 题")
    expect(lang).to_contain_text("89.63%")
    expect(lang).to_contain_text("92.74%")
    lang.get_by_role("button", name="询问当前试算").click()
    expect(loc("#answer")).to_contain_text("432/482")
    lang.get_by_role("button", name="正式验收").click()
    expect(lang).to_contain_text("91.78%")
    expect(lang).to_contain_text("93.48%")
    lang.get_by_role("button", name="逐题移除").click()
    lang.locator("input").press("ArrowRight")
    expect(lang).to_contain_text("313 / 339")
    lang.get_by_role("button", name="询问当前试算").click()
    expect(loc("#answer")).to_contain_text("313/339")
    page.set_viewport_size({"width": 390, "height": 844})
    assert page.evaluate("document.body.scrollWidth<=window.innerWidth")
    assert not errors, errors
    page.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", help="Chromium or Edge binary; default is Playwright Chromium")
    parser.add_argument("--model", default="", help="Optional local Ollama model")
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--screenshots", type=Path)
    args = parser.parse_args()
    with create_server(port=0, probe=args.probe, model=args.model) as httpd, sync_playwright() as pw:
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            browser = pw.chromium.launch(headless=True, executable_path=args.browser)
            try:
                run(browser, f"http://127.0.0.1:{httpd.server_port}/", args.screenshots, bool(args.model))
                print("Study, what-if controls, citations, export, mobile width and legacy tabs OK")
            finally:
                browser.close()
        finally:
            httpd.shutdown()
            thread.join(timeout=2)


if __name__ == "__main__":
    main()
