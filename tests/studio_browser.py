"""Offline browser regression against the installed package and its actual worker."""

import argparse
import json
import tempfile
import threading
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from onnx import TensorProto, helper
from PIL import Image
from playwright.sync_api import expect, sync_playwright

from rknn_bridge.demo import make_model
from rknn_bridge.studio import health
from rknn_bridge.studio.bundle import verify_bundle
from rknn_bridge.studio.http import create_server


def label_comparison(page, url):
    """Same counts, different order and labels. Exercise real file matching and preview."""
    page.goto(url + "#home")
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])
    graph = helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "g", [x], [y])
    blob = helper.make_model(graph, ir_version=7, opset_imports=[helper.make_opsetid("", 11)])

    def upload(label, name, data):
        page.get_by_label(label, exact=True).set_input_files(
            {"name": name, "buffer": data, "mimeType": "application/octet-stream"}
        )

    def click(name):
        page.get_by_role("button", name=name, exact=True).first.click()

    upload("选择 ONNX 模型", "分类对照.onnx", blob.SerializeToString())
    expect(page.locator("h1")).to_have_text("分类对照")
    page.locator('.stepper a[href$="/data"]').click()
    inputs = []
    for n in range(3):
        raw = BytesIO()
        np.save(raw, np.array([[n + 1.0, 8.0 - n]], dtype=np.float32))
        inputs.append({"name": f"{n}.npy", "buffer": raw.getvalue(), "mimeType": "application/octet-stream"})
    page.get_by_label("选择样本文件", exact=True).set_input_files(inputs)
    expect(page.locator(".recipe-side")).to_contain_text("3 份")
    first = "source,split,label\n0.npy,验证,0\n1.npy,验证,1\n2.npy,留出,1\n"
    second = "source,split,label\n1.npy,验证,1\n0.npy,验证,1\n2.npy,留出,1\n"
    upload("选择固定划分清单", "first.csv", first.encode())
    expect(page.locator(".recipe-side")).to_contain_text("使用固定分组")
    click("保存与载入")
    click("保存当前配方")
    expect(page.locator(".rb-entry")).to_have_count(1)
    page.keyboard.press("Escape")
    with page.expect_response(lambda res: res.url.endswith("/match")) as matched:
        upload("选择固定划分清单", "second.csv", second.encode())
    assert matched.value.ok
    click("保存与载入")
    click("查看并载入")
    expect(page.locator(".rb-diff")).to_have_count(2)
    for summary in ("验证清单 · 2 处变化", "样本标签 · 1 处变化"):
        page.locator(".rb-book summary").filter(has_text=summary).click()
    expect(page.locator(".rb-samples").first).to_contain_text("#2 → #1")
    labels = page.locator(".rb-samples").last
    expect(labels).to_contain_text("0.npy")
    expect(labels).to_contain_text("类别 1 → 类别 0")
    click("载入到转换设置")
    expect(page.locator("#modal")).not_to_be_visible()
    click("保存与载入")
    click("查看并载入")
    expect(page.locator(".rb-feedback")).to_contain_text("当前启用的设置一致")
    page.keyboard.press("Escape")


def exercise(browser, url, learner):
    page = browser.new_page(viewport={"width": 1440, "height": 980})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on(
        "request",
        lambda r: errors.append(r.url) if not r.url.startswith((url, "blob:", "data:")) else None,
    )
    page.set_default_timeout(15000)
    loc = page.locator

    def click(name):
        page.get_by_role("button", name=name, exact=True).first.click()

    def mobile():
        for width in (390, 320):
            page.set_viewport_size({"width": width, "height": 812})
            assert page.evaluate("document.body.scrollWidth <= window.innerWidth"), (width, page.url)
        page.set_viewport_size({"width": 1440, "height": 980})

    def step(name):
        loc(f'.stepper a[href$="/{name}"]').click()
        expect(loc(f'.stepper a[href$="/{name}"]')).to_have_attribute("aria-current", "step")

    def upload(control, name, data):
        page.get_by_label(control, exact=True).set_input_files(
            {"name": name, "buffer": data, "mimeType": "application/octet-stream"}
        )

    page.goto(url)
    expect(loc("#content")).to_contain_text("创建图像示例")
    expect(loc(".example").first).to_be_visible()
    expect(loc(".project-examples summary")).to_be_visible()
    expect(loc(".wb-hero")).to_be_visible()
    expect(loc(".wb-children:visible")).to_have_count(0)
    mobile()

    # Deep links, keyboard search, and shortcut persistence in a fresh workspace.
    loc("#side .wb-all").click()
    page.get_by_label("筛选工具").fill("延迟")
    expect(loc(".wb-tool-row:visible")).to_have_count(1)
    click("固定到侧栏 · 实机回放")
    page.keyboard.press("Escape")
    page.reload()
    expect(loc("#side .wb-shortcut")).to_have_text("实机回放")
    loc("#side .wb-all").click()
    click("取消固定 · 实机回放")
    page.keyboard.press("Escape")
    expect(loc("#side .wb-shortcut")).to_have_count(0)

    page.set_viewport_size({"width": 390, "height": 800})
    loc("#menu").click()
    click("实验与分析")
    expect(loc('#side a[href="/lab#sweep"]')).to_be_visible()
    page.keyboard.press("Escape")
    expect(loc("#menu")).to_be_focused()
    page.set_viewport_size({"width": 1440, "height": 980})
    page.keyboard.press("Control+k")
    loc('#modal input[type="search"]').fill("延迟")
    page.keyboard.press("Enter")
    expect(loc(".profile-budget")).to_be_visible()
    page.goto(url + "#home")
    expect(loc(".wb-hero")).to_be_visible()

    # A delayed import must not navigate away from another view or open its error dialog there.
    demo_path = "**/api/studio/demo"
    for status, data, notice in (
        (200, {"id": "delayed", "samples": 32}, "示例项目已就绪"),
        (422, {"error": "输入为空"}, "未能创建项目。输入为空"),
    ):
        pending = []
        page.route(demo_path, lambda route: pending.append(route), times=1)
        with page.expect_request(demo_path):
            click("创建图像示例")
        page.goto(url + "#help")
        expect(loc("h1")).to_have_text("使用指南")
        assert len(pending) == 1
        pending.pop().fulfill(status=status, json=data)
        expect(loc("#toast")).to_contain_text(notice)
        expect(loc("#modal")).to_be_hidden()
        expect(loc("h1")).to_have_text("使用指南")
        page.goto(url + "#home")
        expect(loc("h1")).to_have_text("模型项目")

    # Failure to refresh a saved project should never suggest importing it twice.
    page.route(demo_path, lambda route: route.fulfill(json={"id": "saved", "samples": 32}), times=1)
    page.route(
        "**/api/studio/home",
        lambda route: route.fulfill(status=503, json={"error": "列表暂不可用"}),
        times=1,
    )
    click("创建图像示例")
    expect(loc("#toast")).to_contain_text("无需重新导入")
    expect(loc("#modal")).to_be_hidden()
    expect(loc(".upload-status")).to_have_count(0)
    loc('a[href="#learning"]').first.click()
    expect(loc(".gain-chart")).to_contain_text("15 / 28")
    expect(loc(".learn-evidence")).to_contain_text("13 / 28")
    expect(loc(".learn-evidence")).to_contain_text("少于当前适配器")
    loc(".learn-matrix summary").first.click()
    expect(loc(".benchmark-models tbody tr")).to_have_count(6, timeout=15000)
    expect(loc(".benchmark-models tbody tr").first).to_contain_text("17 / 28")
    expect(loc(".benchmark-change")).to_contain_text("14 → 13 / 28")
    page.get_by_text("逐图核对分支与误差", exact=True).click()
    page.get_by_label("模型与批次").select_option("6")
    page.get_by_label("编译对照", exact=True).select_option("parent")
    page.get_by_label("筛选模型图").select_option("lost")
    expect(loc(".benchmark-graphs tbody tr")).to_have_count(5)
    mobile()
    page.set_viewport_size({"width": 320, "height": 812})
    assert loc(".learn-matrix .table-wrap").evaluate_all(
        "els => els.every(x => x.scrollWidth <= x.clientWidth + 1)"
    )
    page.set_viewport_size({"width": 1440, "height": 980})
    loc(".learn-matrix summary").first.click()
    click("逐图复盘")
    expect(loc(".learn-decisions")).to_contain_text("失去命中 2 个")
    expect(loc(".learn-decisions tbody tr")).to_have_count(2)
    page.get_by_label("筛选结果").select_option("all")
    expect(loc(".learn-decisions tbody tr")).to_have_count(8)
    click("下一页")
    expect(loc(".learn-decisions")).to_contain_text("2 / 4")
    page.get_by_label("对照策略", exact=True).select_option("sensitivity")
    with page.expect_download() as item:
        page.get_by_text("导出逐图数据", exact=True).click()
    assert json.loads(item.value.path().read_bytes())["models"] == 28
    click("分批对照")
    expect(loc(".learn-retention")).to_contain_text("15 → 17 / 28")
    expect(loc(".learn-retention")).to_contain_text("15 → 13 / 28")
    click("复盘第 1 批")
    expect(loc(".learn-decisions")).to_contain_text("新增命中 3 个，失去命中 1 个")
    click("复盘第 2 批")
    expect(loc(".learn-decisions tbody tr")).to_have_count(2)
    with page.expect_download() as item:
        page.get_by_text("导出分批数据", exact=True).click()
    assert [r["delta"] for r in json.loads(item.value.path().read_bytes())["batches"]] == [2, -2]
    mobile()
    # Long native retests must not discard the selected batch or fetch its entire report per tick.
    progress = {
        "busy": True,
        "activity": {"status": "running", "phase": "candidate", "completed": 1, "total": 8},
        "last_import": None,
    }
    requests = []
    page.on("request", lambda r: requests.append(r.url) if "/learning/review/" in r.url else None)
    with patch.object(learner, "progress", return_value=progress):
        page.goto(url + "#learning/case-2/history")
        page.reload()
        expect(loc(".learn-retention")).to_contain_text("15 → 13 / 28")
        expect(page.get_by_role("button", name="分批对照")).to_be_in_viewport()
        click("复盘第 2 批")
        page.get_by_label("筛选结果").select_option("all")
        click("下一页")
        requests.clear()
        progress["activity"]["completed"] = 5
        expect(loc(".gain-workspace progress")).to_have_attribute("value", "5")
        expect(loc(".learn-decisions")).to_contain_text("2 / 4")
        assert not requests
    expect(loc(".gain-workspace progress")).to_have_count(0)
    expect(loc(".learn-decisions")).to_contain_text("2 / 4")
    assert not requests
    click("本轮新增")
    page.get_by_text("下一轮还需要哪些数据？", exact=True).click()
    expect(loc(".gain-workspace")).to_contain_text("还差 24")
    mobile()
    click("加入第 1 批")
    expect(loc(".gain-workspace .metric").first).to_contain_text("175")
    page.get_by_label("收集之后完成的量化搜索").check()
    page.get_by_label("数据充足后自动训练候选").check()
    click("保存设置")
    expect(loc(".gain-workspace")).to_contain_text("自动门槛 8 个")
    # An automatic import in another task should notify, without replacing an edit in progress.
    minimum = page.get_by_label("最少新增训练组合")
    minimum.fill("23")
    with patch.object(learner, "last_import", {"added": {"train": 1, "check": 0}, "at": 0}):
        expect(page.get_by_role("button", name="查看最新状态")).to_be_visible(timeout=12000)
        expect(minimum).to_have_value("23")
    minimum.fill("8")
    page.get_by_label("收集之后完成的量化搜索").uncheck()
    click("保存设置")
    expect(loc(".gain-workspace")).to_contain_text("手动学习")
    mobile()
    page.goto(url + "#home")
    expect(loc("#content")).to_contain_text("创建图像示例")
    click("创建图像示例")
    expect(loc(".recipe-side")).to_contain_text("32 份")
    project = page.url
    expect(loc("#content")).to_contain_text("NCHW")
    click("先在 CPU 上试跑")
    expect(loc(".detail-layout")).to_contain_text("浮点输出检查", timeout=45000)
    expect(loc(".detail-layout")).to_contain_text("luma/result")
    click("CPU 试跑的输出范围和 RMS 怎么样？")
    expect(loc(".answer-box")).to_contain_text("未测量量化误差")
    mobile()
    page.goto(project)
    expect(loc(".recipe-side")).to_contain_text("32 份")
    step("data")
    click("预览首个样本")
    expect(loc("#modal canvas")).to_have_count(2)
    page.keyboard.press("Escape")
    mobile()
    step("config")
    expect(loc(".run-actions .primary")).to_have_text("运行前检查")
    click("运行前检查")
    expect(loc(".pf-body")).to_contain_text("32 份独立输入", timeout=30000)
    expect(loc(".pf-body")).to_contain_text("需处理")
    with page.expect_download() as exported:
        click("导出检查 JSON")
    report = json.loads(exported.value.path().read_bytes())
    assert report["dataset"]["unique"] == 32 and report["compilations"] == 0 and not report["ready"]
    mobile()
    page.keyboard.press("Escape")

    # Saved recipes live with the project, independently of the page's local draft.
    click("保存与载入")
    page.get_by_label("配方名称").fill("现场记录 · 验收一")
    click("保存当前配方")
    expect(loc(".rb-entry")).to_contain_text("现场记录 · 验收一")
    page.keyboard.press("Escape")
    page.evaluate("localStorage.clear()")
    page.reload()
    click("保存与载入")
    click("查看并载入")
    expect(loc(".rb-compare").first).to_contain_text("6 次")
    expect(loc(".rb-feedback")).to_contain_text("当前启用的设置一致")
    page.keyboard.press("Escape")
    page.get_by_text("搜索范围与资源上限", exact=True).click()
    page.get_by_label("候选分组", exact=False).first.fill("head/boxes*\nhead/scores*")
    page.get_by_label("最多 FP16 组数", exact=False).first.fill("2")
    click("保存与载入")
    click("查看并载入")
    expect(loc(".rb-diff")).to_have_count(2)
    expect(loc(".rb-compare").first).to_contain_text("FP16 组数上限")
    loc(".rb-book summary").filter(has_text="候选分组").click()
    expect(loc(".rb-samples")).to_contain_text("head/boxes*")
    mobile()
    click("载入到转换设置")
    expect(loc("#modal")).not_to_be_visible()
    expect(page.get_by_label("候选分组", exact=False).first).to_have_value("")
    click("仅生成配方")
    expect(loc(".detail-layout")).to_contain_text("已生成配方", timeout=45000)
    click("样本如何划分？")
    expect(loc(".answer-box")).to_contain_text("校准 16")
    click("复算回答")
    expect(loc(".answer-box")).to_contain_text("复算一致")
    with page.expect_download() as answer:
        click("保存证据 JSON")
    page.get_by_label("选择回答证据").set_input_files(answer.value.path())
    expect(loc(".answer-box")).to_contain_text("重新计算的结果一致")
    click("查看样本")
    expect(loc(".trace-table")).to_contain_text("#1")
    click("看张量")
    expect(loc("#modal canvas")).to_have_count(1)
    page.keyboard.press("Escape")
    with page.expect_download() as downloaded:
        click("导出固定划分")
    split = downloaded.value.path().read_bytes()
    assert len(json.loads(split)["holdout"]) == 8
    with page.expect_download() as downloaded:
        click("下载复现包")
        click("下载 ZIP")
    assert verify_bundle(downloaded.value.path())["passed"]

    # Backup includes finished jobs and the saved recipe. Restore must not switch
    # the current workspace or silently submit a job for the copied project.
    task_url = page.url
    page.goto(url + "#environment/workspace")
    expect(loc(".wm-blank")).to_be_visible()
    click("检查工作区")
    expect(loc(".wm-report")).to_contain_text("工作区检查通过")
    expect(loc(".wm-report")).to_contain_text("配方 1")
    click("创建备份")
    click("取消")
    expect(loc(".wm-backup")).to_have_count(0)
    click("创建备份")
    click("确认创建")
    expect(loc(".wm-backup")).to_have_count(1, timeout=30000)
    click("校验")
    expect(loc(".wm-report")).to_contain_text("备份校验通过", timeout=30000)
    click("恢复副本")
    click("确认恢复")
    expect(loc(".wm-report")).to_contain_text("已恢复到新工作区", timeout=30000)
    expect(loc(".wm-report")).to_contain_text("recovered")
    mobile()
    page.goto(task_url)
    expect(loc(".detail-layout")).to_contain_text("已生成配方")
    with page.expect_download() as exported:
        page.get_by_role("link", name="转换模板", exact=True).click()
    preset = exported.value.path().read_bytes()
    assert json.loads(preset)["kind"] == "rknn-bridge-preset"
    click("导出摘要")
    with page.expect_download() as summary:
        click("下载 HTML 报告")
    content = summary.value.path().read_text(encoding="utf-8")
    assert "配方已生成" in content and "<script" not in content
    page.keyboard.press("Escape")
    mobile()
    page.goto(url + "#home")
    page.get_by_label("筛选项目").fill("active-project-filter")
    expect(loc(".project-row")).to_have_count(0)
    page.goto(project)
    step("data")
    upload("选择固定划分清单", "split.json", split)
    expect(loc(".recipe-side")).to_contain_text("使用固定分组")
    page.reload()
    expect(loc(".recipe-side")).to_contain_text("请重新载入固定清单")
    click("恢复自动划分")
    click("归档项目")
    loc("#modal .primary").click()
    expect(loc("h1")).to_have_text("模型项目")
    # Active project filters do not hide an unrelated record in the archive.
    page.goto(url + "#archive")
    expect(page.get_by_label("筛选项目")).to_have_value("")
    expect(loc(".project-row")).to_have_count(1)
    page.get_by_label("筛选项目").fill("no-such-project")
    expect(loc(".project-row")).to_have_count(0)
    page.goto(url + "#home")
    page.goto(url + "#archive")
    expect(page.get_by_label("筛选项目")).to_have_value("no-such-project")
    page.get_by_label("筛选项目").fill("")
    click("恢复 双输出示例")
    loc("#modal .primary").click()
    expect(loc(".recipe-side")).to_contain_text("查看最近任务")

    upload("选择 ONNX 模型", "换行 & 测试.onnx", make_model(branched=True).SerializeToString())
    expect(loc("h1")).to_have_text("换行 & 测试")
    click("复用设置")
    loc("#modal input[type=file]").set_input_files(
        {"name": "preset.json", "buffer": preset, "mimeType": "application/json"}
    )
    click("核对兼容性")
    expect(loc("#modal")).to_contain_text("端口匹配")
    mobile()
    click("应用到草稿")
    expect(loc('.stepper a[href$="/data"]')).to_have_attribute("aria-current", "step")
    image = BytesIO()
    Image.new("RGB", (15, 21), (7, 2, 9)).save(image, "PNG")
    page.get_by_label("选择样本文件", exact=True).set_input_files(
        [
            {"name": name, "buffer": buf, "mimeType": "image/png"}
            for name, buf in (
                ("a.png", image.getvalue()),
                ("b.png", image.getvalue()),
                ("c.png", b"invalid"),
            )
        ]
    )
    expect(loc(".upload-details")).to_contain_text("新增 1 · 重复 1 · 跳过 0 · 失败 1")
    click("预览首个样本")
    expect(loc("#modal")).to_contain_text("补边")
    page.keyboard.press("Escape")
    mobile()

    page.goto(url + "#home")
    loc(".project-examples summary").click()
    loc(".example").nth(1).click()
    expect(loc("h1")).to_contain_text("帧能量")
    step("data")
    click("预览首个样本")
    expect(loc("#modal .wave canvas")).to_have_count(1)
    page.keyboard.press("Escape")
    page.goto(url + "#home")
    loc(".project-examples summary").click()
    loc(".example").nth(2).click()
    expect(loc("#recordSelect")).to_have_value("mnist")
    expect(loc("#studioHome")).to_be_visible()
    loc("#studioHome").click()
    expect(loc("h1")).to_have_text("模型项目")
    expect(loc(".project-row")).to_have_count(3)
    click("部署与评测")
    page.get_by_role("link", name="语言模型验收").click()
    expect(loc("#recordSelect")).to_have_value("qwen-confirmation")
    expect(loc(".language-review")).to_contain_text("330 / 353")
    loc("#studioHome").click()
    expect(loc("h1")).to_have_text("模型项目")
    loc(".project-examples summary").click()
    loc(".example").nth(3).click()
    expect(loc(".profile-budget")).to_contain_text("39 / 768")
    loc(".profile-budget input").fill("2")
    expect(loc(".profile-budget")).to_contain_text("2 / 768")
    click("板端 P95 能控制在 1 ms 内吗？")
    expect(loc(".answer-box")).to_contain_text("39/768")
    expect(loc(".answer-box")).to_contain_text("历史实测")
    expect(loc(".answer-box")).not_to_contain_text("undefined")
    expect(loc(".answer-box")).not_to_contain_text("null")
    click("在图中试算 1 ms")
    expect(loc(".profile-budget input")).to_have_value("1")
    expect(loc(".profile-budget")).to_contain_text("39 / 768")
    click("复算回答")
    expect(loc(".answer-box")).to_contain_text("复算一致")
    page.get_by_label("询问本次任务").fill("那放宽到 2 ms 呢？")
    click("提问")
    expect(loc(".inquiry-timing")).to_contain_text("2/768")
    page.get_by_label("询问本次任务").fill("哪两次？")
    click("提问")
    expect(loc(".inquiry-headline")).to_contain_text("第 21 次")
    expect(loc(".inquiry-headline")).to_contain_text("第 27 次")
    click("新对话")
    expect(loc(".inquiry-headline")).to_have_count(0)
    loc(".inquiry .wb-questions summary").click()
    click("普通 PTQ 和推荐方案的误差、体积差多少？")
    expect(loc(".trial-comparison")).to_contain_text("-91.40%")
    expect(loc(".trial-comparison")).to_contain_text("-3047")
    page.set_viewport_size({"width": 320, "height": 812})
    assert loc(".trial-card .table-wrap").evaluate("el => el.scrollWidth <= el.clientWidth")
    mobile()
    click("复算回答")
    expect(loc(".answer-box")).to_contain_text("复算一致")
    with page.expect_download() as saved:
        click("保存证据 JSON")
    page.get_by_label("选择回答证据").set_input_files(saved.value.path())
    expect(loc(".answer-box")).to_contain_text("重新计算的结果一致")
    expect(loc(".trial-comparison")).to_contain_text("-100.00%")
    page.get_by_label("询问本次任务").fill("T03 与 T02 对比")
    click("提问")
    expect(loc(".trial-comparison")).to_contain_text("+11738")
    expect(loc(".trial-comparison")).to_contain_text("—")
    click("复算回答")
    expect(loc(".answer-box")).to_contain_text("复算一致")
    with page.expect_download() as downloaded:
        page.get_by_text("逐次计时 CSV", exact=True).click()
    assert len(downloaded.value.path().read_bytes().splitlines()) == 769
    pending = []

    def check_navigation(request):
        pending.append((loc(".ask-form").count(), loc("#content [role=status]").count()))
        request.continue_()

    page.route("**/api/studio/spatial", check_navigation, times=1)
    page.get_by_role("link", name="大张量复测").click()
    expect(loc("#content")).to_contain_text("34 / 1024")
    assert pending == [(0, 1)], "Controls from the previous job were available during navigation"
    page.get_by_label("试算单次预算 / ms").fill("100")
    expect(loc("#content")).to_contain_text("0 / 1024")
    page.get_by_text("运行器与输出指纹", exact=True).click()
    expect(loc("#content")).to_contain_text("样本 #8")
    mobile()
    page.get_by_role("link", name="同芯调度", exact=True).click()
    expect(loc("#content")).to_contain_text("可选部署包 0 / 2")
    mobile()
    page.get_by_role("link", name="查看实机对照回放").click()
    expect(loc(".arm-0")).to_contain_text("678 / 3200")
    expect(loc(".arm-1")).to_contain_text("28 / 3200")
    page.get_by_label("统一预算 / ms").fill("2")
    expect(loc(".arm-1")).to_contain_text("2 / 3200")
    click("恢复原预算")
    expect(loc(".arm-1")).to_contain_text("首轮 20 次")
    click("如果预算放宽到 2 ms 呢？")
    expect(loc(".answer-box")).to_contain_text("分核超时 2/3200")
    click("复算回答")
    expect(loc(".answer-box")).to_contain_text("复算一致")
    with page.expect_download() as downloaded:
        page.get_by_text("逐轮 CSV", exact=True).click()
    assert len(downloaded.value.path().read_bytes().splitlines()) == 6401
    mobile()
    loc('a[href="#learning"]').first.click()
    click("创建三分支示例")
    click("估算完整对照预算")
    expect(loc("#modal")).to_contain_text("完整对照最多需要 8 次编译")
    page.get_by_label("候选分组数").select_option("8")
    expect(loc("#modal")).to_contain_text("完整对照最多需要 38 次编译")
    mobile()
    page.get_by_label("候选分组数").select_option("3")
    click("应用到草稿")
    expect(page.get_by_label("编译预算", exact=False).first).to_have_value("8")
    expect(page.get_by_label("搜索策略", exact=False).first).to_have_value("sensitivity_only")
    expect(page.get_by_label("最多 FP16 组数", exact=False).first).to_have_value("2")
    label_comparison(page, url)
    assert not errors, errors
    page.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", help="Optional Chromium or Edge executable")
    args = parser.parse_args()
    with patch.object(health.shutil, "which", return_value=None):
        offline = health.diagnose()
    with (
        tempfile.TemporaryDirectory(prefix="Studio ") as tmp,
        patch("rknn_bridge.studio.http.diagnose", return_value=offline),
        create_server(Path(tmp) / "本地项目", model="") as server,
        sync_playwright() as pw,
    ):
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            browser = pw.chromium.launch(headless=True, executable_path=args.browser)
            try:
                exercise(browser, f"http://127.0.0.1:{server.server_port}/", server.learning)
            finally:
                browser.close()
        finally:
            server.shutdown()
            thread.join(5)
    print("Studio recipes, preflight, imports, worker, answers, backup, restore, archive and mobile views OK")


if __name__ == "__main__":
    main()
