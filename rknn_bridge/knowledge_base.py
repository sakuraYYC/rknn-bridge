"""Read-only, in-memory BM25 retrieval over local RKNN notes and text PDFs."""

import hashlib
import io
import math
import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from .scale_evidence import DOCUMENT, METHODS, method_keys, scale_lookup


ROOT = Path(__file__).resolve().parent
MAX_FILES = 128
MAX_BYTES = 64 * 1024 * 1024
MAX_CHUNKS = 6000
CHUNK = 480
# Common glyph substitutions in Chinese PDF text layers. A compatibility
# normalization alone turns the radical ⼾ into the traditional character 戶.
_PDF_GLYPHS = str.maketrans({"⼾": "户", "⻅": "见", "⻓": "长", "⻚": "页", "⻔": "门", "⻋": "车"})
_STOP = set("么是 怎么 如何 可以 为什 么办 的是 有什 什么 一下 请问 怎样 我想 这个 哪些 一个 需要 "
            "时候 应该 能否 能不 有没有 还有 哪个 现在 出现 结果 进行".split())
_ALIASES = {
    "精度掉点": "准确率 误差", "掉点": "准确率", "过拟合": "留出集", "混精": "混合精度",
    "部署速度": "板端延迟", "模型大小": "模型体积", "数据穿越": "数据泄漏",
    "量化分支": "混合量化", "准确度": "准确率", "校准图片": "校准集",
    "top1": "top-1", "holdout": "留出", "latency": "板端延迟", "layout": "布局",
    "calibration": "校准", "hybrid": "混合精度", "报错": "错误",
    "组合": "单独 组合分支", "协同": "组合分支", "相互作用": "组合分支",
    "选择分支": "候选分支 选层", "预算": "编译次数 搜索",
}


def tokens(text):
    text = unicodedata.normalize("NFKC", text).lower()
    for word in re.findall(r"[a-z0-9_]+|[\u3400-\u9fff]+", text):
        if word.isascii():
            if len(word) > 1:
                yield word
                if "_" in word:
                    yield from (s for s in word.split("_") if len(s) > 1)
        else:
            for i in range(len(word) - 1):
                token = word[i:i + 2]
                if token not in _STOP:
                    yield token


def _case_code(text):
    return unicodedata.normalize("NFKC", text).casefold()


def _named_case(text, name):
    # A Latin project code may touch Chinese text, but Cedar1 must not
    # match Cedar17. Chinese names can be embedded in a sentence.
    left = r"(?<![a-z0-9_])" if name[0].isascii() else ""
    right = r"(?![a-z0-9_])" if name[-1].isascii() else ""
    return re.search(left + re.escape(name) + right, text)


def _document_lines(text, pdf):
    """Join hard-wrapped PDF prose, retaining the original extracted line range."""
    pending = previous = ""
    first = last = 0
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not pdf:
            if line:
                yield number, number, line
            continue
        # Some PDF fonts use Kangxi Radicals for ordinary Chinese characters
        # and ligatures such as ﬁ. Preserve fullwidth punctuation and symbols.
        line = re.sub(r"[\u2e80-\u2fdf\ufb00-\ufb06]", lambda m: unicodedata.normalize("NFKC", m[0]),
                      line.translate(_PDF_GLYPHS))
        line = line.replace("\xa0", " ")
        if re.fullmatch(r"-\s*\d+\s*-", line):
            line = ""
        boundary = re.match(r"^(?:#|[-•●]|(?:\d+\.)+\s*|[A-Za-z_]\w*\s*[:：]|API\s|参数\s|描述\s|返回值\s)", line)
        if (line and pending and not boundary and len(pending) + len(line) < CHUNK
                and not re.match(r"^\d+(?:\.\d+)+\s+\S+$", previous)
                and len(previous) >= 26 and not pending.endswith(("。", "？", "！", ".", ":", "：", "；", ";"))
                and re.search(r"[\u3400-\u9fff]", previous + line)):
            space = " " if pending[-1].isascii() and line[0].isascii() else ""
            pending += space + line
        else:
            if pending:
                yield first, last, pending
            pending, first = line, number
        previous, last = line, number
    if pending:
        yield first, last, pending


def _sections(text, fallback, *, pdf=False):
    """Split along headings first and line boundaries second; preserve provenance."""
    title, start, end, body = fallback, 1, 1, ""
    for line_no, last_line, line in _document_lines(text, pdf):
        heading = re.match(r"^#{1,6}\s+(.+)", line)
        if heading:
            if body:
                yield title, start, end, body
            title, body = heading[1][:140], ""
            continue
        for i in range(0, len(line), CHUNK):
            part = line[i:i + CHUNK]
            if body and len(body) + len(part) + 1 > CHUNK:
                yield title, start, end, body
                body = ""
            if not body:
                start = line_no
            body = (body + "\n" + part).strip()
            end = last_line
    if body:
        yield title, start, end, body


def _pages(path, payload):
    if path.suffix.lower() != ".pdf":
        yield None, payload.decode("utf-8-sig")
        return
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ValueError('读取 PDF 需要安装可选依赖 pip install "rknn-bridge[pdf]"。') from exc
    try:
        reader = PdfReader(io.BytesIO(payload))
        if reader.is_encrypted or len(reader.pages) > 800:
            raise ValueError("encrypted or too many pages")
        for page, item in enumerate(reader.pages, 1):
            yield page, item.extract_text() or ""
    except Exception as exc:
        raise ValueError(f"无法读取 {path.name} 的文字层，请检查文件或另存为 UTF-8 文本。") from exc


def _files(directory):
    yield ROOT / "lab_guide.md", "lab_guide.md", "guide"
    for path in sorted((ROOT / "knowledge").glob("*.md")):
        yield path, path.name, "case" if path.name in ("cases.md", DOCUMENT) else "guide"
    if directory is None:
        return
    directory = Path(directory).resolve()
    if not directory.is_dir():
        raise ValueError("知识库目录不存在，请指定含 Markdown、TXT 或 PDF 的本地目录。")
    # Never follow directories linked outside the explicitly chosen notes.
    paths = []
    for path in directory.rglob("*"):
        if path.suffix.lower() not in (".md", ".txt", ".pdf") or path.is_symlink():
            continue
        relative = path.relative_to(directory)
        if (any(p.startswith(".") for p in relative.parts) or not path.is_file()
                or not path.resolve().is_relative_to(directory)):
            continue
        paths.append((path, relative.as_posix()))
        if len(paths) > MAX_FILES:
            raise ValueError(f"本地知识库最多支持 {MAX_FILES} 份文件，请缩小目录范围。")
    if not paths:
        raise ValueError("目录中没有可用的 Markdown、TXT 或 PDF 文件。")
    for path, relative in sorted(paths):
        yield path, relative, "case" if relative.lower().endswith(".case.md") else "local"


class KnowledgeBase:
    def __init__(self, directory=None):
        self.chunks = []
        self.documents = []
        self.postings = defaultdict(list)
        self.lengths = []
        self.cases = defaultdict(list)
        self.scale_pages = {}
        self.numbered_cases = set()
        size = 0
        for path, name, kind in _files(directory):
            measured = path == ROOT / "knowledge" / DOCUMENT
            with path.open("rb") as stream:
                payload = stream.read(MAX_BYTES - size + 1)
            size += len(payload)
            if size > MAX_BYTES:
                raise ValueError("知识库原文件合计超过 64 MiB。")
            digest = hashlib.sha256(payload).hexdigest()
            start = len(self.chunks)
            for page, text in _pages(path, payload):
                for title, first, last, excerpt in _sections(text, path.stem, pdf=page is not None):
                    if len(self.chunks) >= MAX_CHUNKS:
                        raise ValueError(f"知识库超过 {MAX_CHUNKS} 个片段，请缩小目录范围。")
                    counts = Counter(tokens(title + " " + title + " " + excerpt))
                    if not counts:
                        continue
                    idx = len(self.chunks)
                    self.chunks.append({"document": name, "kind": kind, "sha256": digest, "page": page,
                                        "lines": [first, last], "title": title, "excerpt": excerpt})
                    if measured:
                        # The scale table has a dedicated exact index. Its repetitive
                        # rows must not swamp generic manual or case retrieval.
                        lines = excerpt.splitlines()
                        if len(lines) != len(METHODS) or any(
                            label not in line for (label, _), line in zip(METHODS.values(), lines, strict=True)
                        ):
                            raise ValueError("内置压力实验表与量化方法不匹配。")
                        self.scale_pages[title.split()[0]] = self.chunks[idx]
                        self.lengths.append(0)
                        continue
                    self.lengths.append(sum(counts.values()))
                    for term, freq in counts.items():
                        self.postings[term].append((idx, freq))
            count = len(self.chunks) - start
            if not count:
                raise ValueError(f"{path.name} 没有可检索的文字，请先将扫描件转换为文本。")
            document = {"document": name, "kind": kind, "sha256": digest, "chunks": count}
            if name.lower().endswith(".case.md"):
                first = self.chunks[start]["title"]
                alias, _, marker = first.rpartition(" · ")
                alias = alias.strip()
                if marker in ("混合精度量化验收", "量化评估报告") and alias:
                    document["case_name"] = alias
                    code = _case_code(alias)
                    self.cases[code].append((name, start))
                    match = re.fullmatch(r"([a-z][a-z_-]{2,})\d+", code)
                    if match:
                        self.numbered_cases.add(match[1])
            self.documents.append(document)
        self.corpus_size = len(self.chunks) - len(self.scale_pages)
        self.average = sum(self.lengths) / self.corpus_size

    def info(self):
        return {"documents": self.documents, "chunks": len(self.chunks), "retriever": "BM25",
                "indexed_scales": list(self.scale_pages)}

    def case_scope(self, question):
        """Resolve exactly one named experiment, or abstain on an ambiguous ID.

        The explicit @{name} form works even when no related case is indexed.
        For a known numbered series like Cedar17, a typo such as Cedar19 must
        never silently fall through to a different experiment.
        """
        text = _case_code(question)
        refs = set(re.findall(r"@\{([^{}]+)\}", text))
        remainder = re.sub(r"@\{[^{}]+\}", " ", text)
        refs.update(code for code in self.cases if _named_case(remainder, code))
        for prefix, number in re.findall(r"(?<![a-z0-9_])([a-z][a-z_-]{2,})(\d+)(?![a-z0-9_])", remainder):
            if prefix in self.numbered_cases:
                refs.add(prefix + number)
        refs.update(re.findall(r"(?<![a-z0-9_])case[a-f0-9]{12}(?![a-z0-9_])", remainder))
        if not refs:
            return None
        matches = self.cases.get(next(iter(refs)), ())
        if len(refs) != 1 or len(matches) != 1:
            return False
        return matches[0]

    def _report_lookup(self, scope, question):
        # A single digit is not a BM25 token. Resolve it exactly when the
        # caller names a report, including unknown or conflicting requests.
        name, start = scope
        if not self.chunks[start]["title"].endswith(" · 量化评估报告"):
            return None
        text = re.sub(r"@\{[^{}]+\}", " ", _case_code(question))
        pattern = r"(?:类别|数字|class(?:\s*id)?)\s*[:#]?\s*([+-]?\d+(?:\.\d+)?)((?:\s*[,、和与及]\s*\d+)*)"
        matches = re.findall(pattern, text)
        if not matches:
            return None
        labels = {x for value, more in matches for x in [value, *re.findall(r"\d+", more)]}
        if len(labels) != 1:
            return []
        suffix = " · 类别 " + labels.pop() + " 的召回率"
        hits = []
        for idx in range(start + 1, len(self.chunks)):
            chunk = self.chunks[idx]
            if chunk["document"] != name:
                break
            if chunk["title"].endswith(suffix):
                hits.append({**chunk, "id": "K1", "score": None, "match": "class"})
        return hits if len(hits) == 1 else []

    def search(self, question, k=3, *, titles=None):
        if not isinstance(question, str) or not 1 <= len(question.strip()) <= 1000:
            raise ValueError("问题需要 1 到 1000 个字符。")
        if type(k) is not int or not 1 <= k <= 8:
            raise ValueError("检索数量需要是 1 至 8 的整数。")
        original = set(tokens(question))
        extra = set(tokens(" ".join(v for word, v in _ALIASES.items() if word in question.lower())))
        scores = Counter()
        n = len(self.chunks)
        scope = self.case_scope(question) if titles is None else None
        if scope is False:
            return []
        if not scope and titles is None:
            measured = scale_lookup(self.scale_pages, question)
            if measured is not None:
                return measured
        if scope:
            measured = self._report_lookup(scope, question)
            if measured is not None:
                return measured
            # Give the actual verdict precedence over a single passing
            # output when the question only names the experiment.
            scores[scope[1]] = 3.0
            for idx in range(scope[1] + 1, n):
                item = self.chunks[idx]
                if item["document"] != scope[0]:
                    break
                if item["title"].endswith("没有推荐模型的原因"):
                    scores[idx] = 2.5
        for term in sorted(original | extra):
            hits = self.postings.get(term, ())
            if not hits:
                continue
            idf = math.log1p((self.corpus_size - len(hits) + 0.5) / (len(hits) + 0.5))
            parameter = (re.compile(r"(?:^|\n)(?:参数\s+)?" + re.escape(term) + r"\s*[:：]", re.I)
                         if "_" in term and term in original else None)
            for i, freq in hits:
                if scope and self.chunks[i]["document"] != scope[0]:
                    continue
                if titles is not None and self.chunks[i]["title"] not in titles:
                    continue
                weight = 1 if term in original else 0.7
                if parameter and parameter.search(self.chunks[i]["excerpt"]):
                    # Prefer the API definition to examples that merely pass
                    # a keyword argument in code.
                    weight *= 2.8
                scores[i] += weight * idf * freq * 2.2 / (freq + 1.2 * (0.25 + 0.75 * self.lengths[i] / self.average))
        results, seen = [], set()
        methods = method_keys(question)
        if not scope and titles is None and methods:
            for idx in list(scores):
                item = self.chunks[idx]
                matching = method_keys(item["title"] + " " + item["excerpt"])
                if item["kind"] == "case" and not methods.issubset(matching):
                    del scores[idx]
                elif methods.intersection(matching):
                    scores[idx] *= 1.8
        if any("_" in token for token in original) and re.search(r"参数|作用|含义|默认|取值|解释|用途", question):
            for idx in scores:
                excerpt = self.chunks[idx]["excerpt"]
                if not re.search(r"[\u3400-\u9fff]", excerpt) and re.search(r"\w+\s*=\s*\S", excerpt):
                    scores[idx] *= 0.55
        best = max(scores.values(), default=0)
        for idx in sorted(scores, key=lambda i: (-scores[i], i)):
            chunk = self.chunks[idx]
            if scores[idx] < 0.15 * best:
                break
            if chunk["excerpt"] in seen:
                continue
            seen.add(chunk["excerpt"])
            results.append({**chunk, "id": f"K{len(results) + 1}", "score": round(scores[idx], 4)})
            if len(results) == k:
                break
        return results


@lru_cache(maxsize=1)
def bundled():
    return KnowledgeBase()
