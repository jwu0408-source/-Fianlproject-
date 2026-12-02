"""doc_agent.py 가드레일 테스트. API·Ollama 없이 가짜 LLM/임베딩/감독으로 돌린다.
사용: python test_agent.py <corpus_v3 폴더> <PDF> [verify_1110.py]
원본 코퍼스는 건드리지 않고 임시 사본에서만 돌린다."""
import hashlib
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import doc_agent as A
import doc_pipeline as P

SRC, PDF = Path(sys.argv[1]), Path(sys.argv[2])
VERIFIER = Path(sys.argv[3]) if len(sys.argv) > 3 else SRC.parent / "참고_코퍼스밖" / "verify_1110.py"
TMP = Path(tempfile.mkdtemp(prefix="agent_test_"))
STEM = PDF.stem
passed = []


def digest(d: Path) -> str:
    return hashlib.md5("".join(f"{f.name}{f.read_bytes().hex()}" for f in sorted(d.glob("*.md"))).encode()).hexdigest()


def fresh(name: str, **kw):
    c = TMP / name / "corpus"
    shutil.copytree(SRC, c, ignore=shutil.ignore_patterns("참고_코퍼스밖"))
    cfg = A.Config(corpus=c, out=TMP / name / "out", verifier=kw.pop("verifier", VERIFIER), **kw)
    return c, cfg


class Script:
    def __init__(self, steps):
        self.steps, self.i = list(steps), 0

    def step(self, messages):
        if self.i >= len(self.steps):
            return [{"type": "text", "text": "끝"}]
        n, a = self.steps[self.i]
        self.i += 1
        return [{"type": "tool_use", "id": f"s{self.i}", "name": n, "input": a}]


def tools(out: Path, stem: str = STEM):
    return [(t["tool"], json.loads(t["result"])) for t in json.loads((out / f"{stem}_agent_log.json").read_text(encoding="utf-8"))["transcript"]]


def ok(name):
    passed.append(name)
    print("  통과 -", name)


def log(cfg) -> str:
    return (cfg.out / "변경기록.csv").read_text(encoding="utf-8-sig")


def prop(cfg, stem=STEM):
    return json.loads((cfg.out / "승인대기" / stem / "proposal.json").read_text(encoding="utf-8"))


def item_file(cfg, kind, stem=STEM) -> Path:
    it = next(i for i in prop(cfg, stem)["items"] if i["kind"] == kind)
    return cfg.out / "승인대기" / stem / "items" / it["file_name"]


def ids(cfg, stem=STEM) -> dict:
    return {i["kind"]: i["id"] for i in prop(cfg, stem)["items"]}


def answers(m: dict, reason="기준과 다름"):
    def ask(prompt):
        if "거부 사유" in prompt:
            return reason
        return m.get(re.search(r"\[(\d+)\]", prompt).group(1), "s")
    return ask


GUIDE_SRC = P.corpus_sections(SRC / "18_서류전형가이드.md")[0].split("\n", 1)[1].strip()
EXIST_TITLE = re.sub(r"^## \d+\. ", "", [l for l in (SRC / "09_인재상.md").read_text(encoding="utf-8").splitlines() if re.match(r"## \d+\. ", l)][0])


class HRLLM(A.AgentStubLLM):
    def __init__(self, title="상호존중"):
        self.title = title

    def ask(self, system, user, max_tokens=4096):
        if "인재상과 인재상 행동 지표에 추가할 가치" in system:
            val = lambda code, title, text: {
                "code": code, "title": title, "definition": text,
                "indicators": ["의견을 끝까지 듣는다.", "반대 의견도 근거로 검토한다.", "결정 뒤에는 함께 실행한다."],
                "levels": "1단계는 듣기만 한다 3단계는 반영한다 5단계는 팀 규칙으로 만든다",
                "resume_evidence": "협업 갈등을 조정한 구체 서술과 결과가 있어야 한다.", "question_direction": "의견이 달랐던 경험을 묻는다.",
                "proxy_ban": "직책, 팀 규모", "value_text": f"저희는 {title}하는 사람을 찾습니다. 결정 뒤에는 함께 실행합니다.", "evidence": "문서 3장"}
            return json.dumps({"additions": [val("ZZZ", self.title, "동료의 의견을 끝까지 듣고 반영한다."),
                                             val("QQQ", EXIST_TITLE, "이미 있는 가치")]}, ensure_ascii=False)
        if "비기술 문서 분류" in system:
            return json.dumps({"is_hr": True, "summary": "채용·평가 정책 요약", "reason": "인사 문서"}, ensure_ascii=False)
        if "서류 전형 가이드를 보강" in system:
            return json.dumps({"additions": [
                {"topic": "경력 증빙 확인", "text": "지원자가 적은 경력은 이력서의 근거 서술로 확인하고, AI 는 의견만 붙이며 판단은 면접 담당자가 한다. " * 2, "reason": "정책 문서 4절"},
                {"topic": "채용 절차 중복", "text": GUIDE_SRC, "reason": "중복 시험"}],
                "conflicts": [{"existing": "필수 언어 규칙", "new": "코딩 테스트 언어 자유", "why": "기존은 Java·Python 만"}]}, ensure_ascii=False)
        return super().ask(system, user, max_tokens)


class NoneLLM(A.AgentStubLLM):
    """인사도 기술도 아니라고 답하는 LLM(무관한 문서)."""
    def ask(self, system, user, max_tokens=4096):
        if "비기술 문서 분류" in system:
            return json.dumps({"is_hr": False, "summary": "", "reason": "회사와 무관"}, ensure_ascii=False)
        if "기술 문서 분류" in system:
            return json.dumps({"is_tech": False, "reason": "요리 문서"}, ensure_ascii=False)
        return super().ask(system, user, max_tokens)


EMB = P.HashEmbedder()
HR_STEPS = [("read_document", {}), ("classify", {}), ("set_label", {"label": "비기술", "hr_content": True, "reason": "채용 정책 문서"}),
            ("translate_and_store", {}), ("propose_talent_values", {}), ("propose_screening_guide_update", {}), ("submit_for_approval", {}),
            ("finish", {"summary": "끝"})]
print(f"임시 폴더 {TMP}")

# ---- 0. 형식 검사·번호 재부여 단위 시험 ----
print("[0] 형식 검사와 번호 재부여")
hrq = A.build_hrq({"dept": "AI", "headcount": {"신입": 1, "주니어": 2, "시니어": 0}, "reason": "이유 " * 20, "nontech": "일하는 방식 " * 6,
                   "requirements": [{"title": f"요건 {i}", "kind": "필수", "levels": ["신입", "주니어"], "text": "경험이 있다. " * 3} for i in range(1, 4)]}, "신제품", "NEW")
assert A.check_block("hrq", hrq) == [], A.check_block("hrq", hrq)
assert A.check_block("hrq", hrq.replace("tier=0", "tier=9"))
assert A.check_block("hrq", re.sub(r"(?m)^- 요건: .*$", "", hrq, count=1))
assert A.check_block("guide", "## 서류 전형 가이드 — 주제\n본문만 있고 META 없음 " * 3)
assert A.check_block("talent09", "## 가치\n<!--meta: sec=s1; dept=AI; level=신입; ct_band=하-->\n본문 본문 본문 본문 본문 본문")
assert A.check_block("talent16", "## ABC 제목\n<!--meta: doc=TAL-02; x-->\n- 정의: a")
cur = "## 1. 가\n<!--meta: sec=s4; dept=AI; level=신입; ct_band=하-->\n본\n\n## 2. 나\n<!--meta: sec=s5; dept=AI; level=신입; ct_band=하-->\n본\n"
rn = A.renumber("talent09", "## 1. 새값\n<!--meta: sec=s1; dept=AI; level=신입; ct_band=하-->\n본문", cur)
assert rn.startswith("## 3. 새값") and "sec=s6" in rn
rn = A.renumber("guide", "## 서류 전형 가이드 — a\n<!--meta: sec=s0; dept=AI; level=신입; ct_band=하-->\nx\n## 서류 전형 가이드 — b\n<!--meta: sec=s0; dept=AI; level=신입; ct_band=하-->\ny", cur)
assert "sec=s6" in rn and "sec=s7" in rn
rn = A.renumber("talent16", "## ABC 제목\n<!--meta: doc=TAL-02-->", "## ABC 기존\n")
assert not rn.startswith("## ABC ") and rn.startswith("## NV")
ok("형식 검사가 잘못된 수정본을 잡고, 번호·코드는 승인 시점 문서 기준으로 다시 정해짐")

# ---- 1. 기술 경로: 반영 + 07 + 인력 요청서 승인 + 재실행 ----
print("[1] 기술 경로")
c, cfg = fresh("tech")
before = digest(c)
r = A.process_pdf(PDF, cfg, supervisor=A.StubSupervisor(), base_llm=A.AgentStubLLM(), embedder=EMB)
assert r["status"] == "승인대기/반영" and r["version"] == 1, r
assert "doc=ISS-DRY-01;" in (c / "07_장애해결필요과제.md").read_text(encoding="utf-8")
assert "HRQ-AI-DRY" not in (c / "17_부서인력요청서.md").read_text(encoding="utf-8"), "승인 전에 17번이 바뀜"
assert {i["kind"] for i in prop(cfg)["items"]} == {"hrq", "jd", "card"} and sum(i["kind"] == "hrq" for i in prop(cfg)["items"]) == 2
assert (cfg.out / "코퍼스_버전.jsonl").exists() and "승인 대기" in log(cfg) and "백업" in log(cfg)
ok("기술 문서·장애 과제(07) 반영, 인력 요청서(17)는 승인 대기로만 올라감")
res = A.approve(cfg, STEM, yes=True)
assert res["ok"] and sorted(res["applied"])[:2] == ["01", "02"] and res["version"] == 2, res
t17 = (c / "17_부서인력요청서.md").read_text(encoding="utf-8")
assert "doc=HRQ-AI-DRY;" in t17 and "doc=HRQ-BE-DRY;" in t17 and not A.list_pending(cfg.out)
ok("승인하면 17번에 새 제품 인력 요청서 추가, 검증 통과(문서 META·섹션 META·related 포함)")
r2 = A.process_pdf(PDF, cfg, supervisor=A.StubSupervisor(), base_llm=A.AgentStubLLM(), embedder=EMB)
assert r2["version"] == 3 and (c / "07_장애해결필요과제.md").read_text(encoding="utf-8").count("doc=ISS-DRY-01;") == 1
assert "교체됨" in log(cfg)
ok("같은 PDF 재실행은 07 과제를 교체(중복 생성 없음)")

# ---- 2. 인사 경로: 수정 승인 / 일부 거부 / 나중에 ----
print("[2] 인사 경로와 담당자 수정")
c, cfg = fresh("hr")
before = digest(c)
r = A.process_pdf(PDF, cfg, supervisor=Script(HR_STEPS[:-1] + [("propose_tech_docs", {}), ("finish", {"summary": "끝"})]),
                  base_llm=HRLLM(), embedder=EMB)
t = dict(tools(cfg.out))
assert digest(c) == before, "승인 전에 코퍼스가 바뀜"
assert t["propose_tech_docs"].get("error"), "비기술 문서에서 기술 문서 생성이 허용됨"
assert {i["status"] for i in t["propose_talent_values"]["items"]} == {"승인 요청 후보", "이미 있어 제외"}
gi = t["propose_screening_guide_update"]
assert {i["status"] for i in gi["items"]} == {"승인 요청 후보", "중복으로 제외"} and gi["conflicts"], gi
assert sorted(ids(cfg)) == ["guide", "talent09", "talent16"] and "승인대기" in r["status"]
assert "충돌 표시" in log(cfg) and "중복으로 제외" in log(cfg)
ok("승인 전 코퍼스 불변, 중복(제목·유사도) 제외, 가이드 충돌은 표시만, 비기술에서 기술 문서 생성 거부")
f9 = item_file(cfg, "talent09")
f9.write_text(f9.read_text(encoding="utf-8").replace("저희는", "우리는 [담당자 보완]"), encoding="utf-8")
rows = A.review(cfg, STEM)
assert [x["edited"] for x in rows if x["kind"] == "talent09"] == [True] and "[담당자 보완]" in next(x["diff"] for x in rows if x["kind"] == "talent09")
assert all(not x["errors"] for x in rows)
ok("담당자가 고치면 review 가 원본과의 차이를 보여 줌")
I = ids(cfg)
res = A.approve(cfg, STEM, ask=answers({I["talent09"]: "y", I["talent16"]: "n", I["guide"]: "s"}, reason="행동 지표가 기준과 다름"))
assert res["ok"] and res["applied"] == [I["talent09"]] and res["rejected"] == [I["talent16"]] and res["left"] == [I["guide"]], res
t09, t16 = (c / "09_인재상.md").read_text(encoding="utf-8"), (c / "16_인재상_행동지표.md").read_text(encoding="utf-8")
assert "[담당자 보완]" in t09 and "저희는 상호존중" not in t09, "수정본이 아니라 원본이 들어감"
assert "상호존중" not in t16 and "doc=GDE" in (c / "18_서류전형가이드.md").read_text(encoding="utf-8")
assert "경력 증빙 확인" not in (c / "18_서류전형가이드.md").read_text(encoding="utf-8")
lg = log(cfg)
assert "수정 있음" in lg and "행동 지표가 기준과 다름" in lg and "반려" in lg
done = cfg.out / "승인대기" / "처리됨" / STEM
assert (done / f"{I['talent09']}_승인.diff").exists() and (done / f"{I['talent16']}_반려.md").exists()
assert [i["id"] for i in prop(cfg)["items"]] == [I["guide"]]
ok("수정본이 그대로 반영됨, 거부한 항목은 사유와 함께 기록, '나중에'는 대기열에 남음, 수정 diff 보관")
res = A.approve(cfg, STEM, yes=True)
assert res["ok"] and "경력 증빙 확인" in (c / "18_서류전형가이드.md").read_text(encoding="utf-8") and not A.list_pending(cfg.out)
ok("남은 가이드 항목 승인 후 18번에 추가, 대기열 비워짐")

# ---- 3. 잘못 고친 수정본 ----
print("[3] 형식이 깨진 수정본")
c, cfg = fresh("badedit")
A.process_pdf(PDF, cfg, supervisor=Script(HR_STEPS), base_llm=HRLLM(), embedder=EMB)
before = digest(c)
fg = item_file(cfg, "guide")
orig = fg.read_text(encoding="utf-8")
fg.write_text("\n".join(l for l in orig.split("\n") if not l.startswith("<!--meta")), encoding="utf-8")
I = ids(cfg)
res = A.approve(cfg, STEM, ask=answers({I["guide"]: "y"}))
assert res["needs_fix"] and res["needs_fix"][0]["id"] == I["guide"] and I["guide"] in res["left"] and digest(c) == before
ok("형식이 깨진 수정본은 반영하지 않고 대기열에 남기며 오류를 알려 줌")
fg.write_text(orig, encoding="utf-8")
res = A.approve(cfg, STEM, ask=answers({I["guide"]: "y", I["talent09"]: "n", I["talent16"]: "n"}))
assert res["ok"] and res["applied"] == [I["guide"]]
ok("고친 뒤 다시 승인하면 반영됨")

# ---- 4. 번호 재부여(두 PDF 가 차례로 승인) ----
print("[4] 번호 재부여")
c, cfg = fresh("renum")
pdf2 = TMP / "renum" / "b.pdf"
shutil.copy2(PDF, pdf2)
A.process_pdf(PDF, cfg, supervisor=Script(HR_STEPS), base_llm=HRLLM("상호존중"), embedder=EMB)
A.process_pdf(pdf2, cfg, supervisor=Script(HR_STEPS), base_llm=HRLLM("자기주도"), embedder=EMB)
for stem in (STEM, "b"):
    I = ids(cfg, stem)
    r = A.approve(cfg, stem, ask=answers({I["talent09"]: "y", I["talent16"]: "y", I["guide"]: "n"}))
    assert r["ok"], r
t09 = (c / "09_인재상.md").read_text(encoding="utf-8")
nums = re.findall(r"(?m)^## (\d+)\. ", t09)
secs = re.findall(r"sec=s(\d+);", t09)
assert len(nums) == len(set(nums)) and len(secs) == len(set(secs)) and "상호존중" in t09 and "자기주도" in t09
assert A.current_version(cfg.out) == 2
ok("먼저 승인된 항목 때문에 번호가 밀려도 두 번째 승인에서 번호가 겹치지 않음")

# ---- 5. 전체 거부 ----
print("[5] 전체 거부")
c, cfg = fresh("rej")
A.process_pdf(PDF, cfg, supervisor=Script(HR_STEPS), base_llm=HRLLM(), embedder=EMB)
before = digest(c)
A.reject(cfg, STEM, "기준과 맞지 않음")
assert digest(c) == before and not A.list_pending(cfg.out) and (cfg.out / "승인대기" / "반려").exists() and "기준과 맞지 않음" in log(cfg)
ok("전체 거부 시 코퍼스 불변, 대기열 정리, 사유 기록")
c, cfg = fresh("ovw")
A.process_pdf(PDF, cfg, supervisor=Script(HR_STEPS), base_llm=HRLLM(), embedder=EMB)
f9 = item_file(cfg, "talent09")
f9.write_text(f9.read_text(encoding="utf-8") + "\n담당자 추가 문장입니다.\n", encoding="utf-8")
r = A.process_pdf(PDF, cfg, supervisor=Script(HR_STEPS), base_llm=HRLLM(), embedder=EMB)
t = dict(tools(cfg.out))
assert "덮어쓰지 않는다" in t["submit_for_approval"]["error"] and "담당자 추가 문장" in f9.read_text(encoding="utf-8")
ok("담당자가 고친 대기 항목은 같은 PDF 재처리로 덮어써지지 않음")

# ---- 6. 거부(무관한 문서) ----
print("[6] 무관한 문서 거부")
c, cfg = fresh("refuse")
before = digest(c)
r = A.process_pdf(PDF, cfg, supervisor=A.StubSupervisor(), base_llm=NoneLLM(), embedder=EMB)
assert r["status"] == "거부" and (cfg.out / "거부" / f"{STEM}.json").exists() and (cfg.out / "거부" / PDF.name).exists() and digest(c) == before
assert "거부" in log(cfg) and not (cfg.out / "회사문서").exists()
ok("두 담당 LLM 이 모두 해당 없음이면 거부(사유·사본 보관), 코퍼스 불변")
c, cfg = fresh("refuse2")
r = A.process_pdf(PDF, cfg, supervisor=Script([("read_document", {}), ("classify", {}), ("reject_document", {"reason": "요리법 문서로 보인다 확실하다"}),
                                              ("reject_document", {"reason": "요리법 문서로 보인다 확실하다", "confirm": True})]),
                  base_llm=A.AgentStubLLM(), embedder=EMB)
t = tools(cfg.out)
assert "confirm" in t[2][1]["error"] and t[3][1].get("rejected") and r["status"] == "거부"
ok("회사 관련으로 확인된 문서는 confirm=true 없이는 거부 못 함")
c, cfg = fresh("refuse3", dry_run=True)
inbox = TMP / "refuse3" / "inbox"
inbox.mkdir()
shutil.copy2(PDF, inbox / PDF.name)
orig_llm = A.AgentStubLLM
A.AgentStubLLM = NoneLLM
try:
    A.watch(cfg, inbox, True, 1)
finally:
    A.AgentStubLLM = orig_llm
assert (inbox / "거부" / PDF.name).exists()
ok("watch 는 거부된 PDF 를 inbox/거부 로 옮김")

# ---- 7. 사후 분석 문서 -> 장애 회고 06/06b ----
print("[7] 장애 회고")
c, cfg = fresh("inc")
steps = [("read_document", {}), ("classify", {}), ("set_label", {"label": "기술", "doc_kind": "사후분석", "reason": "장애 사후 분석 문서"}),
         ("translate_and_store", {}), ("propose_tech_docs", {}), ("propose_incident_docs", {}), ("apply_to_corpus", {}), ("finish", {"summary": "끝"})]
r = A.process_pdf(PDF, cfg, supervisor=Script(steps), base_llm=A.AgentStubLLM(), embedder=EMB)
t = dict(tools(cfg.out))
assert t["propose_incident_docs"]["ok"] and t["apply_to_corpus"]["applied"], t
t06, t06b = (c / "06_장애회고.md").read_text(encoding="utf-8"), (c / "06b_공개장애회고.md").read_text(encoding="utf-8")
assert "doc=INC-DRY-01;" in t06 and "doc=INC-DRY-01-P;" in t06b and "paired_doc=INC-DRY-01" in t06b and "(가상 사내 회고" in t06
ok("사후 분석 문서는 06 상세판·06b 공개판 한 쌍으로 반영되고 짝 검증을 통과")
c, cfg = fresh("inc2")
r = A.process_pdf(PDF, cfg, supervisor=Script(steps[:3] [:2] + [("set_label", {"label": "기술", "reason": "논문"}), ("translate_and_store", {}),
                                                              ("propose_tech_docs", {}), ("propose_incident_docs", {}), ("finish", {"summary": "x"})]),
                  base_llm=A.AgentStubLLM(), embedder=EMB)
t = dict(tools(cfg.out))
assert "사후 분석" in t["propose_incident_docs"]["error"]
ok("사후 분석 문서가 아니면 장애 회고를 만들지 않음(장애를 지어내지 않음)")

# ---- 8. 07 제외, no-apply ----
print("[8] exclude / no-apply")
c, cfg = fresh("excl")
f07 = (c / "07_장애해결필요과제.md").read_bytes()
steps = [("read_document", {}), ("classify", {}), ("set_label", {"label": "기술", "reason": "논문"}), ("translate_and_store", {}),
         ("propose_tech_docs", {}), ("propose_open_issues", {}), ("apply_to_corpus", {"exclude_docs": ["장애해결과제"]}), ("finish", {"summary": "끝"})]
A.process_pdf(PDF, cfg, supervisor=Script(steps), base_llm=A.AgentStubLLM(), embedder=EMB)
assert (c / "07_장애해결필요과제.md").read_bytes() == f07 and "doc=PRJ-DRY-3;" in (c / "01_3급프로젝트.md").read_text(encoding="utf-8")
ok("exclude_docs 로 뺀 장애 과제는 코퍼스에 안 들어감")
c, cfg = fresh("noapply", no_apply=True)
before = digest(c)
r = A.process_pdf(PDF, cfg, supervisor=A.StubSupervisor(), base_llm=A.AgentStubLLM(), embedder=EMB)
assert digest(c) == before and (cfg.out / "초안" / STEM / "07_장애해결필요과제.md").exists()
ok("--no-apply 는 코퍼스를 건드리지 않고 초안(07 포함)만 남김")

# ---- 9. 기술 반영 롤백·기준선·보류 ----
print("[9] 롤백과 보류")
c, cfg = fresh("hold")
before = digest(c)
r = A.process_pdf(PDF, cfg, supervisor=Script([("read_document", {}), ("classify", {}), ("hold_for_human", {"reason": "분류 근거 약함"})]),
                  base_llm=A.AgentStubLLM(), embedder=EMB)
assert r["status"] == "보류" and (cfg.out / "보류" / f"{STEM}.json").exists() and digest(c) == before
ok("보류 파일 생성, 코퍼스 불변")
fake = TMP / "fake_verify.py"
fake.write_text("import sys, pathlib\nc = pathlib.Path(__file__).with_name('cnt.txt')\nn = int(c.read_text()) if c.exists() else 0\n"
                "c.write_text(str(n + 1))\nprint('== 오류 %d' % (1 if n else 0))\nif n:\n    print('가짜 오류 한 줄')\nsys.exit(1 if n else 0)\n", encoding="utf-8")
c, cfg = fresh("rb", verifier=fake)
before = digest(c)
r = A.process_pdf(PDF, cfg, supervisor=A.StubSupervisor(), base_llm=A.AgentStubLLM(), embedder=EMB)
t = dict(tools(cfg.out))
assert t["apply_to_corpus"]["applied"] is False and t["apply_to_corpus"]["stage"] == "verify" and t["apply_to_corpus"]["rolled_back"]
assert "가짜 오류 한 줄" in json.dumps(t["apply_to_corpus"], ensure_ascii=False)
assert digest(c) == before and A.current_version(cfg.out) == 0 and r["status"].endswith("보류") and "롤백" in log(cfg)
ok("검증 실패 시 코퍼스 원상 복구(06·07 포함), 버전 미증가, 오류가 LLM 에 전달, 보류")
bad = TMP / "bad_verify.py"
bad.write_text("import sys\nprint('== 오류 1\\n원래부터 깨짐')\nsys.exit(1)\n", encoding="utf-8")
c, cfg = fresh("base", verifier=bad)
before = digest(c)
r = A.process_pdf(PDF, cfg, supervisor=A.StubSupervisor(), base_llm=A.AgentStubLLM(), embedder=EMB)
t = dict(tools(cfg.out))
assert t["apply_to_corpus"]["stage"] == "baseline" and digest(c) == before
ok("반영 전 검증이 이미 실패하면 쓰지 않고 보류")
c, cfg = fresh("rbapprove", verifier=fake)
(TMP / "cnt.txt").unlink(missing_ok=True)
A.process_pdf(PDF, cfg, supervisor=Script(HR_STEPS), base_llm=HRLLM(), embedder=EMB)
before = digest(c)
I = ids(cfg)
res = A.approve(cfg, STEM, ask=answers({I["talent09"]: "y", I["talent16"]: "y", I["guide"]: "y"}))
assert not res["ok"] and res["stage"] == "verify" and digest(c) == before and len(res["left"]) == 3
ok("승인 반영 중 검증이 실패해도 롤백되고 항목은 대기열에 남음")

# ---- 10. 상한과 순서 ----
print("[10] 상한과 순서")
c, cfg = fresh("guard")
r = A.process_pdf(PDF, cfg, supervisor=Script([("apply_to_corpus", {}), ("classify", {}), ("set_label", {"label": "기술", "reason": "x"}),
                                              ("write_file", {}), ("translate_and_store", {}), ("regenerate_doc", {"doc_type": "3급프로젝트", "instruction": "x"}),
                                              ("finish", {"summary": "x"})]), base_llm=A.AgentStubLLM(), embedder=EMB)
assert r["status"] == "보류" and "도구 오류" in r["summary"], r
ok("도구 오류가 6회 쌓이면 자동 보류(순서 위반·없는 도구 포함)")
c, cfg = fresh("steps", max_steps=4)
r = A.process_pdf(PDF, cfg, supervisor=Script([("read_document", {})] * 10), base_llm=A.AgentStubLLM(), embedder=EMB)
assert r["status"] == "보류" and "단계 상한" in r["summary"]
ok("단계 상한 도달 시 보류")
c, cfg = fresh("budget", max_llm_calls=3)
r = A.process_pdf(PDF, cfg, supervisor=A.StubSupervisor(), base_llm=A.AgentStubLLM(), embedder=EMB)
assert r["llm_calls"] <= 4 and r["status"] == "보류"
ok("LLM 호출 상한 초과 시 중단·보류")
writers = [t["name"] for t in A.TOOLS if re.search(r"apply|write|approve|save", t["name"])]
assert writers == ["apply_to_corpus"], writers
ok("LLM 이 쓸 수 있는 코퍼스 쓰기 도구는 apply_to_corpus 뿐(승인 반영 도구 없음, 인사·평가 기준은 submit_for_approval 까지)")

# ---- 11. 다시 쓰기 상한 ----
print("[11] regenerate")
c, cfg = fresh("regen")
unit_before = (c / "14_단위코드설명서.md").read_bytes()
r = A.process_pdf(PDF, cfg, supervisor=Script([
    ("read_document", {}), ("classify", {}), ("set_label", {"label": "기술", "reason": "논문"}), ("translate_and_store", {}),
    ("propose_tech_docs", {}), ("regenerate_doc", {"doc_type": "2급프로젝트", "instruction": "숨김 섹션을 늘려라"}),
    ("regenerate_doc", {"doc_type": "2급프로젝트", "instruction": "again"}), ("regenerate_doc", {"doc_type": "2급프로젝트", "instruction": "3번째"}),
    ("propose_open_issues", {}), ("regenerate_doc", {"doc_type": "장애해결과제", "instruction": "과제를 더 구체적으로"}),
    ("apply_to_corpus", {"exclude_docs": ["단위코드설명서"]}), ("finish", {"summary": "끝"})]), base_llm=A.AgentStubLLM(), embedder=EMB)
t = tools(cfg.out)
assert "이미" in t[7][1]["error"] and t[9][1].get("ok") and t[10][1]["applied"] and (c / "14_단위코드설명서.md").read_bytes() == unit_before
ok("다시 쓰기는 종류당 2회까지(장애 과제 포함), exclude_docs 로 뺀 문서는 코퍼스에 안 들어감")

# ---- 12. 그림, 폴더 감시, 후속 명령, 감독 변환 ----
print("[12] 그림·watch·hook·감독")
c, cfg = fresh("fig")
r = A.process_pdf(PDF, cfg, supervisor=Script([("read_document", {}), ("describe_figures", {"max_figures": 3}), ("hold_for_human", {"reason": "테스트"})]),
                  base_llm=A.AgentStubLLM(), embedder=EMB)
assert "error" not in dict(tools(cfg.out))["describe_figures"]
ok("describe_figures 호출 가능")
c, cfg = fresh("watch", dry_run=True)
inbox = TMP / "watch" / "inbox"
inbox.mkdir()
shutil.copy2(PDF, inbox / PDF.name)
A.watch(cfg, inbox, True, 1)
assert (inbox / "처리됨" / PDF.name).exists() and not list(inbox.glob("*.pdf"))
ok("폴더에 넣은 PDF 가 처리되고 '처리됨' 으로 이동")
c, cfg = fresh("hook", on_applied=f"{sys.executable} -c \"import os;open(os.environ['AGENT_CORPUS']+'/../hook.txt','w',encoding='utf-8').write(os.environ['AGENT_VERSION']+os.environ['AGENT_FILES'])\"")
A.process_pdf(PDF, cfg, supervisor=A.StubSupervisor(), base_llm=A.AgentStubLLM(), embedder=EMB)
assert (c.parent / "hook.txt").read_text(encoding="utf-8").startswith("101_3급프로젝트.md")
ok("반영 뒤 후속 명령 실행(버전·파일 목록 전달)")
sup = A.ClaudeSupervisor.__new__(A.ClaudeSupervisor)
sup.model = "m"
captured = {}


def create(**kw):
    captured.update(kw)
    return SimpleNamespace(content=[SimpleNamespace(type="text", text="분류부터"), SimpleNamespace(type="tool_use", id="tu1", name="read_document", input={})])


sup.client = SimpleNamespace(messages=SimpleNamespace(create=create))
blocks = sup.step([{"role": "user", "content": "x"}])
assert blocks == [{"type": "text", "text": "분류부터"}, {"type": "tool_use", "id": "tu1", "name": "read_document", "input": {}}]
assert captured["tools"] == A.TOOLS and captured["tool_choice"]["disable_parallel_tool_use"] is True
ok("ClaudeSupervisor 응답 블록 변환과 tool 파라미터")


# ---- 13. 채용 공고 자동 게시 ----
print("[13] 채용 공고 자동 게시")


class PostLLM(A.AgentStubLLM):
    def __init__(self, mode=""):
        self.mode = mode

    def ask(self, system, user, max_tokens=4096):
        out = super().ask(system, user, max_tokens)
        if "채용 공고 작성자" in system:
            if self.mode == "boom":
                raise RuntimeError("API 오류")
            extra = {"age": "\n만 30세 이하 지원 가능합니다.", "secret": "\n한빛대학병원 프로젝트 경험을 우대합니다.",
                     "count": "\n총 5명을 모집합니다.", "product": "\n드라이런제품 개발에 참여합니다.",
                     "indirect": "\n열정 넘치는 분위기의 팀입니다."}.get(self.mode, "")
            return out.replace("## 지원 안내", extra.strip() + "\n## 지원 안내") if extra else out
        if "채용 공고 검토자" in system and self.mode == "indirect":
            return json.dumps({"ok": False, "issues": ["'분위기' 표현이 특정 연령대를 암시할 수 있음"]}, ensure_ascii=False)
        return out


def tech_then_approve(name, llm=None, **kw):
    c, cfg = fresh(name, **kw)
    A.process_pdf(PDF, cfg, supervisor=A.StubSupervisor(), base_llm=A.AgentStubLLM(), embedder=EMB)
    res = A.approve(cfg, STEM, yes=True, llm=llm or A.AgentStubLLM())
    return c, cfg, res


pub, info = A.hrq_public_input(A.build_hrq({"dept": "AI", "headcount": {"신입": 1, "주니어": 2, "시니어": 0}, "reason": "이유 " * 20,
                                            "nontech": "일하는 방식 " * 6, "requirements": [{"title": f"요건 {i}", "kind": "필수", "levels": ["신입", "주니어"],
                                            "text": "경험이 있다. " * 3} for i in range(1, 4)]}, "비밀제품", "NEW"), show_product=False)
assert "<!--" not in pub and "HRQ-" not in pub and "비밀제품" not in pub and info["counts"] == [1, 2] and info["hrq_id"] == "HRQ-AI-NEW"
ok("공고 LLM 입력에서 META·내부 ID·제품 이름이 지워짐")
c, cfg, res = tech_then_approve("post")
assert res["ok"] and [p["status"] for p in res["posts"]] == ["게시", "게시"], res["posts"]
posted = sorted((cfg.out / "공고" / "게시됨").glob("*.md"))
assert len(posted) == 2 and all("드라이런제품" not in f.read_text(encoding="utf-8") and "HRQ-" not in f.read_text(encoding="utf-8") for f in posted)
assert log(cfg).count("게시됨") >= 2 and len(A._post_log(cfg.out)) == 2 and A._post_log(cfg.out)[0]["corpus_version"] == 2
ok("인력 요청서 승인 즉시 공고 2건 자동 게시(제품 이름·내부 ID 없음, 코퍼스 버전 기록)")
r = A.post_from_corpus(cfg, "HRQ-AI-DRY", llm=A.AgentStubLLM())
assert r["status"] == "이미 게시됨" and len(A._post_log(cfg.out)) == 2
ok("같은 요청서로 다시 게시하면 중복 게시하지 않음")
for mode, word in (("age", "차별 소지"), ("secret", "기밀 낱말"), ("count", "인원 수"), ("product", "미공개 제품"), ("indirect", "LLM 검토")):
    c, cfg, res = tech_then_approve(f"post_{mode}", llm=PostLLM(mode))
    assert res["ok"] and "doc=HRQ-AI-DRY;" in (c / "17_부서인력요청서.md").read_text(encoding="utf-8")
    assert all(p["status"] == "차단" and any(word in e for e in p["errors"]) for p in res["posts"]), (mode, res["posts"])
    assert not (cfg.out / "공고" / "게시됨").exists() and len(list((cfg.out / "공고" / "차단됨").glob("*.json"))) == 2
    assert "게시 차단" in log(cfg)
ok("나이 제한·고객사 이름·지어낸 인원·미공개 제품 이름·간접 차별(LLM 검토)이 있으면 게시하지 않고 차단, 승인 반영은 유지")
c, cfg, res = tech_then_approve("post_show", llm=PostLLM("product"), show_product=True)
assert all(p["status"] == "게시" for p in res["posts"]), res["posts"]
ok("--show-product 이면 제품 이름 허용")
c, cfg, res = tech_then_approve("post_boom", llm=PostLLM("boom"))
assert res["ok"] and all(p["status"] == "게시 실패" for p in res["posts"]) and "doc=HRQ-AI-DRY;" in (c / "17_부서인력요청서.md").read_text(encoding="utf-8")
ok("공고 생성이 실패해도 승인 반영은 유지되고 실패가 기록됨")
c, cfg, res = tech_then_approve("post_off", auto_post=False)
assert "posts" not in res and not (cfg.out / "공고").exists()
ok("--no-post 이면 공고를 만들지 않음")
c, cfg, res = tech_then_approve("post_hook", on_posted=f"{sys.executable} -c \"import os;open(os.environ['POST_FILE']+'.sent','w',encoding='utf-8').write(os.environ['HRQ_ID'])\"")
assert len(list((cfg.out / "공고" / "게시됨").glob("*.sent"))) == 2 and all(p["hook"] == "종료 코드 0" for p in res["posts"])
ok("게시 뒤 연동 명령(채용 사이트·게시판) 실행")


# ---- 14. 생성 실패 진단(LLM 원문 보관) ----
print("[14] 원문 보관")


class EmptyLLM(A.AgentStubLLM):
    def ask(self, system, user, max_tokens=4096):
        if "문서 종류: 2급" in system:
            return "죄송하지만 형식에 맞는 섹션을 만들 수 없습니다."
        if "인력 충원 요청서" in system:
            return '{"requests": [ {"dept": "AI", "reason": "잘린 출력'
        return super().ask(system, user, max_tokens)


c, cfg = fresh("raw", no_apply=True)
r = A.process_pdf(PDF, cfg, supervisor=A.StubSupervisor(), base_llm=EmptyLLM(), embedder=EMB)
t = dict(tools(cfg.out))
d2 = t["propose_tech_docs"]["docs"]["2급프로젝트"]
assert d2["sections"] == 0 and "죄송하지만" in d2["raw_head"], d2
assert (cfg.out / "초안" / STEM / "_raw" / "2급프로젝트_1.txt").exists()
st = t["propose_staffing_request"]
assert st["staged"] == 0 and st["json_parsed"] is False and "잘린 출력" in st["raw_head"], st
assert "후보 없음" in log(cfg) and r["status"].endswith("초안"), r["status"]
ok("섹션 0개·인력 요청 0건이면 LLM 원문 앞부분을 결과에 싣고 _raw 에 보관, --no-apply 상태는 '초안'")


# ---- 15. 직군·문제 연결 (13↔14↔15, 승인 의존, 칸 수, HRQ 구조, 연결 검사, 잠금) ----
print("[15] 직군·문제 연결")
assert A.check_links(SRC) == [], A.check_links(SRC)[:3]
ok("기존 코퍼스가 연결 검사(어휘·related·paired_doc·HRQ 레벨)를 통과")
assert A.normalize_weak_tags("오버플로·정밀도, 시간 복잡도, 이상한것") == (["오버플로·정밀도", "시간 복잡도"], ["이상한것"])
secs = [{"head": "u (구현/시뮬레이션)", "algo": "impl", "desc": "설명\n연결 약점 태그: 엉뚱, 시간 복잡도"}, {"head": "v", "algo": "hash", "desc": "설명"}]
notes = A.fix_unit_sections(secs)
assert secs[0]["weak_tags"] == ["시간 복잡도"] and secs[1]["weak_tags"] == A.ALGO_WEAK["hash"] and "연결 약점 태그: 자료구조 선택" in secs[1]["desc"] and len(notes) == 2
ok("단위 코드 약점 태그를 13개 어휘로 맞추고, 없으면 algo 기본값")
c, cfg = fresh("link")
before = digest(c)
r = A.process_pdf(PDF, cfg, supervisor=A.StubSupervisor(), base_llm=A.AgentStubLLM(), embedder=EMB)
t = dict(tools(cfg.out))
assert [x["kind"] for x in prop(cfg)["items"]] == ["hrq", "hrq", "jd", "jd", "jd", "jd", "card", "card"]
jd = t["propose_jd_items"]
assert jd["staged"] == 4 and set(jd["by_dept"]) == {"AI", "BE"} and len(jd["practical_items"]) == 2
assert any("없는유형" in n for n in jd["by_dept"]["AI"]["notes"]) and any("엉뚱한 태그" in n for n in jd["by_dept"]["AI"]["notes"])
cards = t["propose_tech_cards"]
assert cards["staged"] == 2 and all(c_["related"].startswith("JDC-") for c_ in cards["cards"])
cov = t["propose_tech_docs"]["coverage"]
assert "shortfalls" in cov and "칸 부족" in log(cfg)
u14 = (c / "14_단위코드설명서.md").read_text(encoding="utf-8")
new_units = u14.split("doc=UNT-A54")[1] if "doc=UNT-A54" in u14 else ""
assert new_units and all(any(tag in ln for tag in A.WEAK_TAGS) for ln in new_units.split("\n") if ln.startswith("연결 약점 태그"))
assert "13_JD요구역량체크리스트.md" not in [x[0] for x in json.loads((cfg.out / "코퍼스_버전.jsonl").read_text(encoding="utf-8").splitlines()[0])["files"]]
ok("JD 항목·카드는 승인 대기, 어휘 밖 유형·태그는 걸러서 기록, 칸 부족 보고, 단위 코드는 어휘 태그로 자동 반영")
card_ids = [i for i in prop(cfg)["items"] if i["kind"] == "card"]
jd_ids = {i["ref_id"]: i["id"] for i in prop(cfg)["items"] if i["kind"] == "jd"}
dep = card_ids[0]["depends_on"][0]
res = A.approve(cfg, STEM, ask=answers({jd_ids[dep]: "n"} | {i["id"]: "y" for i in prop(cfg)["items"] if i["id"] != jd_ids[dep]}))
assert res["ok"] and card_ids[0]["id"] in res["rejected"] and card_ids[1]["id"] in res["applied"], res
assert "연쇄 거부" in log(cfg)
t13, t15 = (c / "13_JD요구역량체크리스트.md").read_text(encoding="utf-8"), (c / "15_기술카드.md").read_text(encoding="utf-8")
final = res["resolved"]
assert all(v in t13 for v in final.values() if v.startswith("JDC-"))
rel = re.findall(r"related=(JDC-[A-Z]+-\d+)", t15.split("## CRT-CARD-BE-15")[-1]) if "## CRT-CARD-BE-15" in t15 else re.findall(r"related=(JDC-[A-Z]+-\d+)", t15.split("## CRT-CARD-AI-15")[-1])
assert rel and rel[0] in final.values() and f"## {rel[0]} " in t13
assert A.check_links(c) == [] and "doc=HRQ-AI-DRY;" in (c / "17_부서인력요청서.md").read_text(encoding="utf-8")
ok("JD 항목을 거부하면 그 카드도 연쇄 거부, 승인된 카드의 related 는 확정 JD ID 로 바뀌고 연결 검사 통과")
t17 = (c / "17_부서인력요청서.md").read_text(encoding="utf-8").split("doc=HRQ-AI-DRY;")[1]
secs17 = re.findall(r"sec=s(\d+)", t17.split("\n# ")[0])
assert secs17[:3] == ["1", "3", "4"] and "## HRQ-AI-DRY-R1 " in t17 and re.search(r"R1 [^\n]*\n<!--meta: sec=s5;", t17)
assert "반기는 수상·자격" in t17
ok("인력 요청서는 s1 배경, s3 비기술, s4 반기는 수상, s5부터 요건(s2 는 1차 검색 제외 자리라 비움)")
bad = A.build_hrq({"dept": "AI", "headcount": {"신입": 1, "주니어": 0, "시니어": 0}, "reason": "이유 " * 20, "nontech": "방식 " * 10, "awards": "상 " * 15,
                   "requirements": [{"title": f"요건 {i}", "kind": "필수", "levels": ["주니어"], "text": "경험이 있다. " * 3} for i in range(1, 4)]}, "신제품", "NEW")
assert any("필수 요건이 하나도 없음" in e for e in A.check_block("hrq", bad))
ok("요청 레벨에 필수 요건이 없는 인력 요청서는 승인 전 형식 오류로 잡힘")
blk = A.build_jd_block({"title": "t", "kind": "필수", "jd_text": "x할 수 있는 분.", "keywords": ["a"], "evidence": "e", "weak": ["시간 복잡도"],
                        "algos": ["해시"], "direction": "d", "level": "주니어|시니어", "band": "중"}, "JDC-AI-99", "AI", "NEW")
assert A.check_block("jd", blk) == [] and A.check_block("jd", blk.replace("해시", "없는유형")) and A.check_block("jd", blk.replace("시간 복잡도", "엉뚱"))
cb = A.build_card_block({"ref": "JDC-AI-99", "title": "c", "fields": {k: "본문 내용입니다" for k in A.CARD_FIELDS}, "level": "주니어", "band": "중"}, "CRT-CARD-AI-99", "AI", "NEW")
assert A.check_block("card", cb) == [] and A.check_block("card", cb.replace("related=JDC-AI-99; ", ""))
ok("담당자가 고친 JD·카드도 어휘·related 형식 검사를 받음")
c, cfg = fresh("lock")
lock = cfg.out / ".corpus.lock"
cfg.out.mkdir(parents=True, exist_ok=True)
lock.write_text("99999 test", encoding="utf-8")
r = A.process_pdf(PDF, cfg, supervisor=A.StubSupervisor(), base_llm=A.AgentStubLLM(), embedder=EMB)
t = dict(tools(cfg.out))
assert "다른 작업이 코퍼스를 쓰는 중" in t["apply_to_corpus"]["error"] and digest(c) == digest(SRC)
lock.unlink()
ok("잠금이 걸려 있으면 코퍼스에 쓰지 않음")

print("[16] 기존 코퍼스 어휘 정리")
c, cfg = fresh("vocab")
f14 = c / "14_단위코드설명서.md"
f14.write_text(f14.read_text(encoding="utf-8") + "\n## UNT-A98 자유 태그 (구현)\n<!--meta: doc=UNT-A98; doc_type=unit_code; tier=0; topic=COMMON; dept=AI; level=주니어; ct_band=중; algo=impl; disclosure=public; related=PUB-09; stages=2차-->\n### 설명서\n본문.\n연결 약점 태그: 난수 표본 설계, 경계값 처리\n\n### 코드\n```python\ndef f(x):\n    return x\n```\n", encoding="utf-8")
assert any("UNT-A98" in e for e in A.check_links(c))
r = A.process_pdf(PDF, cfg, supervisor=A.StubSupervisor(), base_llm=A.AgentStubLLM(), embedder=EMB)
assert r["status"] == "보류" and "--fix-vocab" in dict(tools(cfg.out))["apply_to_corpus"]["hint"], r
notes = A.fix_corpus_vocab(c)
assert len(notes) == 1 and "UNT-A98" in notes[0] and A.check_links(c) == [] and f14.with_suffix(".md.bak").exists()
assert "연결 약점 태그: 경계값 처리" in f14.read_text(encoding="utf-8")
ok("어휘 밖 태그가 있는 기존 코퍼스는 보류되고, --fix-vocab 이 어휘에 맞춰 고친 뒤 검사가 통과함")

print(f"\n전체 {len(passed)}개 통과")
shutil.rmtree(TMP, ignore_errors=True)
