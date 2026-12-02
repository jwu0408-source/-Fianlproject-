"""
정돌테크 문서 편입 파이프라인 (논문 PDF -> 분류 -> 번역 -> 아이디어 -> 기존 코퍼스 문서에 추가)
 
  1) 의미적 라우팅으로 비기술(인사) / 기술 분류 + 담당 LLM 확인 -> 파일명(기술).pdf 로 복사
  2) Claude API 로 한국어 번역 -> 200~500자 청킹 -> 벡터 DB(Chroma) 저장
  3) 비기술: 인재상·행동 지표에 새 항목 추가(중복 제외) / 기술: 신제품 연구 아이디어와 제품 이름
  4) 번역 청크를 의미적 라우팅으로 3급·2급·1급 프로젝트, 연구 항목 논문, 단위 코드 설명서에 배정
     -> 종류별 문서를 코퍼스 형식(META_SPEC v0.3)으로 만들어 corpus_v3 의 해당 파일에 추가
        (01·02·03·04·14 번 파일. 같은 PDF 를 다시 돌리면 같은 문서 ID 를 교체)
 
  고치기 전 원본은 out/백업/<시각>/ 에, 모든 처리는 out/변경기록.csv 에 남는다.
 
실행:
  pip install -r requirements.txt
  ollama pull bge-m3                      # 임베딩 (로컬)
  .env 에 ANTHROPIC_API_KEY=...            # 또는 환경 변수
  python doc_pipeline.py 2611.14432v1.pdf --corpus corpus_v3 --overview 참고_코퍼스밖/00_프롬프트_회사개요.md --out out
 
옵션:
  --no-apply      코퍼스는 그대로 두고 out/초안 에만 쓴다
  --dry-run       API·Ollama 없이 배관만 확인 (가짜 임베딩 + 가짜 LLM, out/_dryrun 에만 쓴다)
  --retranslate   저장된 번역(out/번역)이 있어도 다시 번역한다
  --new-idea      저장된 제품 아이디어가 있어도 새로 만든다 (새 제품 코드로 문서가 따로 추가됨)
"""
from __future__ import annotations
 
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import urllib.request
from pathlib import Path
 
import numpy as np
 
try:                                  # doc_pipeline.py 와 같은 폴더의 .env 를 읽는다
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).with_name(".env"))
except ImportError:
    pass
 
# ----------------------------------------------------------------------------
# 설정
# ----------------------------------------------------------------------------
CLAUDE_MODEL = os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "bge-m3")
 
CHUNK_MIN, CHUNK_MAX = 200, 500      # 청크 길이(자)
TRANSLATE_BLOCK = 3000               # 번역 1회에 넘기는 원문 길이(자)
HR_DOC_RATIO = 0.5                   # 청크의 이 비율 이상이 인사 쪽이면 비기술 문서
HR_MIXED_RATIO = 0.15                # 이 비율 이상이면 인사 내용이 섞인 문서로 보고 인사 LLM 도 확인
ROUTE_EXAMPLES = 40                  # 라우트마다 코퍼스에서 뽑는 기준 섹션 수
TOP_CHUNKS = 16                      # 문서 한 종류를 쓸 때 넘기는 청크 수
DUP_SIM = 0.80                       # 인재상 추가안 중복 판정 유사도
 
TARGETS = {   # 4단계 라우트 이름 -> (코퍼스 파일, 라우트 설명)
    "3급프로젝트": ("01_3급프로젝트.md", "공개 가능한 제품 개요, 시스템 구성, 팀별 기본 기술과 용어 설명"),
    "2급프로젝트": ("02_2급프로젝트.md", "제품의 상세 설계: 배경과 요구사항, 제약, 현재 방식, 결정 이유, 운영 수치"),
    "1급프로젝트": ("03_1급프로젝트.md", "아직 풀지 못한 난제, 목표와 어려운 점, 진행 중인 연구 과제"),
    "연구항목논문": ("04_연구항목논문.md", "연구 논문: 문제 정의, 관련 연구, 가설, 방법, 실험, 실험 결과, 막힌 지점, 한계"),
    "단위코드설명서": ("14_단위코드설명서.md", "한 가지 알고리즘을 쓰는 작은 함수의 업무 설명서와 파이썬 코드"),
}
HR_FILES = ["09_인재상.md", "16_인재상_행동지표.md"]
HR_DESC = "회사 인재상, 핵심 가치, 인재상 행동 지표, 지원자 역량과 인성을 평가하는 기준, 채용과 면접 평가"
TECH_DESC = "모델 학습, 알고리즘, 시스템 구조, 실험과 성능 수치, 코드, 로봇·AI·서버 기술 문서"
HR_DESC_EN = ("Human resources policy: recruitment and selection, performance appraisal, staff development, "
              "code of conduct, company values and competencies used to evaluate people")
TECH_DESC_EN = ("Technical document: model training, algorithms, system architecture, experiments and "
                "benchmark results, source code, robotics, AI and backend engineering")
 
 
# ----------------------------------------------------------------------------
# 임베딩 / LLM 백엔드
# ----------------------------------------------------------------------------
class OllamaEmbedder:
    def embed(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), 32):
            req = urllib.request.Request(
                f"{OLLAMA_URL}/api/embed",
                data=json.dumps({"model": EMBED_MODEL, "input": texts[i:i + 32]}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=300) as r:
                out.extend(json.loads(r.read())["embeddings"])
        return _norm(np.array(out, dtype=np.float32))
 
 
class HashEmbedder:
    """dry-run 용 가짜 임베딩(글자 3-gram 해시). 의미를 모르므로 결과 해석 금지."""
    def embed(self, texts: list[str]) -> np.ndarray:
        m = np.zeros((len(texts), 512), dtype=np.float32)
        for i, t in enumerate(texts):
            for j in range(len(t) - 2):
                h = int(hashlib.md5(t[j:j + 3].encode()).hexdigest()[:8], 16)
                m[i, h % 512] += 1.0
        return _norm(m + 1e-6)
 
 
def _norm(m: np.ndarray) -> np.ndarray:
    return m / np.linalg.norm(m, axis=-1, keepdims=True)
 
 
class ClaudeLLM:
    def __init__(self):
        import anthropic
        self.client = anthropic.Anthropic()   # ANTHROPIC_API_KEY 환경 변수 사용
 
    def ask(self, system: str, user: str, max_tokens: int = 4096) -> str:
        r = self.client.messages.create(
            model=CLAUDE_MODEL, max_tokens=max_tokens, system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in r.content if b.type == "text").strip()
 
 
class StubLLM:
    """dry-run 용 가짜 LLM. 형식만 맞는 내용을 돌려준다."""
    def ask(self, system: str, user: str, max_tokens: int = 4096) -> str:
        if "번역" in system:
            return user                       # 번역 안 하고 원문 그대로
        if "JSON" in system:
            return json.dumps({"is_hr": False, "is_tech": True, "summary": "(dry-run)",
                               "reason": "(dry-run)", "additions": [],
                               "product_name": "드라이런제품", "topic_code": "DRY",
                               "research_area": "dry-run 연구 분야", "idea": "(dry-run)"}, ensure_ascii=False)
        m = re.search(r"신제품 「(.+?)」", system)
        if not m:
            return "(dry-run)"
        p, meta = m.group(1), "@dept=AI|BE @level=주니어|시니어 @ct_band=중"
        fill = lambda t: (f"{t} 섹션의 dry-run 본문입니다. 실제 실행에서는 Claude 가 근거 청크를 바탕으로 씁니다. " * 9)[:420]
        sec = lambda t: f"## {t}\n{meta}\n{fill(t)}\n"
        if "문서 종류: 3급" in system:
            heads = [f"{p} 1. 문서 안내와 시스템 구성", f"{p} 2. 부서별 역할", f"{p} 3. AI연구팀의 기본 기술 > 3.1 기본 (하)"]
        elif "문서 종류: 2급" in system:
            heads = [f"{p} 상세 0. 문서 안내 — 배경과 요구사항", f"{p} 상세 1. 학습 — 배경과 요구사항",
                     f"{p} 상세 1. 학습 — 현재 방식", f"{p} 상세 2. 평가 — 제약"]   # 주제 2 는 숨김이 없어 제외돼야 함
        elif "문서 종류: 1급" in system:
            heads = [f"{p} 난제 문서 안내", f"{p} 난제 A: dry-run 난제"]
        elif "문서 종류: 연구" in system:
            refs = [ln for ln in user.split("[원문 참고 문헌]")[-1].split("\n") if re.match(r"\[\d+\]", ln)][:2]
            out = "# dry-run 연구 제목\n" + "".join(sec(t) for t in RES_ORDER[:-1] if t != "사내 기술 보고서")
            return out + f"## 참고 문헌\n{meta}\n" + "\n".join("- " + re.sub(r"^\[\d+\]\s*", "", r) for r in refs) \
                + "\n- Nobody, A. (2099). A paper that does not exist anywhere at all. Imaginary Conference.\n"
        else:
            return (f"## dry-run 단위 (구현)\n{meta} @algo=impl\n### 설명서\n{fill('단위 코드')}\n"
                    "연결 약점 태그: 구현 정확성\n### 코드\n```python\ndef dry_run(xs):\n"
                    '    """합을 돌려준다."""\n    return sum(xs)\n```\n')
        return "".join(sec(t) for t in heads)
 
 
def record(out: Path, pdf: str, target: str, action: str, detail: str = "") -> None:
    """문서·벡터 DB 에 일어난 일을 out/변경기록.csv 에 한 줄씩 쌓는다(엑셀로 열 수 있음)."""
    import csv
    from datetime import datetime
    f = out / "변경기록.csv"
    new = not f.exists()
    with f.open("a", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["시각", "원본", "대상", "처리", "내용"])
        w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), pdf, target, action, detail])
 
 
def ask_json(llm, system: str, user: str, max_tokens: int = 2048) -> dict:
    raw = llm.ask(system + "\n반드시 JSON 객체 하나만 출력하라. 설명·코드 블록 표시 금지.", user, max_tokens)
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}
 
 
# ----------------------------------------------------------------------------
# 0. PDF 읽기와 청킹
# ----------------------------------------------------------------------------
def read_pdf(path: Path) -> tuple[str, str]:
    """(본문, 참고 문헌) 텍스트를 돌려준다."""
    import pymupdf
    paras = []
    with pymupdf.open(path) as doc:
        for page in doc:
            for b in page.get_text("blocks"):
                if b[6] != 0:                 # 그림 블록 제외
                    continue
                t = re.sub(r"-\n(?=[a-z])", "", b[4])        # 줄 끝 하이픈 잇기
                t = re.sub(r"\s*\n\s*", " ", t).strip()
                if len(t) >= 20 and not t.startswith("arXiv:"):
                    paras.append(t)
    idx = max((i for i, p in enumerate(paras) if re.fullmatch(r"References|REFERENCES|Bibliography", p[:12].strip())),
              default=None)
    if idx is None:   # 제목 블록이 짧아 걸러졌을 때: 첫 "[1] " 문단부터를 참고 문헌으로
        idx = next((i for i, p in enumerate(paras) if i > len(paras) // 2 and p.startswith("[1]")), len(paras))
    return "\n\n".join(paras[:idx]), "\n".join(paras[idx:])
 
 
def chunk(text: str, lo: int = CHUNK_MIN, hi: int = CHUNK_MAX) -> list[str]:
    """문장 단위로 이어 붙여 lo~hi 자 청크를 만든다."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?。])\s+|\n{2,}", text) if s and s.strip()]
    pieces = []
    for s in sents:                           # hi 보다 긴 문장은 잘라 둔다
        pieces.extend(s[i:i + hi] for i in range(0, len(s), hi))
    chunks, cur = [], ""
    for p in pieces:
        if cur and len(cur) + 1 + len(p) > hi:
            chunks.append(cur)
            cur = p
        else:
            cur = f"{cur} {p}".strip()
    if cur:
        if chunks and len(cur) < lo:          # 꼬리가 너무 짧으면 앞 청크와 합치고, 넘치면 가운데 문장 경계에서 다시 나눈다
            both = chunks.pop() + " " + cur
            if len(both) <= hi:
                chunks.append(both)
            else:
                cut = min((m.end() for m in re.finditer(r"(?<=[.!?。])\s+", both)),
                          key=lambda e: abs(e - len(both) / 2), default=len(both) // 2)
                chunks += [both[:cut].strip(), both[cut:].strip()]
        else:
            chunks.append(cur)
    return chunks
 
 
def blocks_for_translation(text: str, size: int = TRANSLATE_BLOCK) -> list[str]:
    out, cur = [], ""
    for para in text.split("\n\n"):
        if cur and len(cur) + len(para) > size:
            out.append(cur)
            cur = para
        else:
            cur = f"{cur}\n\n{para}".strip()
    return out + ([cur] if cur else [])
 
 
# ----------------------------------------------------------------------------
# 의미적 라우터 (코퍼스 섹션 자체를 라우트 예시로 사용)
# ----------------------------------------------------------------------------
def corpus_sections(path: Path, limit: int | None = None) -> list[str]:
    """## 섹션 단위로 자르고 META 주석과 코드 블록을 뺀 본문(앞 600자)을 돌려준다."""
    if not path.exists():
        return []
    text = re.sub(r"<!--.*?-->", "", path.read_text(encoding="utf-8"), flags=re.S)
    secs = []
    for s in re.split(r"\n(?=## )", text)[1:]:
        s = re.sub(r"```.*?```", "", s, flags=re.S).strip()
        if len(s) >= 80:
            secs.append(s[:600])
    if limit and len(secs) > limit:           # 문서 전체에서 고르게 뽑기
        step = len(secs) / limit
        secs = [secs[int(i * step)] for i in range(limit)]
    return secs
 
 
class SemanticRouter:
    def __init__(self, embedder, routes: dict[str, list[str]]):
        self.names = list(routes)
        self.vecs = [embedder.embed(texts) for texts in routes.values()]
        self.embedder = embedder
 
    def score(self, texts: list[str]) -> np.ndarray:
        """(청크 수, 라우트 수) 점수. 라우트 점수 = 가장 비슷한 예시 상위 3개의 평균 유사도."""
        q = self.embedder.embed(texts)
        cols = []
        for v in self.vecs:
            sims = np.sort(q @ v.T, axis=1)[:, -3:]
            cols.append(sims.mean(axis=1))
        return np.stack(cols, axis=1)
 
    def route(self, texts: list[str], margin: float = 0.0) -> tuple[list[str | None], np.ndarray]:
        s = self.score(texts)
        order = np.argsort(-s, axis=1)
        labels = []
        for i in range(len(texts)):
            b1, b2 = s[i, order[i, 0]], s[i, order[i, 1]]
            labels.append(self.names[order[i, 0]] if b1 - b2 >= margin else None)
        return labels, s
 
 
# ----------------------------------------------------------------------------
# 1. 비기술 / 기술 분류
# ----------------------------------------------------------------------------
HR_SYSTEM = """너는 비기술 문서 분류 LLM이다. 받은 문서 발췌가 인사 쪽 문서인지 확인한다.
인사 쪽 문서란 인재상, 인재상 행동 지표, 채용·선발, 평가, 인재 육성, 근무 규정처럼 사람과 조직을 다루는 문서다.
- 인사 쪽 문서이면 is_hr=true 로 하고, 지원자의 역량이나 인성을 판단하는 기준으로 쓸 수 있는 내용을 중심으로
  한국어로 요약한다. 그런 내용이 없으면 summary 에 "판단 기준으로 쓸 내용 없음" 이라고 적는다.
- 인사 쪽 문서가 아니면 is_hr=false, summary 는 빈 문자열로 둔다(기술 LLM 이 처리할 문서다).
출력 JSON 키: is_hr(bool), summary(str), reason(str)"""
 
TECH_SYSTEM = """너는 기술 문서 분류 LLM이다. 받은 문서 발췌가 기술 문서(모델·알고리즘·시스템·실험·코드를 다루는 문서)인지
먼저 확인한다.
출력 JSON 키: is_tech(bool), reason(str)"""
 
 
def classify_document(chunks, embedder, llm, corpus: Path) -> dict:
    hr_examples = [HR_DESC, HR_DESC_EN] + [s for f in HR_FILES for s in corpus_sections(corpus / f)]
    tech_examples = [TECH_DESC, TECH_DESC_EN] + [s for f in ("01_3급프로젝트.md", "04_연구항목논문.md", "14_단위코드설명서.md")
                                   for s in corpus_sections(corpus / f, 15)]
    router = SemanticRouter(embedder, {"비기술": hr_examples, "기술": tech_examples})
    labels, scores = router.route(chunks)
    hr_idx = [i for i, l in enumerate(labels) if l == "비기술"]
    ratio = len(hr_idx) / max(len(chunks), 1)
 
    result = {"hr_chunk_ratio": round(ratio, 3), "hr_chunks": hr_idx, "hr": None, "tech": None}
    if ratio >= HR_MIXED_RATIO:               # 인사 내용이 있어 보일 때만 인사 LLM 호출
        sample = "\n\n".join(chunks[i] for i in (hr_idx if ratio < HR_DOC_RATIO else range(len(chunks)))[:20])
        result["hr"] = ask_json(llm, HR_SYSTEM, sample)
    hr_ok = bool(result["hr"] and result["hr"].get("is_hr"))
    if ratio < HR_DOC_RATIO or not hr_ok:     # 기술 쪽으로 기울었거나 인사 LLM 이 아니라고 하면 기술 LLM 이 확인
        sample = "\n\n".join(chunks[:8] + chunks[len(chunks) // 2:len(chunks) // 2 + 4])
        result["tech"] = ask_json(llm, TECH_SYSTEM, sample)
    tech_ok = bool(result["tech"] and result["tech"].get("is_tech"))
 
    if hr_ok and tech_ok:                     # 둘 다 맡겠다고 하면 청크 비율로 정한다
        result["label"] = "비기술" if ratio >= HR_DOC_RATIO else "기술"
    else:
        result["label"] = "비기술" if hr_ok else "기술" if tech_ok else "미분류"
    result["has_hr_content"] = hr_ok
    return result
 
 
# ----------------------------------------------------------------------------
# 2. 번역 + 벡터 DB 저장
# ----------------------------------------------------------------------------
TRANSLATE_SYSTEM = """너는 번역을 담당하는 전문가 LLM이다. 영어 문서와 IT 기술 문서를 자세히 한국어로 번역한다.
절대 너의 의견을 반영하지 말며, 정확히 문서의 내용을 번역하는 작업에만 집중하라.
- 요약·생략·해설·머리말 없이 번역문만 출력한다.
- 수치, 수식, 모델 이름, 인용 번호([1] 등)는 원문 그대로 둔다.
- 기술 용어는 한국어로 옮기되 처음 나올 때 괄호 안에 원어를 적는다.
- 문단 구분(빈 줄)은 원문과 같게 유지한다."""
 
 
def translate(text: str, llm) -> str:
    blocks = blocks_for_translation(text)
    out = []
    for i, b in enumerate(blocks, 1):
        print(f"   번역 {i}/{len(blocks)} ({len(b)}자)", flush=True)
        out.append(llm.ask(TRANSLATE_SYSTEM, b, max_tokens=8000))
    return "\n\n".join(out)
 
 
def store_vectors(db_dir: Path, name: str, doc_id: str, chunks, vecs, metas) -> dict:
    """같은 문서를 다시 넣으면 같은 ID 로 덮어쓰고, 남은 옛 청크는 지운다."""
    import chromadb
    col = chromadb.PersistentClient(path=str(db_dir)).get_or_create_collection(
        name, metadata={"hnsw:space": "cosine"})
    old = set(col.get(where={"doc_id": doc_id}, include=[])["ids"])
    ids = [f"{doc_id}-{i:04d}" for i in range(len(chunks))]
    stale = sorted(old - set(ids))
    if stale:
        col.delete(ids=stale)
    col.upsert(ids=ids, documents=chunks, embeddings=vecs.tolist(), metadatas=metas)
    return {"added": len(set(ids) - old), "overwritten": len(set(ids) & old),
            "deleted": len(stale), "total": col.count()}
 
 
# ----------------------------------------------------------------------------
# 3. 아이디어
# ----------------------------------------------------------------------------
HR_IDEA_SYSTEM = """비기술(인사)로 등록된 문서에서, 회사 지원자의 새로운 역량을 파악할 기준이나 인성을 파악할 기준을
새로 제시할 수 있다면 인재상과 인재상 행동 지표에 추가할 가치를 제안하라.
- 지원자 개인의 행동으로 관찰할 수 있는 가치만 제안한다. 회사가 지켜야 할 제도·절차(법규 준수, 복지, 기록 관리 등)는 가치가 아니다.
- 기존 가치와 뜻이 겹치면 제안하지 않는다. 새로 제안할 것이 없으면 additions 를 빈 배열로 둔다.
- 문서에 근거가 있는 것만, 많아야 2개.
출력 JSON 키: additions(list). 각 원소 키:
  code(str: 영문 대문자 3글자, 기존 코드와 다르게), title(str: 한글 2~8자), definition(str: 한 문장, "~한다" 체),
  indicators(list[str]: 관찰 가능한 행동 3개, "~한다" 체),
  levels(str: "1단계는 … 3단계는 … 5단계는 …" 형식),
  resume_evidence(str: 이력서에서 인용으로 인정하는 서술의 예와 조건),
  question_direction(str: 면접에서 물을 질문 방향),
  proxy_ban(str: 근거로 쓰지 않을 대리 지표),
  value_text(str: 인재상 문서에 넣을 2~3문장, "~습니다" 체),
  evidence(str: 새 문서의 어느 내용이 근거인지)"""
 
TECH_IDEA_SYSTEM = """문서를 보고, 이 회사가 새로 만들 수 있는 제품에 관한 연구 분야 아이디어와 제품 이름을 제시하라.
기존 제품과 겹치지 않아야 하며, 문서에 실제로 있는 기술에 근거해야 한다.
출력 JSON 키: product_name(str: 한글 제품 이름, 공백·기호 없이 2~6글자),
topic_code(str: 제품을 나타내는 영문 대문자 3글자. 기존 MED·DRN·TKT·PAY·FAC·CSB 와 달라야 한다),
research_area(str), idea(str: 3~5문장),
basis(list[str]: 근거가 된 문서의 기술 요소), existing_product_link(str: 기존 제품·팀과의 연결점)"""
 
 
def hr_ideas(hr_summary, doc_text, llm, embedder, corpus: Path) -> list[dict]:
    existing = "\n\n".join((corpus / f).read_text(encoding="utf-8") for f in HR_FILES if (corpus / f).exists())
    existing = re.sub(r"<!--.*?-->", "", existing, flags=re.S)
    res = ask_json(llm, HR_IDEA_SYSTEM,
                   f"[기존 인재상 문서]\n{existing}\n\n[새 문서 요약]\n{hr_summary}\n\n[새 문서(번역본)]\n{doc_text[:8000]}", 4000)
    adds = [x for x in (res.get("additions") or []) if isinstance(x, dict) and x.get("title")]
    old = [s for f in HR_FILES for s in corpus_sections(corpus / f)]
    if not adds or not old:
        return adds
    sims = embedder.embed([f"{a.get('title', '')} {a.get('definition', '')}" for a in adds]) @ embedder.embed(old).T
    for a, row in zip(adds, sims):            # LLM 이 놓친 중복을 유사도로 한 번 더 거른다
        a["max_similarity"] = round(float(row.max()), 3)
        a["similar_to"] = old[int(row.argmax())].splitlines()[0].lstrip("# ").strip()
        a["duplicate"] = bool(row.max() >= DUP_SIM)
    return adds
 
 
def talent_blocks(x: dict, corpus: Path) -> dict[str, str]:
    """추가할 가치 하나를 두 인재상 문서의 형식에 맞는 섹션으로 만든다. {파일 이름: 섹션}"""
    import string
    t16 = (corpus / "16_인재상_행동지표.md").read_text(encoding="utf-8") if (corpus / "16_인재상_행동지표.md").exists() else ""
    t09 = (corpus / "09_인재상.md").read_text(encoding="utf-8") if (corpus / "09_인재상.md").exists() else ""
    title = re.sub(r"[#\n<>]", "", str(x["title"])).strip()
    used = set(re.findall(r"^## ([A-Z]{3}) ", t16, re.M))
    code = re.sub(r"[^A-Z]", "", str(x.get("code", "")).upper())[:3]
    if len(code) != 3 or code in used:
        code = next(c for c in ("NV" + a for a in string.ascii_uppercase) if c not in used)
    x["code"] = code
    one = lambda v: re.sub(r"\s+", " ", str(v or "")).strip()
    m16 = re.search(r"<!--meta: doc=TAL-02;[^>]*-->", t16)
    meta16 = m16.group(0) if m16 else ("<!--meta: doc=TAL-02; doc_type=talent; tier=0; topic=COMMON; dept=AI|BE|FE|EMB|DATA; "
                                       "level=신입|주니어|시니어; ct_band=하; disclosure=public; stages=1차|2차-->")
    ind = " ".join(f"{k}) {one(v)}" for k, v in enumerate(x.get("indicators") or [], 1))
    b16 = (f"## {code} {title}\n{meta16}\n- 정의: {one(x.get('definition'))}\n- 행동 지표: {ind}\n"
           f"- 수준: {one(x.get('levels'))}\n- 이력서에서 인용으로 인정하는 서술: {one(x.get('resume_evidence'))}\n"
           f"- 2번 질문 방향: {one(x.get('question_direction'))}\n- 대리 지표 금지: {one(x.get('proxy_ban'))}\n")
    no = max([int(n) for n in re.findall(r"^## (\d+)\. ", t09, re.M)], default=0) + 1
    sec = max([int(n) for n in re.findall(r"<!--meta: sec=s(\d+);", t09)], default=0) + 1
    b09 = (f"## {no}. {title}\n<!--meta: sec=s{sec}; dept=AI|BE|FE|EMB|DATA; level=신입|주니어|시니어; ct_band=하-->\n"
           f"{one(x.get('value_text')) or one(x.get('definition'))}\n")
    return {"16_인재상_행동지표.md": b16, "09_인재상.md": b09}
 
 
def tech_idea(ko_text: str, llm, overview: str) -> dict:
    head = ko_text[:6000]
    return ask_json(llm, TECH_IDEA_SYSTEM, f"[회사와 기존 제품]\n{overview}\n\n[문서(번역본 앞부분)]\n{head}", 2000)
 
 
# ----------------------------------------------------------------------------
# 4. 청크 라우팅 -> 종류별 문서 생성 -> 코퍼스 형식(META_SPEC v0.3) 조립 -> 기존 문서에 추가
# ----------------------------------------------------------------------------
DEPTS, LEVELS, BANDS = ["AI", "BE", "FE", "EMB", "DATA"], ["신입", "주니어", "시니어"], ["하", "중", "상"]
ALGOS = ["impl", "bfsdfs", "brute", "greedy", "dp", "backtrack", "bitmask", "bsearch", "hash", "heap",
         "prefix", "shortest", "sort", "string", "topo", "tree", "twoptr", "unionfind"]
RES_ORDER = ["초록", "문제 정의", "관련 연구", "가설", "방법", "진행한 실험", "실험 결과", "사내 기술 보고서",
             "막힌 지점", "한계와 남은 문제", "참고 문헌"]
P2_ROLES = {"배경과 요구사항": "S", "제약": "S", "남은 과제": "S", "현재 방식": "H", "결정 이유": "H", "운영 수치": "H"}
ID_PREFIX = re.compile(r"\b(?:INC|ISS|TST|PRJ|RES|PUB|UNT|HRQ|GDE|CRT|NTC|TAL|JDC)-[A-Z0-9]")
DAY = re.compile(r"\d{1,2}월\s*\d{1,2}일")
MIN_SECS = {"3급프로젝트": 2, "2급프로젝트": 3, "1급프로젝트": 2, "연구항목논문": 4, "단위코드설명서": 1}
 
GEN_COMMON = """너는 (가상) 정돌테크의 사내 문서 작성자다. [제품 아이디어]의 신제품 「{product}」에 대한 문서를 [근거 청크]만 사용해 쓴다.
출력 형식(반드시 지킨다). 섹션마다:
## <섹션 제목>
@dept=<AI|BE|FE|EMB|DATA 중에서, 여럿이면 | 로 구분> @level=<신입|주니어|시니어 중에서, | 로 구분> @ct_band=<하|중|상>
<본문>
 
공통 규칙:
- 평이한 한국어 "~습니다" 체. 본문에 `#` 로 시작하는 줄, HTML 주석, 표를 쓰지 않는다.
- 섹션 본문은 {lo}~800자(공백 포함).
- 고객 이름, 내부 시스템 이름, 문서 ID(PRJ-, RES-, INC- 등)를 쓰거나 지어내지 않는다.
- 근거 청크에 없는 사실을 실제 사실처럼 쓰지 않는다.
- 머리말·맺음말 없이 섹션만 출력한다.
"""
 
GEN_SYSTEM = {
    "3급프로젝트": """문서 종류: 3급 프로젝트 (공개 가능한 제품 소개와 기본 기술)
섹션 5~8개. 제목 형식:
- `## {product} 1. 문서 안내와 시스템 구성`
- `## {product} 2. 부서별 역할`
- `## {product} 3. <팀 이름>의 기본 기술 > 3.1 <소주제> (하)` 처럼 소주제 섹션 3~6개. 괄호 안 난이도(하|중|상)는 @ct_band 와 같게.
"N월 N일" 같은 일 단위 날짜는 쓰지 않는다(연·월까지만).""",
    "2급프로젝트": """문서 종류: 2급 프로젝트 (상세 설계, 사내 기밀)
제목 형식: `## {product} 상세 <번호>. <주제> — <역할>`
- 첫 섹션은 `## {product} 상세 0. 문서 안내 — 배경과 요구사항`.
- 이어서 주제 2~3개(번호 1, 2, 3). 역할은 다음 여섯 가지 중 하나만:
  상황 = 배경과 요구사항 / 제약 / 남은 과제
  숨김 = 현재 방식 / 결정 이유 / 운영 수치
- 주제마다 상황 섹션 1개 이상과 숨김 섹션 1개 이상.
- 상황 섹션에는 회사가 얻은 답·수치를 쓰지 않는다. 숨김 섹션과 같은 문장을 되풀이하지 않는다.
- 운영 수치는 가상값임을 문장으로 밝힌다.""",
    "1급프로젝트": """문서 종류: 1급 프로젝트 (난제, 사내 기밀)
제목 형식:
- 첫 섹션 `## {product} 난제 문서 안내`
- 이어서 `## {product} 난제 A: <제목>`, `## {product} 난제 B: <제목>` (2~3개)
각 난제에 목표, 어려운 점(두세 가지), 현재 가설, 막힌 지점을 적는다. 정답이 정해지지 않은 문제여야 한다.""",
    "연구항목논문": """문서 종류: 연구 항목 논문 (사내 연구, 1급)
맨 첫 줄에 `# <연구 제목>` 한 줄을 쓴다(제품 관련 연구 주제).
섹션 제목은 아래 낱말 그대로, 이 순서로:
초록 → 문제 정의 → 관련 연구 → 가설 → 방법 → 진행한 실험 → 실험 결과 → 막힌 지점 → 한계와 남은 문제 → 참고 문헌
- 초록 본문 첫 줄은 `(가상 사내 연구, 실험 수치는 실험용 가상값)`.
- 문제 정의에 연구 질문 한 문장, 방법에 비교 대상(기준선)과 평가 지표,
  실험 결과에 기준선 대비 결과와 실패한 조건, 한계와 남은 문제에 이 방법이 안 통하는 경우.
- 진행한 실험과 실험 결과는 가상으로 구성하고, 막힌 지점을 분명히 말한다.
- 문제 정의·관련 연구·가설·막힌 지점·한계와 남은 문제에는 회사가 얻은 답·수치를 쓰지 않는다.
- 관련 연구와 참고 문헌에는 [원문 참고 문헌]에 실제로 있는 항목만 쓴다. 목록에 없는 문헌을 지어내지 않는다.
- 참고 문헌 섹션은 `- 저자 (연도). 제목. 학회/학술지.` 한 줄씩 2~4개, 저자와 제목은 원문(영어) 그대로.""",
    "단위코드설명서": """문서 종류: 단위 코드 설명서
제품의 방법과 제품을 만드는 과정에 필요한 코드 단위 3~5개. 단위마다:
## <단위 이름> (<알고리즘 종류 한글>)
@dept=... @level=... @ct_band=... @algo=<impl|bfsdfs|brute|greedy|dp|backtrack|bitmask|bsearch|hash|heap|prefix|shortest|sort|string|topo|tree|twoptr|unionfind 중 하나>
### 설명서
<업무 상황, 입력과 출력, 경계 조건, 시간 복잡도를 두 문단으로. "~다" 체>
연결 약점 태그: <태그>, <태그>
### 코드
```python
<표준 라이브러리만 쓰는 실행 가능한 함수 하나. 독스트링 포함. 줄 맨 앞(들여쓰기 없는) 주석 금지>
```
이 문서 종류에서는 본문에 `###` 두 줄과 코드 블록을 위 형식대로 쓴다.""",
}
 
 
def route_chunks(chunks, embedder, corpus: Path):
    """라우트마다 점수를 표준화(z)해서, 각 청크를 '평소보다 가장 잘 맞는' 라우트에 배정한다."""
    routes = {name: [desc] + corpus_sections(corpus / fname, ROUTE_EXAMPLES)
              for name, (fname, desc) in TARGETS.items()}
    router = SemanticRouter(embedder, routes)
    s = router.score(chunks)
    z = (s - s.mean(axis=0)) / (s.std(axis=0) + 1e-9)
    labels = [router.names[int(i)] for i in z.argmax(axis=1)]
    return labels, s, z, router.names
 
 
def parse_sections(text: str) -> tuple[str | None, list[dict]]:
    """LLM 출력(## 제목 / @메타 / 본문)을 섹션 목록으로 바꾼다."""
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    m = re.search(r"^# (.+)$", text, re.M)
    secs = []
    for part in re.split(r"\n(?=## )", "\n" + text)[1:]:
        lines = part.split("\n")
        rest, meta = lines[1:], {}
        while rest and not rest[0].strip():
            rest = rest[1:]
        if rest and rest[0].lstrip().startswith("@"):
            meta = dict(re.findall(r"@(\w+)=([^\s@]+)", rest[0]))
            rest = rest[1:]
        secs.append({"head": lines[0][3:].strip(), "meta": meta, "body": "\n".join(rest).strip()})
    return (m.group(1).strip() if m else None), secs
 
 
def _multi(v: str | None, allowed: list[str], default: str) -> str:
    got = set(re.split(r"[|,/]", v or ""))
    return "|".join(x for x in allowed if x in got) or default
 
 
def _meta(sec: dict) -> tuple[str, str, str]:
    m = sec["meta"]
    band = m.get("ct_band") if m.get("ct_band") in BANDS else "중"
    return _multi(m.get("dept"), DEPTS, "AI"), _multi(m.get("level"), LEVELS, "주니어|시니어"), band
 
 
def _prose(body: str) -> str:
    return "\n".join(re.sub(r"^#+\s*", "", ln) for ln in body.split("\n")).strip()
 
 
def _ref_in_paper(line: str, references: str) -> bool:
    """참고 문헌 한 줄이 원문 참고 문헌 목록에 실제로 있는지(긴 낱말의 60% 이상이 나오는지) 본다."""
    norm = lambda t: re.sub(r"[^a-z0-9가-힣 ]", " ", t.lower())
    words = [w for w in norm(line).split() if len(w) >= 5]
    if len(words) < 3:
        return False
    hay = norm(references)
    return sum(w in hay for w in words) / len(words) >= 0.6
 
 
def validate(name: str, secs: list[dict], product: str, references: str) -> tuple[list[dict], list[str], int]:
    """형식에 안 맞는 섹션을 빼고 (남은 섹션, 뺀 이유 목록, 길이 범위 밖 섹션 수)를 돌려준다."""
    kept, dropped = [], []
    lo = 200 if name == "3급프로젝트" else 300
    for s in secs:
        head = s["head"]
        if name != "단위코드설명서":
            s["body"] = _prose(s["body"])
        if len(s["body"]) < 80 and head != "참고 문헌":
            dropped.append(f"{head[:30]}: 본문이 너무 짧음({len(s['body'])}자)")
            continue
        if name in ("3급프로젝트", "2급프로젝트", "1급프로젝트") and not head.startswith(product):
            head = s["head"] = f"{product} {head}"
        if name == "3급프로젝트":
            txt = head + " " + s["body"]
            if ID_PREFIX.search(txt) or DAY.search(txt):
                dropped.append(f"{head[:30]}: 3급 문서에 내부 문서 ID 또는 일 단위 날짜")
                continue
            b = re.search(r"\((하|중|상)\)\s*$", head)
            if b:
                s["meta"]["ct_band"] = b.group(1)
        elif name == "2급프로젝트":
            m = re.match(r"^.+? 상세 ([\d.]+)\. (.+) — (.+)$", head)
            if not m or m.group(3).strip() not in P2_ROLES:
                dropped.append(f"{head[:30]}: 제목이 '<제품> 상세 N. 주제 — 역할' 형식이 아님")
                continue
            s["topic_no"], s["role"] = m.group(1), P2_ROLES[m.group(3).strip()]
        elif name == "연구항목논문":
            if head not in RES_ORDER or any(k["head"] == head for k in kept):
                dropped.append(f"{head[:30]}: 연구 문서 섹션 제목 목록 밖이거나 중복")
                continue
            if head == "초록" and not s["body"].startswith("(가상 사내 연구"):
                s["body"] = "(가상 사내 연구, 실험 수치는 실험용 가상값)\n" + s["body"]
            if head == "참고 문헌":
                lines = [ln.strip() for ln in s["body"].split("\n") if ln.strip().startswith("- ")]
                ok = [ln for ln in lines if _ref_in_paper(ln, references)]
                for ln in lines:
                    if ln not in ok:
                        dropped.append(f"참고 문헌 한 줄: 원문 목록에서 확인 안 됨 — {ln[:50]}")
                if not ok:
                    continue
                s["body"] = "\n".join(ok)
        elif name == "단위코드설명서":
            code = re.search(r"```python\n(.*?)```", s["body"], re.S)
            desc = re.search(r"### 설명서\n(.*?)(?=\n### 코드)", s["body"], re.S)
            if not code or not desc:
                dropped.append(f"{head[:30]}: '### 설명서'·'### 코드' 형식이 아님")
                continue
            src = "\n".join(ln for ln in code.group(1).rstrip().split("\n") if not ln.startswith("#"))
            try:
                compile(src, "<unit>", "exec")           # 문법만 확인한다(실행하지 않음)
            except SyntaxError as e:
                dropped.append(f"{head[:30]}: 코드 문법 오류({e.msg})")
                continue
            s["desc"], s["code"] = desc.group(1).strip(), src.strip()
            s["algo"] = s["meta"].get("algo") if s["meta"].get("algo") in ALGOS else "impl"
        kept.append(s)
    if name == "2급프로젝트":                             # 주제마다 상황·숨김이 둘 다 있어야 한다
        roles: dict[str, set] = {}
        for s in kept:
            roles.setdefault(s["topic_no"], set()).add(s["role"])
        bad = {k for k, v in roles.items() if k != "0" and v != {"S", "H"}}
        dropped += [f"{s['head'][:30]}: 주제 {s['topic_no']} 에 상황·숨김 섹션이 둘 다 있지 않음"
                    for s in kept if s["topic_no"] in bad]
        kept = [s for s in kept if s["topic_no"] not in bad]
    if name == "연구항목논문":
        kept.sort(key=lambda s: RES_ORDER.index(s["head"]))
    off = sum(1 for s in kept if s["head"] != "참고 문헌" and name != "단위코드설명서"
              and not lo <= len(s["body"]) <= 800)
    return kept, dropped, off
 
 
def generate_docs(chunks, labels, z, names, idea, product, references, llm) -> dict:
    """종류별로 LLM 에 섹션을 쓰게 하고 검증한다."""
    out = {}
    idea_txt = json.dumps(idea, ensure_ascii=False, indent=2)
    for j, name in enumerate(names):
        mine = sorted((i for i, l in enumerate(labels) if l == name), key=lambda i: -z[i, j])
        ranked = mine + [int(i) for i in np.argsort(-z[:, j]) if int(i) not in set(mine)]
        picked = sorted(ranked[:TOP_CHUNKS])
        user = f"[제품 아이디어]\n{idea_txt}\n\n[근거 청크]\n" + "\n\n".join(f"[청크 {i}] {chunks[i]}" for i in picked)
        if name == "연구항목논문":
            user += f"\n\n[원문 참고 문헌]\n{references[:6000]}"
        lo = 200 if name == "3급프로젝트" else 300
        system = GEN_COMMON.format(product=product, lo=lo) + "\n" + GEN_SYSTEM[name].replace("{product}", product)
        title, secs = parse_sections(llm.ask(system, user, max_tokens=8000))
        kept, dropped, off = validate(name, secs, product, references)
        out[name] = {"title": title, "secs": kept, "dropped": dropped, "off_length": off,
                     "assigned": len(mine), "used": picked, "ok": len(kept) >= MIN_SECS[name]}
        print(f"   {name}: 배정 청크 {len(mine)}개 -> 섹션 {len(kept)}개 (제외 {len(dropped)}, 길이 범위 밖 {off})",
              flush=True)
    return out
 
 
def _sec(head, n, sec, forbid=None, related=None) -> str:
    dept, level, band = _meta(sec)
    meta = f"<!--meta: sec=s{n}; dept={dept}; level={level}; ct_band={band}" + (f"; related={related}" if related else "") + "-->"
    return f"## {head}\n{meta}\n" + (f"<!--forbid: {forbid}-->\n" if forbid else "") + sec["body"] + "\n"
 
 
def assemble(docs: dict, product: str, topic: str, idea: dict, first_unit_no: int) -> dict:
    """검증된 섹션에 META·forbid 줄을 붙여 코퍼스에 넣을 문서 블록을 만든다. {종류: (문서 ID, 블록)}"""
    ok = {k for k, d in docs.items() if d["ok"]}
    ids = {"3급프로젝트": f"PRJ-{topic}-3", "2급프로젝트": f"PRJ-{topic}-2", "1급프로젝트": f"PRJ-{topic}-1",
           "연구항목논문": f"RES-{topic}-01"}
    rel = lambda *names: "|".join(ids[n] for n in names if n in ok) or None
    forbid = "|".join(f"{p}-{topic}" for p in ("PRJ", "RES", "ISS", "INC", "TST"))
    doc_meta = lambda i, tier, disc, status, stages: (
        f"<!--meta: doc={i}; doc_type={'research' if i.startswith('RES') else 'project'}; tier={tier}; "
        f"topic={topic}; disclosure={disc}; status={status}; stages={stages}-->")
    blocks = {}
    if "3급프로젝트" in ok:
        body = "\n".join(_sec(s["head"], n, s) for n, s in enumerate(docs["3급프로젝트"]["secs"], 1))
        blocks["3급프로젝트"] = (ids["3급프로젝트"], f"# {product} — 3급 프로젝트 문서\n"
                             f"{doc_meta(ids['3급프로젝트'], 3, 'public', 'done', '1차|2차')}\n\n{body}")
    if "2급프로젝트" in ok:
        body = "\n".join(_sec(s["head"], n, s, forbid, rel("3급프로젝트", "연구항목논문") if n == 1 else None)
                         for n, s in enumerate(docs["2급프로젝트"]["secs"], 1))
        blocks["2급프로젝트"] = (ids["2급프로젝트"], f"# {product} — 상세 설계 (2급, 사내 기밀)\n"
                             f"{doc_meta(ids['2급프로젝트'], 2, 'abstract', 'ongoing', '2차')}\n\n{body}")
    if "1급프로젝트" in ok:
        body = "\n".join(_sec(s["head"], n, s, forbid, rel("연구항목논문"))
                         for n, s in enumerate(docs["1급프로젝트"]["secs"], 1))
        blocks["1급프로젝트"] = (ids["1급프로젝트"], f"# {product} — 난제 (1급, 사내 기밀)\n"
                             f"{doc_meta(ids['1급프로젝트'], 1, 'abstract', 'ongoing', '2차')}\n\n{body}")
    if "연구항목논문" in ok:
        d = docs["연구항목논문"]
        title = re.sub(r"^RES-\S+\s*", "", d["title"] or str(idea.get("research_area") or f"{product} 연구")).strip()
        body = "\n".join(_sec(s["head"], n, s, forbid, rel("1급프로젝트")) for n, s in enumerate(d["secs"], 1))
        blocks["연구항목논문"] = (ids["연구항목논문"], f"# {ids['연구항목논문']} {title}\n"
                             f"{doc_meta(ids['연구항목논문'], 1, 'abstract', 'ongoing', '2차')}\n\n{body}")
    if "단위코드설명서" in ok:
        parts, unit_ids = [], []
        for n, s in enumerate(docs["단위코드설명서"]["secs"], first_unit_no):
            dept, level, band = _meta(s)
            uid = f"UNT-A{n:02d}"
            unit_ids.append(uid)
            r = rel("3급프로젝트")
            parts.append(
                f"## {uid} {s['head']}\n"
                f"<!--meta: doc={uid}; doc_type=unit_code; tier=0; topic={topic}; dept={dept}; level={level}; "
                f"ct_band={band}; algo={s['algo']}; disclosure=public" + (f"; related={r}" if r else "") + "; stages=2차-->\n"
                f"### 설명서\n{s['desc']}\n\n### 코드\n```python\n{s['code']}\n```\n")
        blocks["단위코드설명서"] = ("·".join(unit_ids), "\n".join(parts))
    return blocks
 
 
def unit_state(path: Path, topic: str) -> tuple[str, int, int]:
    """14 문서에서 이 제품의 옛 단위 코드를 뺀 본문, 뺀 개수, 다음 단위 번호를 돌려준다."""
    text = path.read_text(encoding="utf-8") if path.exists() else "# (가상) 정돌테크 단위 코드와 설명서\n"
    pat = re.compile(rf"(?ms)^## UNT-[^\n]*\n<!--meta: doc=UNT-[^;]*; doc_type=unit_code; tier=0; topic={topic};.*?(?=^## |\Z)")
    cleaned, n = pat.subn("", text)
    nums = [int(x) for x in re.findall(r"^## UNT-A(\d+)", cleaned, re.M)]
    return cleaned, n, max(nums, default=0) + 1
 
 
def upsert_doc(path: Path, doc_id: str, block: str) -> str:
    """같은 문서 ID 가 있으면 그 문서를 통째로 교체하고, 없으면 파일 끝에 붙인다."""
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    pat = re.compile(rf"(?ms)^# [^\n]*\n<!--meta: doc={re.escape(doc_id)};.*?(?=^# |\Z)")
    block = block.rstrip("\n") + "\n"
    if pat.search(text):
        new, action = pat.sub(lambda m: block + "\n", text, count=1), "교체됨"
    else:
        new, action = text.rstrip("\n") + "\n\n" + block, "추가됨"
    path.write_text(new.rstrip("\n") + "\n", encoding="utf-8")
    return action
 
 
def pick_topic(idea: dict, corpus: Path, product: str, reused: bool) -> str:
    """제품 코드(영문 대문자 3글자). 다른 제품이 쓰는 코드와 겹치면 비어 있는 코드로 바꾼다."""
    import string
    text = "\n".join(p.read_text(encoding="utf-8") for p in corpus.glob("*.md"))
    used = set(re.findall(r"topic=([A-Z]+)", text))
    t = re.sub(r"[^A-Z]", "", str(idea.get("topic_code", "")).upper())[:3]
    mine = bool(re.search(rf"(?m)^# {re.escape(product)} — [^\n]*\n<!--meta: doc=PRJ-{t}-", text)) if t else False
    if len(t) == 3 and (t not in used or (reused and mine)):
        return t
    base = (t + "NP")[:2]
    for a in string.ascii_uppercase:
        if base + a not in used:
            return base + a
    raise SystemExit("빈 제품 코드를 찾지 못했습니다. 아이디어 파일의 topic_code 를 직접 정해 주세요.")
 
 
# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main() -> None:
    from datetime import datetime
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--corpus", type=Path, required=True, help="corpus_v3 폴더")
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--overview", type=Path, default=None, help="00_프롬프트_회사개요.md (없으면 생략)")
    ap.add_argument("--dry-run", action="store_true", help="API·Ollama 없이 배관만 확인 (out/_dryrun 에만 쓴다)")
    ap.add_argument("--no-apply", action="store_true", help="코퍼스 문서를 고치지 않고 out/초안 에만 쓴다")
    ap.add_argument("--retranslate", action="store_true", help="저장된 번역이 있어도 다시 번역한다")
    ap.add_argument("--new-idea", action="store_true", help="저장된 제품 아이디어가 있어도 새로 만든다")
    ap.add_argument("--apply-talent", action="store_true", help=argparse.SUPPRESS)   # 예전 옵션(이제 기본 동작)
    a = ap.parse_args()
    if a.dry_run:
        a.out = a.out / "_dryrun"          # 실제 실행 결과(번역·아이디어·벡터 DB)와 섞이지 않게 한다
    apply = not a.no_apply and not a.dry_run
 
    embedder = HashEmbedder() if a.dry_run else OllamaEmbedder()
    llm = StubLLM() if a.dry_run else ClaudeLLM()
    stem = a.pdf.stem
    a.out.mkdir(parents=True, exist_ok=True)
    log: dict = {"pdf": a.pdf.name, "dry_run": a.dry_run, "apply": apply}
    note = " (dry-run)" if a.dry_run else ""
    rec = lambda target, action, detail="": record(a.out, a.pdf.name, target, action, detail + note)
    stamp, backed = datetime.now().strftime("%Y%m%d-%H%M%S"), set()
 
    def backup(f: Path) -> None:           # 코퍼스 파일을 고치기 직전에 한 번만 복사해 둔다
        if f.exists() and f.name not in backed:
            d = a.out / "백업" / stamp
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, d / f.name)
            backed.add(f.name)
            rec(f.name, "백업", f"백업/{stamp}/{f.name}")
 
    print("[0] PDF 읽기·청킹")
    body, refs = read_pdf(a.pdf)
    en_chunks = chunk(body)
    lens = [len(c) for c in en_chunks]
    print(f"   본문 {len(body)}자, 참고 문헌 {len(refs)}자, 청크 {len(en_chunks)}개 (길이 {min(lens)}~{max(lens)}자)")
    log["source"] = {"chars": len(body), "chunks": len(en_chunks)}
 
    print("[1] 비기술/기술 분류 (의미적 라우팅 + 담당 LLM 확인)")
    cls = classify_document(en_chunks, embedder, llm, a.corpus)
    label = cls["label"]
    docs_dir = a.out / "회사문서"
    docs_dir.mkdir(exist_ok=True)
    saved = docs_dir / f"{stem}({label}).pdf"
    shutil.copy2(a.pdf, saved)
    print(f"   인사 쪽 청크 비율 {cls['hr_chunk_ratio']:.1%} -> {label} -> {saved}")
    rec(f"회사문서/{saved.name}", "저장", f"분류 {label}, 인사 쪽 청크 비율 {cls['hr_chunk_ratio']:.1%}")
    if cls["has_hr_content"]:
        (docs_dir / f"{stem}(비기술)_요약.md").write_text(str(cls["hr"].get("summary", "")) + "\n", encoding="utf-8")
    log["classify"] = {k: v for k, v in cls.items() if k != "hr_chunks"}
 
    print("[2] 번역 -> 청킹 -> 벡터 DB 저장")
    ko_file = a.out / "번역" / f"{stem}.ko.md"
    ko_file.parent.mkdir(exist_ok=True)
    old_ko = ko_file.read_text(encoding="utf-8") if ko_file.exists() else ""
    hangul = len(re.findall(r"[가-힣]", old_ko)) / max(len(old_ko), 1)
    if old_ko and not a.retranslate and (a.dry_run or hangul > 0.2):
        ko = old_ko
        print(f"   저장된 번역 재사용: {ko_file} (다시 번역하려면 --retranslate)")
    else:
        ko = translate(body, llm)
        ko_file.write_text(ko + "\n", encoding="utf-8")
    ko_chunks = chunk(ko)
    ko_vecs = embedder.embed(ko_chunks)
    metas = [{"doc_id": stem, "label": label, "chunk": i, "lang": "ko", "source": a.pdf.name}
             for i in range(len(ko_chunks))]
    v = store_vectors(a.out / "vectordb", "translated_docs", stem, ko_chunks, ko_vecs, metas)
    print(f"   번역 {len(ko)}자, 청크 {len(ko_chunks)}개 -> 새로 추가 {v['added']}, 덮어씀 {v['overwritten']}, "
          f"삭제 {v['deleted']} (컬렉션 총 {v['total']}개)")
    rec("벡터DB/translated_docs", "저장",
        f"새로 추가 {v['added']}개, 덮어씀 {v['overwritten']}개, 삭제 {v['deleted']}개, 컬렉션 총 {v['total']}개")
    log["vectordb"] = v
    log["translate"] = {"chars": len(ko), "chunks": len(ko_chunks)}
 
    print("[3] 아이디어")
    idea_dir = a.out / "아이디어"
    idea_dir.mkdir(exist_ok=True)
    idea: dict = {}
    if cls["has_hr_content"]:
        adds = hr_ideas(cls["hr"].get("summary", ""), ko, llm, embedder, a.corpus)
        counts = {"추가됨": 0, "추가안만 작성(미반영)": 0, "중복으로 제외": 0, "이미 있어 제외": 0}
        if not adds:
            rec("인재상 문서", "변경 없음", "새로 제안할 가치 없음(기존 가치와 겹치거나 판단 기준으로 쓸 내용 없음)")
        for x in adds:
            title = str(x["title"]).strip()
            if x.get("duplicate"):
                x["result"] = "중복으로 제외"
                rec("인재상 문서", x["result"], f"{title} — 기존 '{x.get('similar_to')}' 와 유사도 {x.get('max_similarity')}")
                counts[x["result"]] += 1
                continue
            x["result"] = {}
            for fname, block in talent_blocks(x, a.corpus).items():
                f = a.corpus / fname
                if f.exists() and re.search(rf"(?m)^## \S+ {re.escape(title)}\s*$", f.read_text(encoding="utf-8")):
                    r, detail = "이미 있어 제외", f"{title} — 같은 이름의 섹션이 이미 있음"
                elif apply:
                    backup(f)
                    with f.open("a", encoding="utf-8") as fh:
                        fh.write("\n" + block)
                    r, detail = "추가됨", f"{block.splitlines()[0][3:]} — 문서 끝에 섹션 추가"
                else:
                    r, detail = "추가안만 작성(미반영)", f"{title} — --no-apply 또는 dry-run 이라 문서는 그대로"
                x["result"][fname] = r
                counts[r] += 1
                rec(fname, r, detail)
        (idea_dir / f"{stem}_인재상_추가안.json").write_text(
            json.dumps(adds, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"   인재상 추가안 {len(adds)}개 -> {counts}")
        log["hr_ideas"] = adds
    else:
        rec("인재상 문서", "변경 없음", "문서에 인재상 관련 내용 없음")
 
    if label != "기술":
        print("[4] 기술 문서가 아니므로 프로젝트·연구·단위 코드 문서는 만들지 않음")
        rec("코퍼스", "변경 없음", f"분류가 {label} 이라 제품 문서를 만들지 않음")
    else:
        idea_file = idea_dir / f"{stem}_제품아이디어.json"
        reused = False
        if idea_file.exists() and not a.new_idea:      # 같은 PDF 는 같은 제품·코드를 써야 다시 돌릴 때 교체된다
            idea = json.loads(idea_file.read_text(encoding="utf-8"))
            reused = bool(idea.get("product_name") and idea.get("topic_code"))
        if not reused:
            overview = a.overview.read_text(encoding="utf-8") if a.overview and a.overview.exists() else ""
            idea = tech_idea(ko, llm, overview)
        product = re.sub(r"[\s#—|;<>()\[\]]", "", str(idea.get("product_name") or "신제품"))
        topic = pick_topic(idea, a.corpus, product, reused)
        idea["product_name"], idea["topic_code"] = product, topic
        idea_file.write_text(json.dumps(idea, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"   제품 이름: {product} (코드 {topic}{', 저장된 아이디어 재사용' if reused else ''})"
              f" / 연구 분야: {idea.get('research_area')}")
        log["tech_idea"] = idea
 
        print("[4] 청크 라우팅 -> 종류별 문서 생성 -> " + ("기존 코퍼스 문서에 추가" if apply else "초안만 작성"))
        labels, scores, z, names = route_chunks(ko_chunks, embedder, a.corpus)
        dist = {n_: labels.count(n_) for n_ in names}
        print(f"   배정 분포: {dist}")
        (a.out / f"{stem}_라우팅.json").write_text(json.dumps(
            [{"chunk": i, "route": labels[i],
              "score": {n_: round(float(scores[i, j]), 3) for j, n_ in enumerate(names)},
              "z": {n_: round(float(z[i, j]), 2) for j, n_ in enumerate(names)},
              "text": ko_chunks[i][:80]} for i in range(len(ko_chunks))], ensure_ascii=False, indent=1), encoding="utf-8")
        log["routing"] = dist
 
        docs = generate_docs(ko_chunks, labels, z, names, idea, product, refs, llm)
        unit_path = a.corpus / TARGETS["단위코드설명서"][0]
        cleaned14, removed14, next_no = unit_state(unit_path, topic)
        blocks = assemble(docs, product, topic, idea, next_no)
        draft_dir = a.out / "초안" / stem
        draft_dir.mkdir(parents=True, exist_ok=True)
        log["docs"] = {}
        for name, d in docs.items():
            fname = TARGETS[name][0]
            for why in d["dropped"]:
                rec(fname, "섹션 제외", why)
            if not d["ok"]:
                rec(fname, "문서 제외", f"{name}: 형식에 맞는 섹션이 {len(d['secs'])}개뿐이라 넣지 않음")
                log["docs"][name] = {"result": "문서 제외", "dropped": d["dropped"]}
                print(f"   {fname}: 넣지 않음 (형식에 맞는 섹션 부족)")
                continue
            doc_id, block = blocks[name]
            (draft_dir / fname).write_text(block.rstrip("\n") + "\n", encoding="utf-8")   # 넣은 내용의 사본
            detail = (f"{doc_id} ({product}): 섹션 {len(d['secs'])}개, 근거 청크 {len(d['used'])}개"
                      + (f", 길이 범위 밖 섹션 {d['off_length']}개" if d["off_length"] else ""))
            if not apply:
                action = "초안만 작성(미반영)"
                rec(f"초안/{stem}/{fname}", action, detail)
            else:
                f = a.corpus / fname
                backup(f)
                if name == "단위코드설명서":
                    f.write_text(cleaned14.rstrip("\n") + "\n\n" + block.rstrip("\n") + "\n", encoding="utf-8")
                    action = "교체됨" if removed14 else "추가됨"
                    detail += f", 이전 단위 {removed14}개 삭제" if removed14 else ""
                else:
                    action = upsert_doc(f, doc_id, block)
                rec(fname, action, detail)
            print(f"   {fname}: {action} — {detail}")
            log["docs"][name] = {"result": action, "doc_id": doc_id, "sections": [s["head"] for s in d["secs"]],
                                 "dropped": d["dropped"], "used_chunks": d["used"]}
 
    (a.out / f"{stem}_run_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"완료: {a.out.resolve()}  (변경 내역: 변경기록.csv)")
 
 
if __name__ == "__main__":
    sys.exit(main())
 