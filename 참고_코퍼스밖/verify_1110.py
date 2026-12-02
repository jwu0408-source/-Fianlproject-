"""1110a 완료 검사 (확장 요청 1110 7절, 문서 세션 2026-11-10). 사용: python verify_1110.py <코퍼스> [<기준 코퍼스 1106n>]"""
import re, sys, glob, os, collections
D = sys.argv[1]; B = sys.argv[2] if len(sys.argv) > 2 else None
T = {os.path.basename(f): open(f, encoding='utf-8').read() for f in sorted(glob.glob(os.path.join(D, '*.md')))}
ERR, WARN = [], []
PRODUCTS = {'MED': '루미스캔', 'DRN': '스카이패스', 'TKT': '줄서기', 'PAY': '페이셈', 'FAC': '팩토리워치', 'CSB': '말동무'}
MAIN = {'MED': 'AI BE FE EMB DATA', 'DRN': 'AI BE FE EMB DATA', 'TKT': 'AI BE FE EMB DATA', 'PAY': 'BE DATA FE', 'FAC': 'EMB DATA AI', 'CSB': 'AI BE FE'}
NEW = ['PAY', 'FAC', 'CSB']
NAMES = ["한빛대학병원", "서해의료원", "대한물류센터", "청림제약", "한강아레나", "별빛엔터", "LS-Infer", "lumiq", "LS-View", "LS-Edge",
         "SP-Hub", "SP-Nav", "SP-Sim", "JS-Seat", "JS-Gate", "JS-Door", "미리내몰", "솔빛마켓", "PS-Gate", "PS-Ledger", "PS-Recon",
         "동해정밀", "한결화학", "FW-Edge", "FW-Hub", "FW-Pred", "누리통신", "가온카드", "MD-Bot", "MD-Retr", "MD-Guard"]
IDPRE = re.compile(r'\b(?:INC|ISS|TST|PRJ|RES|PUB|UNT|HRQ|GDE|CRT|NTC|TAL|JDC)-[A-Z0-9]')
DAY = re.compile(r'\d{1,2}월\s*\d{1,2}일')
DOCK = {'doc', 'doc_type', 'tier', 'topic', 'disclosure', 'status', 'stages', 'paired_doc', 'algo'}  # algo = 14 단위 코드(0016)
SECK = {'sec', 'dept', 'level', 'ct_band', 'related'}
DTYPES = {'project', 'incident', 'open_issue', 'test_result', 'research', 'unit_code', 'talent', 'criteria', 'notice'}
T04 = {'문제 정의': 'S', '관련 연구': 'S', '가설': 'S', '막힌 지점': 'S', '한계와 남은 문제': 'S', '초록': 'H', '방법': 'H', '진행한 실험': 'H', '실험 결과': 'H', '사내 기술 보고서': 'H', '참고 문헌': 'X'}
T06 = {'개요': 'S', '현상': 'S', '영향 범위': 'S', '탐지 경위': 'S', '경과': 'S', '남은 위험': 'S', '처음 세운 가설과 확인': 'H', '원인': 'H', '즉시 조치': 'H', '후속 조치': 'H', '선택하지 않은 대안': 'H'}
T06B = {'개요', '현상', '영향 범위', '경과', '원인', '조치', '후속 조치', '개요와 원인', '원인과 후속 조치'}  # 뒤 두 개는 기존 공개판 제목(유지)
T07 = {'현상': 'S', '영향 범위': 'S', '남은 질문': 'S', '지금까지 시도한 것': 'H', '버린 방법': 'H'}
T02 = {'배경과 요구사항': 'S', '제약': 'S', '남은 과제': 'S', '현재 방식': 'H', '결정 이유': 'H', '운영 수치': 'H'}
T05 = {'개요': 'S', '시험 조건': 'S', '결과': 'H', '판단': 'H'}

def docs_of(t):
    for p in re.split(r'\n(?=# )', '\n' + t)[1:]:
        m = re.search(r'<!--meta: (doc=[^>]*)-->', p)
        if not m: continue
        dm = dict(kv.split('=', 1) for kv in m[1].split('; '))
        secs = []
        for s in re.split(r'\n(?=## )', p)[1:]:
            lines = s.split('\n'); head = lines[0][3:].strip()
            sm = re.search(r'<!--meta: (sec=[^>]*)-->', s)
            meta = dict(kv.split('=', 1) for kv in sm[1].split('; ')) if sm else {}
            fb = re.search(r'<!--forbid: ([^>]*)-->', s)
            body = '\n'.join(l for l in lines[1:] if not l.startswith('<!--')).strip()
            secs.append(dict(head=head, meta=meta, forbid=fb[1].split('|') if fb else None, body=body))
        yield dm, p.split('\n')[0] if p.startswith('# ') else p.split('\n', 1)[0], secs

ALL = {}
for fn, t in T.items():
    for dm, title, secs in docs_of(t):
        ALL[dm['doc']] = (fn, dm, title, secs)
IDS = set(ALL) | {s['head'].split()[0] for _, _, _, ss in ALL.values() for s in ss if re.match(r'(UNT-A\d+|JDC-|CRT-CARD-|HRQ-)', s['head'])}

def role(fn, dm, head):
    if dm['doc_type'] == 'research': return T04.get(head, '?')
    if dm['doc_type'] == 'incident' and dm['tier'] == '2': return T06.get(head, '?')
    if dm['doc_type'] == 'incident' and dm['tier'] == '3': return 'P' if head in T06B else '?'
    if dm['doc_type'] == 'open_issue': return T07.get(head, '?')
    if dm['doc_type'] == 'test_result': return T05.get(head, '?')
    if dm['doc_type'] == 'project' and dm['tier'] == '2':
        m = re.match(r'.+ 상세 [\d.]+\. .+ — (.+)$', head)
        return T02.get(m[1], '?') if m else '?'
    return '-'

# 9. META·doc_type
for d, (fn, dm, title, secs) in ALL.items():
    fmtB = 'dept' in dm  # 13·14·15 형식 B(문서 META에 섹션 칸)
    if set(dm) - DOCK - (SECK if fmtB else set()): ERR.append(f'[9] {d}: 문서 META 칸 {set(dm) - DOCK}')
    if dm['doc_type'] not in DTYPES: ERR.append(f'[9] {d}: doc_type {dm["doc_type"]}')
    if dm.get('tier') not in list('0123'): ERR.append(f'[9] {d}: tier {dm.get("tier")}')
    for s in secs:
        if s['meta'] and set(s['meta']) - SECK: ERR.append(f'[9] {d} {s["head"][:20]}: 섹션 META 칸 {set(s["meta"]) - SECK}')
        if not s['meta'] and not fmtB: ERR.append(f'[9] {d} {s["head"][:20]}: 섹션 META 없음')
        for r in (s['meta'].get('related', '') + ('|' + dm.get('related', '') if fmtB else '')).split('|'):
            if r and r not in IDS: ERR.append(f'[9] {d}: related 대상 없음 {r}')
# 4. 섹션 제목
for d, (fn, dm, title, secs) in ALL.items():
    chk = dm['doc_type'] in ('research', 'test_result', 'open_issue') or (dm['doc_type'] == 'incident') or (dm['doc_type'] == 'project' and dm['tier'] == '2')
    if not chk: continue
    for s in secs:
        if role(fn, dm, s['head']) == '?': ERR.append(f'[4] {d}: 목록 밖 제목 "{s["head"]}"')
    if dm['doc_type'] == 'incident' and dm['tier'] == '2' and not 7 <= len(secs) <= 11: ERR.append(f'[4] {d}: 섹션 수 {len(secs)} (7~11)')
    if dm['doc_type'] == 'research' and dm['topic'] in NEW + ['MED', 'DRN', 'TKT'] and int(re.sub(r'\D', '', d.split('-')[-1]) or 0) and not 4 <= len(secs) <= 10: WARN.append(f'[4] {d}: 연구 섹션 수 {len(secs)}')
    if dm['doc_type'] == 'project' and dm['tier'] == '2':
        tops = collections.defaultdict(set)
        for s in secs:
            m = re.match(r'.+ 상세 ([\d.]+)\. ', s['head'])
            if m: tops[m[1]].add(role(fn, dm, s['head']))
        for k, v in tops.items():
            if not ({'S'} & v and {'H'} & v) and k != '0': ERR.append(f'[4] {d}: 주제 {k} 상황·숨김 둘 다 있어야 함 {v}')
# 10. 길이
LONG = []
for d, (fn, dm, title, secs) in ALL.items():
    if dm['tier'] not in '12': continue
    for s in secs:
        if s['head'] == '참고 문헌': continue
        n = len(s['body'])
        if not 300 <= n <= 800: LONG.append(f'{d} | {s["head"][:30]} | {n}')
# 5. 상황/숨김 겹침 — 같은 문서 숨김 섹션과 8글자 이상 그대로 겹치는 곳. 20글자 이상은 하나씩 나열(문장 복사 의심), 8~19글자는 개수만.
OV8 = 0; OV20 = []
def norm(x): return re.sub(r'\s+', ' ', x)
for d, (fn, dm, title, secs) in ALL.items():
    rs = [(role(fn, dm, s['head']), s) for s in secs]
    hid = ' \n '.join(norm(s['body']) for r, s in rs if r == 'H')
    if not hid: continue
    for r, s in rs:
        if r != 'S': continue
        b = norm(s['body']); best = 0; i = 0
        while i + 8 <= len(b):
            n = 8
            if b[i:i + n] in hid:
                while i + n < len(b) and b[i:i + n + 1] in hid: n += 1
                seg = b[i:i + n]
                if not re.fullmatch(r'[\s\d,.|:%~\-]+', seg):
                    best = max(best, n)
                    if n >= 20: OV20.append(f'{d} {s["head"][:20]}: "{seg[:40]}"')
                i += n
            else: i += 1
        if best >= 8: OV8 += 1
WARN.append(f'[5] 상황 섹션 중 숨김과 8글자 이상 겹침이 있는 섹션 {OV8}개 (20글자 이상 {len(OV20)}곳은 아래 목록)')
WARN += ['[5] ' + x for x in OV20]
# 7. tier 3 누출
for d, (fn, dm, title, secs) in ALL.items():
    if dm['tier'] != '3': continue
    for s in secs:
        txt = s['head'] + ' ' + s['body']
        for n in NAMES:
            if n in txt: ERR.append(f'[7] {d}: 고유 이름 {n}')
        if IDPRE.search(txt): ERR.append(f'[7] {d}: 내부 ID {IDPRE.search(txt)[0]}')
        if s['forbid'] is not None: ERR.append(f'[7] {d}: tier 3에 forbid 줄')
        if dm['doc_type'] == 'incident' and DAY.search(txt): ERR.append(f'[7] {d}: 일 단위 날짜')
# forbid 누락 (tier 1·2)
for d, (fn, dm, title, secs) in ALL.items():
    if dm['tier'] not in '12': continue
    for s in secs:
        if s['forbid'] is None: ERR.append(f'[forbid] {d} {s["head"][:20]}: forbid 줄 없음'); continue
        for n in NAMES:
            if n in s['body'] and n not in s['forbid']: ERR.append(f'[forbid] {d} {s["head"][:20]}: {n} 누락')
        for m in re.findall(r'\b((?:INC|ISS|RES|TST|PRJ)-(?:MED|DRN|TKT|PAY|FAC|CSB))', s['body']):
            if m not in s['forbid']: ERR.append(f'[forbid] {d} {s["head"][:20]}: {m} 누락')
# 2. 짝
pairs = 0
for d, (fn, dm, title, secs) in ALL.items():
    if dm['doc_type'] == 'incident' and dm['tier'] == '2' and dm.get('status') == 'resolved':
        p = d + '-P'
        if p not in ALL: ERR.append(f'[2] {d}: 공개판 없음'); continue
        pdm = ALL[p][1]
        if pdm.get('paired_doc') != d: ERR.append(f'[2] {p}: paired_doc 다름')
        ym = lambda ss: set(re.findall(r'(20\d\d)년\s*(\d{1,2})월', ' '.join(x['body'] for x in ss)))
        a, b = ym(secs), ym(ALL[p][3])
        if b - a: ERR.append(f'[2] {d}: 공개판에만 있는 연·월 {b - a}')
        if not (a & b): ERR.append(f'[2] {d}: 연·월 공통 없음 {a} / {b}')
        c06 = ' '.join(x['body'] for x in secs if x['head'] == '원인')
        c06b = ' '.join(x['body'] for x in ALL[p][3] if '원인' in x['head'])
        miss = [n for n in set(re.findall(r'\d+(?:\.\d+)?', c06b)) if n not in ' '.join(x['body'] for x in secs)]
        if miss: WARN.append(f'[2] {d}: 공개판 원인 수치가 상세판에 없음 {miss}')
        if not c06: ERR.append(f'[2] {d}: 상세판 원인 섹션 없음')
        if not c06b: WARN.append(f'[2] {p}: 공개판에 원인 섹션 없음(기존 형식, 원인은 다른 섹션에 있음)')
        pairs += 1
for d, (fn, dm, title, secs) in ALL.items():
    if dm.get('paired_doc') and dm['paired_doc'] not in ALL: ERR.append(f'[2] {d}: paired_doc 대상 없음')
# 3. related 비율
rel = collections.Counter(); tot = collections.Counter(); NOREL = []
for d, (fn, dm, title, secs) in ALL.items():
    if dm['tier'] != '2' or dm['doc_type'] not in ('incident', 'open_issue', 'project', 'test_result'): continue
    tp = dm['topic']; tot[tp] += 1
    rs = {r for s in secs for r in s['meta'].get('related', '').split('|') if r.startswith(f'RES-{tp}-')}
    if rs: rel[tp] += 1
    else: NOREL.append(d)
# 1. 칸 표
CNT = collections.Counter()
for d, (fn, dm, title, secs) in ALL.items():
    tp = dm.get('topic')
    if tp not in PRODUCTS or dm['tier'] not in '123': continue
    for s in secs:
        for dp in s['meta'].get('dept', '').split('|'):
            CNT[(tp, dp, dm['tier'], s['meta'].get('ct_band') if dm['tier'] == '3' else '')] += 1
SHORT = []
for tp in PRODUCTS:
    for dp in MAIN[tp].split():
        c = [CNT[(tp, dp, '3', b)] for b in '하중상'] + [CNT[(tp, dp, '2', '')], CNT[(tp, dp, '1', '')]]
        if min(c[:3]) < 2 or c[3] < 4 or c[4] < 2: SHORT.append(f'{tp}/{dp} {c}')
# 6. 02·05·03 문장 보존
LOST = []
if B:
    for fn in ('02_2급프로젝트.md', '05_테스트결과.md', '03_1급프로젝트.md', '06_장애회고.md', '06b_공개장애회고.md'):
        old = open(os.path.join(B, fn), encoding='utf-8').read(); new = re.sub(r'\s+', ' ', T[fn])
        body = '\n'.join(l for l in old.split('\n') if not l.startswith(('<!--', '#')))
        sents = [x.strip() for x in re.split(r'(?<=[다요음함됨임\.])\s+|\n', body) if len(x.strip()) >= 15]
        lost = [x for x in sents if re.sub(r'\s+', ' ', x) not in new]
        if fn in ('02_2급프로젝트.md', '05_테스트결과.md', '03_1급프로젝트.md'): LOST += [f'{fn}: {x[:60]}' for x in lost]
        elif fn == '06b_공개장애회고.md': LOST += [f'{fn}: {x[:60]}' for x in lost]
        else: WARN.append(f'[6] 06 상세판: 원문 그대로 남지 않은 문장 {len(lost)}/{len(sents)} (다시 쓴 것 — 수치 보존은 따로 검사)')
    # 06 수치 보존
    oldd = dict((dm['doc'], secs) for dm, _, secs in docs_of(open(os.path.join(B, '06_장애회고.md'), encoding='utf-8').read()))
    for d, secs in oldd.items():
        if d not in ALL: ERR.append(f'[6] {d}: 상세판이 없어짐'); continue
        o = set(re.findall(r'\d+(?:[.,:]\d+)*', ' '.join(s['body'] for s in secs)))
        n = ' '.join(s['body'] for s in ALL[d][3])
        miss = [x for x in o if x not in n]
        if miss: ERR.append(f'[6] {d}: 원문 수치 빠짐 {miss[:6]}')
# 8. 참고 문헌
REFS = []
for d, (fn, dm, title, secs) in ALL.items():
    for s in secs:
        if s['head'] == '참고 문헌':
            REFS += [f'{d} | {l.strip("- ").strip()}' for l in s['body'].split('\n') if l.strip()]

print('== 1. 제품×직무 칸 [t3 하,중,상, t2, t1] — 기준 미달'); print('\n'.join(SHORT) or '없음')
print('\n== 2. 공개판↔상세판 짝:', pairs, '쌍')
print('\n== 3. tier 2 → 같은 제품 tier 1 related 비율')
for tp in PRODUCTS: print(f'  {tp}: {rel[tp]}/{tot[tp]}')
print('  related 없는 tier 2:', ', '.join(NOREL) or '없음')
print('\n== 6. 02·03·05·06b 원문 문장 누락:', len(LOST)); print('\n'.join(LOST[:30]))
print('\n== 8. 참고 문헌', len(REFS)); print('\n'.join(REFS))
print('\n== 10. tier 1·2 섹션 길이 300~800 밖:', len(LONG)); print('\n'.join(LONG))
print('\n== 경고', len(WARN)); print('\n'.join(WARN))
print('\n== 오류', len(ERR)); print('\n'.join(ERR))
sys.exit(1 if ERR or LOST else 0)
