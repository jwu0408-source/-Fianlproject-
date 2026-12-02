"""1106e 코퍼스 검사 (문서 세션 2026-11-07). 사용: python verify_1106e.py <코퍼스 폴더>"""
import re, sys, glob, os
D = sys.argv[1] if len(sys.argv) > 1 else 'c'
files = sorted(glob.glob(os.path.join(D, '*.md')))
txt = {os.path.basename(f): open(f, encoding='utf-8').read() for f in files}
ids, errs = set(), []
for t in txt.values():
    ids |= set(re.findall(r'<!--meta: doc=([^;]+);', t))
    ids |= set(re.findall(r'^## ((?:UNT-A\d+|JDC-[A-Z]+-\d+|CRT-CARD-[A-Z]+-\d+|HRQ-[A-Z]+-[A-Z]+-R\d+))\b', t, re.M))  # 섹션 ID도 인정
JDC = {}
for m in re.finditer(r'^## (JDC-([A-Z]+)-\d+)', txt.get('13_JD요구역량체크리스트.md', ''), re.M):
    JDC[m[1]] = m[2]
for fn, t in txt.items():
    for m in re.finditer(r'<!--meta:[^>]*-->', t):
        mt = m[0]
        tv = re.search(r'tier=(\d)', mt)
        if tv and tv[1] not in '0123': errs.append(f'{fn}: tier={tv[1]}')
        r = re.search(r'related=([^;>]+)', mt)
        if r:
            for x in r[1].strip(' -').split('|'):
                if x not in ids: errs.append(f'{fn}: related 대상 없음 {x}')
        d = re.search(r'doc=(CRT-CARD-([A-Z]+)-\d+)', mt)
        if d:
            if not r: errs.append(f'{fn}: {d[1]} related 없음')
            else:
                for x in r[1].strip(' -').split('|'):
                    if not x.startswith('JDC-'): errs.append(f'{d[1]}: related가 JD 역량 ID 아님 {x}')
                    elif JDC.get(x) != d[2]: errs.append(f'{d[1]}: 직무 다름 {x}')
            for k in ('doc_type=criteria', 'tier=0', 'stages=2차'):
                if k not in mt: errs.append(f'{d[1]}: {k} 아님')
jd = txt.get('13_JD요구역량체크리스트.md', '')
if jd.count('stages=1차|2차') != len(JDC): errs.append('13 stages 1차|2차 아닌 섹션 있음')
for fn, t in txt.items():
    for d in re.findall(r'doc=(TAL-02)[^>]*', t):
        pass
    for mt in re.findall(r'<!--meta: doc=TAL-02;[^>]*-->', t):
        if 'stages=1차|2차' not in mt: errs.append(f'{fn}: TAL-02 stages 1차|2차 아님')
ALGO_KEY = {"구현/시뮬레이션":"impl","DFS/BFS":"bfsdfs","완전탐색":"brute","그리디":"greedy","동적 계획법":"dp","이진 탐색":"bsearch","투 포인터/슬라이딩 윈도우":"twoptr","우선순위 큐/힙":"heap","해시":"hash","최단 경로(다익스트라)":"shortest","Union Find":"unionfind","정렬":"sort","백트래킹":"backtrack","누적 합":"prefix","위상 정렬":"topo","트리":"tree","비트마스킹":"bitmask","문자열":"string"}
ALGO = set(ALGO_KEY.values())
u14 = txt.get('14_단위코드설명서.md', '')
for h, mt in re.findall(r'^## (UNT-A\d+ .*)\n(<!--meta:[^\n]*-->)', u14, re.M):
    a = re.search(r'algo=([^;]+);', mt)
    if not a: errs.append(f'14: {h.split()[0]} algo 없음'); continue
    if a[1] not in ALGO: errs.append(f'14: {h.split()[0]} algo 18개 키 밖 {a[1]}')
    t_ = re.search(r' \((.+)\)\s*$', h)
    if t_ and ALGO_KEY.get(t_[1]) != a[1]: errs.append(f'14: {h.split()[0]} 제목 괄호와 algo 다름')
print('14 algo:', len(re.findall(r'<!--meta: doc=UNT-A[^>]*algo=', u14)), '/', len(re.findall(r'^## UNT-A', u14, re.M)))
TAL01 = ["안전 우선", "문제를 끝까지 따라가기", "함께 일하기", "정직한 기록", "사용자 현장 이해"]
h17 = txt.get('17_부서인력요청서.md', '')
for w in TAL01:
    if w in h17: errs.append(f'17: TAL-01 가치 이름 남음 {w}')
t16 = txt.get('16_인재상_행동지표.md', '')
if t16:
    n_ind = sum(len(re.findall(r'\d\) ', l)) for l in t16.splitlines() if l.startswith('- 행동 지표'))
    print('TAL-02 행동 지표', n_ind, '| 가치', len(re.findall(r'^## (?:OWN|COL|INT|CUS|GRW) ', t16, re.M)))
# 11-08 R9: HRQ 요건 항목
rids = re.findall(r'^## (HRQ-[A-Z]+-[A-Z]+-R\d+) ', h17, re.M)
if len(rids) != len(set(rids)): errs.append('17: 요건 ID 중복')
cov = {}
for doc, body in re.findall(r'^## (HRQ-[A-Z]+-[A-Z]+)-R\d+ [^\n]*\n<!--meta: sec=[^\n]*level=([^;]+);[^\n]*-->\n- 구분: (\S+)', h17, re.M) and [] or []:
    pass
for m in re.finditer(r'^## (HRQ-[A-Z]+-[A-Z]+)-R\d+ [^\n]*\n<!--meta: sec=[^\n]*level=([^;]+);[^\n]*-->\n- 구분: (\S+)', h17, re.M):
    for lv in m[2].split('|'):
        cov.setdefault((m[1], lv), {'필수': 0, '우대': 0})[m[3]] += 1
docs17 = re.findall(r'<!--meta: doc=(HRQ-[A-Z]+-[A-Z]+);', h17)
empty = []
for d in docs17:
    s2 = re.search(r'## ' + d + r' [^\n]*기술 요구\n<!--meta: sec=s2[^\n]*-->\n(\S+)', h17)
    if not s2 or not s2[1].startswith('[대체됨'): errs.append(f'17: {d} 옛 s2 [대체됨] 표시 없음')
    for lv in ['신입', '주니어', '시니어']:
        if cov.get((d, lv), {}).get('필수', 0) == 0: empty.append(f'{d}/{lv}')
print('HRQ 요건', len(rids), '| 필수 없는 부서×레벨', empty or '없음')
# 11-08 12:40: s1 모집 레벨 = 문서 level = 요건 level 합집합
LVS = ['신입', '주니어', '시니어']
for d in docs17:
    blk = h17.split('<!--meta: doc=' + d + ';', 1)[1].split('\n# ', 1)[0]
    s1 = re.search(r'<!--meta: sec=s1;[^\n]*-->\n([^\n]*)', blk)[1]
    s1 = re.sub(r'\[대체됨\][^→]*→\s*', '', s1)  # 대체된 옛 문장은 빼고 새 문장만
    sent = [x for x in re.split(r'(?<=다\.)\s', s1) if '요청한다' in x][0]
    hire = {l for l in LVS if re.search(l + r' \d+명', sent)}
    doclv = set().union(*[set(x.split('|')) for x in re.findall(r'<!--meta: sec=s[1-4];[^\n]*level=([^;]+);', blk)])
    reqlv = set().union(*[set(x.split('|')) for x in re.findall(r'^## ' + d + r'-R\d+ [^\n]*\n<!--meta:[^\n]*level=([^;]+);', blk, re.M)])
    if not (hire == doclv == reqlv):
        errs.append(f'17: {d} 레벨 불일치 s1모집={sorted(hire, key=LVS.index)} 문서={sorted(doclv, key=LVS.index)} 요건={sorted(reqlv, key=LVS.index)}')
print('17 레벨 일치 검사:', len(docs17), '부서')
cards = sorted(set(re.findall(r'doc=(CRT-CARD-[A-Z]+-\d+)', ''.join(txt.values()))))
from collections import Counter
print('파일', len(files), '| 카드', len(cards), dict(Counter(c.split('-')[2] for c in cards)))
covered = {x for t in txt.values() for mt in re.findall(r'<!--meta: doc=CRT-CARD[^>]*-->', t) for x in re.search(r'related=([^;>]+)', mt)[1].split('|')} if cards else set()
print('카드가 가리키는 JD 역량', len(covered), '/', len(JDC))
print('TAL-02 있음' if any('doc=TAL-02' in t for t in txt.values()) else 'TAL-02 없음 (16 파일 필요)')
print('오류', len(errs)); [print(' ', e) for e in errs[:40]]
sys.exit(1 if errs else 0)
