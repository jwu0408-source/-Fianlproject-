"""PC에서 기존 15_기술카드(30장)·16_인재상_행동지표(TAL-02)를 1106e에 합치는 스크립트 (문서 세션 2026-11-07).
이 세션에는 두 파일이 없어 새 카드 38장만 넣었다. PC에서 한 번 실행한다.

1단계(제안만): python apply_1106e_pc.py --old15 <기존 15.md> --corpus corpus_v3
   → 15_related_제안.tsv 생성 (카드 ID, 직무, 제안 related, 점수). 사람이 열어 고친다.
2단계(적용):  python apply_1106e_pc.py --old15 <기존 15.md> --tal16 <기존 16.md> --corpus corpus_v3 --map 15_related_제안.tsv --apply
   → 기존 카드 30장 META에 related·tier=0·doc_type=criteria·stages=2차를 넣고(본문·ID는 그대로),
     새 카드 38장 앞에 붙여 corpus/15_기술카드.md를 다시 쓴다. 16은 TAL-02 META stages=1차|2차로 고쳐 corpus에 넣는다.
   그 뒤 python verify_1106e.py corpus_v3 로 검사.
"""
import re, sys, argparse, os
ap = argparse.ArgumentParser()
ap.add_argument('--old15'); ap.add_argument('--tal16'); ap.add_argument('--corpus', required=True)
ap.add_argument('--map'); ap.add_argument('--apply', action='store_true')
a = ap.parse_args()
P = lambda n: os.path.join(a.corpus, n)
jd = open(P('13_JD요구역량체크리스트.md'), encoding='utf-8').read()
JDC = {}
for s in re.split(r'\n(?=## JDC)', jd)[1:]:
    h = s.split('\n')[0].split()
    kw = re.search(r'역량 키워드: (.*)', s)[1]
    q = re.search(r'질문 방향: (.*)', s)[1]
    JDC[h[1]] = (h[1].split('-')[1], int(h[1].split('-')[2]), ' '.join(h[2:]) + ' ' + kw + ' ' + q)
tok = lambda t: {w.lower() for w in re.findall(r'[가-힣]{2,}|[A-Za-z][A-Za-z0-9+#.]{1,}', t)}
STOP = tok('있는지 설명하는지 본다 묻는다 확인한다 어떻게 무엇을 때의 하는지 이유와 방법을 방법 경우 기준 차이')

def sections(t):
    parts = re.split(r'\n(?=## )', t)
    return parts[0], parts[1:]

def card_info(sec):
    head = sec.split('\n')[0][3:].strip()
    mt = re.search(r'<!--meta:[^>]*-->', sec)
    mt = mt[0] if mt else ''
    cid = (re.search(r'doc=([^;]+)', mt) or [None, head.split()[0]])[1]
    dept = re.search(r'dept=([A-Z]+)', mt)
    dept = dept[1] if dept else re.search(r'-(BE|AI|FE|DATA|EMB)-', cid + '-' + head)[1]
    return cid, dept, mt

def propose(sec, dept):
    ct = tok(sec) - STOP
    sc = []
    for j, (d, n, txt) in JDC.items():
        if d != dept or n > 20: continue  # 기존 카드는 옛 JDC-*-01~20 기준으로 만든 것
        jt = tok(txt) - STOP
        sc.append((len(ct & jt) / (len(jt) ** 0.5 + 1e-9), j))
    sc.sort(reverse=True)
    top = [j for s, j in sc[:3] if s >= 0.6 * sc[0][0] and s > 0] or [sc[0][1]]
    return top, sc[0][0]

old = open(a.old15, encoding='utf-8').read() if a.old15 else ''
_, olds = sections(old)
olds = [s for s in olds if '<!--meta:' in s and re.search(r'CARD', s.split('\n')[0] + s)]
if not a.apply:
    with open('15_related_제안.tsv', 'w', encoding='utf-8') as f:
        f.write('card_id\tdept\trelated\tscore\ttitle\n')
        for s in olds:
            cid, dept, _ = card_info(s)
            top, best = propose(s, dept)
            f.write(f"{cid}\t{dept}\t{'|'.join(top)}\t{best:.2f}\t{s.split(chr(10))[0][3:]}\n")
    print(f'기존 카드 {len(olds)}장 → 15_related_제안.tsv. 열어서 related를 확인·수정한 뒤 --apply로 다시 실행.')
    sys.exit(0)

M = {}
for line in open(a.map, encoding='utf-8').read().splitlines()[1:]:
    c = line.split('\t'); M[c[0]] = c[2]
new = open(P('15_기술카드.md'), encoding='utf-8').read()
nhead, news = sections(new)
new_ids = {card_info(s)[0] for s in news}
out = []
for s in olds:
    cid, dept, mt = card_info(s)
    if cid in new_ids: sys.exit(f'ID 충돌: {cid} (새 카드 번호를 바꿔야 함)')
    rel = M.get(cid) or sys.exit(f'{cid}: 제안표에 related 없음')
    for r in rel.split('|'):
        if r not in JDC or JDC[r][0] != dept: sys.exit(f'{cid}: related {r} 가 13에 없거나 직무가 다름')
    m2 = mt
    if 'doc=' not in m2: m2 = m2.replace('<!--meta: ', f'<!--meta: doc={cid}; ', 1)
    for k, v in (('doc_type', 'criteria'), ('tier', '0'), ('related', rel), ('stages', '2차')):
        m2 = re.sub(rf'{k}=[^;>]*', f'{k}={v}', m2) if f'{k}=' in m2 else m2.replace('-->', f'; {k}={v}-->')
    m2 = m2.replace(';;', ';').replace('; ;', ';')
    out.append(s.replace(mt, m2, 1))  # 본문·헤딩은 그대로
open(P('15_기술카드.md'), 'w', encoding='utf-8').write(nhead.rstrip() + '\n\n' + '\n'.join(x.rstrip() + '\n' for x in out + news))
print(f'15: 기존 {len(out)} + 새 {len(news)} = {len(out) + len(news)}장')
if a.tal16 and os.path.exists(P('16_인재상_행동지표.md')):
    print('16: 코퍼스에 이미 있음(1106g부터 포함) → --tal16 무시')
elif a.tal16:
    t = open(a.tal16, encoding='utf-8').read()
    def fix(m):
        x = m[0]
        return re.sub(r'stages=[^;>]*', 'stages=1차|2차', x) if 'stages=' in x else x.replace('-->', '; stages=1차|2차-->')
    t2, n = re.subn(r'<!--meta: doc=TAL-02;[^>]*-->', fix, t)
    if n == 0: sys.exit('16: doc=TAL-02 META를 찾지 못함')
    t2 = re.sub(r'tier=4', 'tier=0', t2)
    open(P('16_인재상_행동지표.md'), 'w', encoding='utf-8').write(t2)
    print(f'16: TAL-02 META {n}곳 stages=1차|2차')
