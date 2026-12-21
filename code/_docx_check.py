import zipfile, re, sys, os

BASE = r'd:\THWork\Sleep-algorithms\paper\SleepMedicine'


def paras_text(xml):
    out = []
    for p in re.findall(r'<w:p[ >].*?</w:p>', xml, re.S):
        # normal text + math text, in document order
        t = ''
        for m in re.finditer(
                r'<m:t[^>]*>(.*?)</m:t>|<w:t[^>]*>(.*?)</w:t>', p, re.S):
            t += (m.group(1) or m.group(2) or '')
        t = t.replace('&amp;', '&').strip()
        if t:
            out.append(t)
    return out


for name in ['main.docx', 'supplementary.docx']:
    P = os.path.join(BASE, name)
    xml = zipfile.ZipFile(P).read('word/document.xml').decode('utf-8', 'ignore')
    texts = paras_text(xml)
    print('=' * 60)
    print(name, '| size', os.path.getsize(P), 'bytes')
    print('  paragraphs :', len(texts))
    print('  tables     :', len(re.findall(r'<w:tbl>', xml)))
    print('  images     :', len(re.findall(r'<w:drawing>', xml)))
    print('  OMML eqns  :', len(re.findall(r'<m:oMath[ >]', xml)))

    joined = ' '.join(texts)
    # required title-page items
    checks = {
        'title': 'Lightweight Riemannian Filter-Bank' in joined,
        'corresponding e-mail': 'yingq@uestc.edu.cn' in joined,
        'all 5 authors': all(a in joined for a in
                             ['Huang Tan', 'Xinrong Wang', 'Li Zhang',
                              'Xiangzhu Li', 'Guangqiang Yin']),
        '3 affiliations': joined.count('China.') >= 3,
        'abstract headings': all(h in joined for h in
                                 ['Background', 'Objective', 'Methods',
                                  'Results', 'Conclusions']),
        'keywords': 'automated hypnogram' in joined,
        'references section': 'References' in joined,
        'no raw LaTeX leak': not re.search(r'\\(textbf|begin|end|'
                                           r'citep|cite|ref)\b', joined),
        'no extbf artefact': 'extbf' not in joined,
    }
    for k, v in checks.items():
        print(f'  {"OK " if v else "FAIL"} {k}')

    # citation labels present?
    cites = re.findall(r'\[\d+(?:,\s*\d+)*\]', joined)
    print('  numeric citations found:', len(cites))
    if name == 'main.docx':
        for probe in ['76.63', '0.758', '5.4', 'ISRUC']:
            print(f"  contains '{probe}':", probe in joined)