"""Check cross-references, captions, and citations in converted .docx."""
import os
import re
import zipfile

BASE = r'd:\THWork\Sleep-algorithms\paper\SleepMedicine'


def paras(path):
    with zipfile.ZipFile(path) as z:
        xml = z.read('word/document.xml').decode('utf-8')
    out = []
    for p in re.findall(r'<w:p[ >].*?</w:p>', xml, re.S):
        txt = ''.join(re.findall(r'<(?:w|m):t[^>]*>(.*?)</(?:w|m):t>', p, re.S))
        if txt.strip():
            out.append(txt.strip())
    plain = '\n'.join(out)
    return plain


for name in ['main.docx', 'supplementary.docx']:
    print('=' * 70)
    print(name)
    txt = paras(os.path.join(BASE, name))
    # unresolved LaTeX commands
    for pat in [r'\\ref\{[^}]*\}', r'\\cite\w*\{', r'\\label\{',
                r'\\includegraphics', r'\\textbf', r'\\section',
                r'\\begin\{', r'Fig\.\s*\\', r'\?\?']:
        hits = re.findall(pat, txt)
        if hits:
            print(f'UNRESOLVED {pat}: {len(hits)}  e.g. {hits[:3]}')
    # captions
    for kw in ['Table 1', 'Table 2', 'Table 3', 'Table 4', 'Figure 1',
               'Figure 2', 'Figure 3', 'Figure 4', 'Table S1', 'Table S5']:
        idx = txt.find(kw)
        if idx >= 0:
            print(f'  caption "{kw}":', txt[idx:idx + 110].replace('\n', ' '))
    # citation style sample
    cites = re.findall(r'\[\d+(?:[,\-–]\d+)*\]', txt)
    print('numeric citations found:', len(cites), 'sample:', cites[:8])
    # leftover ?? from unresolved refs
    print('contains "??":', '??' in txt)
    # beginning of body
    print('--- first 400 chars ---')
    print(txt[:400])
