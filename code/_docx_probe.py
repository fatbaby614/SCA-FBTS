import zipfile, re

P = r'd:\THWork\Sleep-algorithms\paper\SleepMedicine\main.docx'
xml = zipfile.ZipFile(P).read('word/document.xml').decode('utf-8', 'ignore')
paras = re.findall(r'<w:p[ >].*?</w:p>', xml, re.S)
out = []
for p in paras:
    t = ''
    for m in re.finditer(r'<m:t[^>]*>(.*?)</m:t>|<w:t[^>]*>(.*?)</w:t>', p, re.S):
        t += (m.group(1) or m.group(2) or '')
    t = t.replace('&amp;', '&').strip()
    if t:
        out.append(t)
print('=== LAST 14 PARAGRAPHS ===')
for i, t in enumerate(out[-14:], len(out) - 13):
    print(f'{i}| {t[:120]}')
print()
print('=== looking for reference-list markers ===')
for t in out:
    if re.search(r'(References|Bibliography|^\[\d+\]|et al)', t):
        print('  >', t[:120])