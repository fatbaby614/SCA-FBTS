import zipfile, re, sys

P = r'd:\THWork\Sleep-algorithms\paper\SleepMedicine\main.docx'
xml = zipfile.ZipFile(P).read('word/document.xml').decode('utf-8', 'ignore')
paras = re.findall(r'<w:p[ >].*?</w:p>', xml, re.S)
print('total <w:p> =', len(paras))
print()
print('=== FIRST 14 PARAGRAPHS, RAW TEXT ===')
cnt = 0
for p in paras:
    t = ''.join(re.findall(r'<w:t[^>]*>(.*?)</w:t>', p, re.S))
    t = t.replace('&amp;', '&').strip()
    if not t:
        continue
    cnt += 1
    print(f'{cnt:3d}| {t[:110]}')
    if cnt >= 14:
        break