"""Dump body order of paragraphs vs tables to inspect caption duplication."""
import os
import re
import zipfile

BASE = r'd:\THWork\Sleep-algorithms\paper\SleepMedicine'
path = os.path.join(BASE, 'main.docx')

with zipfile.ZipFile(path) as z:
    xml = z.read('word/document.xml').decode('utf-8')

body = re.search(r'<w:body>(.*)</w:body>', xml, re.S).group(1)

# tokenize top-level-ish blocks: split on paragraph or table boundaries
tokens = re.findall(r'<w:tbl[ >].*?</w:tbl>|<w:p[ >].*?</w:p>', body, re.S)

ti = 0
for tok in tokens:
    if tok.startswith('<w:tbl'):
        first = ''.join(re.findall(r'<(?:w|m):t[^>]*>(.*?)</(?:w|m):t>', tok, re.S))
        print(f'[TABLE {ti}] first cells: {first[:90]}')
        ti += 1
    else:
        txt = ''.join(re.findall(r'<(?:w|m):t[^>]*>(.*?)</(?:w|m):t>', tok, re.S)).strip()
        if re.match(r'^(Table|Figure)\s', txt) or 'caption' in tok:
            print(f'   CAPTION-PARA: {txt[:140]}')
