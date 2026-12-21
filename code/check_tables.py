"""Verify every Word table: row counts and first-row cell text."""
import os
import re
import zipfile

BASE = r'd:\THWork\Sleep-algorithms\paper\SleepMedicine'


def cell_texts(row):
    cells = re.findall(r'<w:tc>.*?</w:tc>', row, re.S)
    out = []
    for c in cells:
        t = ''.join(re.findall(r'<(?:w|m):t[^>]*>(.*?)</(?:w|m):t>', c, re.S))
        out.append(t)
    return out


for name in ['main.docx', 'supplementary.docx']:
    print('=' * 72)
    print(name)
    with zipfile.ZipFile(os.path.join(BASE, name)) as z:
        xml = z.read('word/document.xml').decode('utf-8')
    ti = 0
    for tm in re.finditer(r'<w:tbl>.*?</w:tbl>', xml, re.S):
        blk = tm.group(0)
        rows = re.findall(r'<w:tr>.*?</w:tr>', blk, re.S)
        cap = re.search(r'<w:tblCaption w:val="([^"]*)"', blk)
        head = cell_texts(rows[0]) if rows else []
        captxt = cap.group(1)[:45] if cap else '-'
        print(f'T{ti} rows={len(rows)} cap={captxt}')
        print(f'    head={head[:7]}')
        ti += 1
