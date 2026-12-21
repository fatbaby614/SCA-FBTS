"""Inspect tblCaption (Word native caption property) on each table."""
import os
import re
import zipfile

BASE = r'd:\THWork\Sleep-algorithms\paper\SleepMedicine'

for name in ['main.docx', 'supplementary.docx']:
    path = os.path.join(BASE, name)
    with zipfile.ZipFile(path) as z:
        xml = z.read('word/document.xml').decode('utf-8')
    print('=' * 70)
    print(name)
    # find each table and its tblPr
    for i, tm in enumerate(re.finditer(r'<w:tbl[ >].*?</w:tbl>', xml, re.S)):
        block = tm.group(0)
        cm = re.search(r'<w:tblCaption w:val="([^"]*)"', block)
        cap = cm.group(1)[:100] if cm else '(no tblCaption)'
        print(f'table {i}: {cap}')
