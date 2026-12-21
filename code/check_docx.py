"""Inspect converted .docx files: text order, styles, media, equations."""
import os
import re
import zipfile

BASE = r'd:\THWork\Sleep-algorithms\paper\SleepMedicine'


def inspect(name):
    path = os.path.join(BASE, name)
    with zipfile.ZipFile(path) as z:
        xml = z.read('word/document.xml').decode('utf-8')
        media = [n for n in z.namelist() if n.startswith('word/media')]
    print('=' * 70)
    print(name)
    print('media files:', media)

    # paragraph text with style
    rows = []
    for p in re.findall(r'<w:p[ >].*?</w:p>', xml, re.S):
        txt = ''.join(re.findall(r'<(?:w|m):t[^>]*>(.*?)</(?:w|m):t>', p, re.S))
        st = re.findall(r'<w:pStyle w:val="([^"]+)"', p)
        if txt.strip():
            rows.append((st[0] if st else '', txt.strip()))

    # email segment
    i = xml.find('E-mail')
    seg = re.sub(r'<[^>]+>', '|', xml[i - 100:i + 400])
    print('--- E-mail segment ---')
    print(seg)

    # References heading style
    for st, txt in rows:
        if txt.strip() in ('References', '1 References') or re.fullmatch(
                r'\d*\.?\s*References', txt.strip()):
            print('References heading -> style:', st, '| text:', txt)

    print('reference-like entries:', sum(
        1 for _, t in rows if re.match(r'^\[\d+\]', t)))
    print('tables:', xml.count('<w:tbl>'))
    print('images:', xml.count('<w:drawing>'))
    print('omath:', xml.count('<m:oMath') )
    # section headings
    heads = [(st, t) for st, t in rows if 'Heading' in st or st.startswith('a')]
    print('--- headings ---')
    for st, t in heads[:60]:
        print(f'  [{st}] {t[:90]}')


if __name__ == '__main__':
    inspect('main.docx')
    inspect('supplementary.docx')
