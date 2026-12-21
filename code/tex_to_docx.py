"""Build Word (.docx) versions of the manuscript and the supplementary material.

pandoc's LaTeX reader does not understand the elsarticle front-matter macros
(\\author[1]{..}, \\affiliation[..]{organization=..}, \\cortext[..]{..}), so those
blocks silently vanish from the output -- the .docx would carry the author
names but no affiliations, postal addresses or corresponding-author e-mail,
which the journal requires on the title page. This script rewrites the source
into pandoc-readable LaTeX before conversion:

  * \\author[n]{Name}                ->  Name^n   (marker kept as superscript)
  * \\cortext[..]{text}              ->  a plain paragraph, emitted inline
  * \\affiliation[..]{organization={..},city={..},...}
                                   ->  a formatted address line
  * \\citep / \\cite                 ->  [n] numeric labels matching elsarticle-num
  * \\ref{..}                        ->  resolved to the literal number/label

The numeric labels come from the .aux file of the compiled PDF, so the .docx
references match the PDF exactly rather than being renumbered by pandoc.
"""
import os
import re
import subprocess
import sys

BASE = os.environ.get(
    'SLEEP_PAPER_DIR',
    r'd:\THWork\Sleep-algorithms\paper\SleepMedicine')
PANDOC = r'C:\ProgramData\anaconda3\Scripts\pandoc.exe'


def read(path):
    with open(path, encoding='utf-8') as f:
        return f.read()


def parse_aux_numbering(tex_name):
    """Return (citation_labels, ref_numbers) taken from the compiled .aux."""
    aux = os.path.join(BASE, tex_name + '.aux')
    if not os.path.exists(aux):
        return {}, {}
    a = read(aux)
    cites = dict(re.findall(r'\\citation\{([^}]*)\}', a) and [] or [])
    # \citation{key} lines carry no number; the ordered list of bibitem
    # entries in .bbl gives the label order used by elsarticle-num.
    bbl = os.path.join(BASE, tex_name + '.bbl')
    order = []
    if os.path.exists(bbl):
        order = re.findall(r'\\bibitem\{([^}]*)\}', read(bbl))
    cite_map = {k: i + 1 for i, k in enumerate(order)}
    refs = {}
    for lab, num in re.findall(r'\\newlabel\{([^}]*)\}\{\{([^}]*)\}', a):
        refs[lab] = num
    return cite_map, refs


def flatten_brace_arg(s, i):
    """Read a balanced {...} group starting at s[i] == '{'. Return (content, j)."""
    assert s[i] == '{'
    depth = 0
    j = i
    while j < len(s):
        if s[j] == '{':
            depth += 1
        elif s[j] == '}':
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    return s[i + 1:], len(s)


def convert_frontmatter(t):
    """Remove the elsarticle front matter and return (body, title_block, kw).

    pandoc places \\begin{abstract} content before anything that follows
    \\begin{document}, so the title block is re-inserted by the caller *after*
    the abstract -- matching the printed journal layout where the title page
    precedes the abstract.

    Superscripts use the Unicode superscript digits rather than a LaTeX macro:
    pandoc's docx writer does not render \\textsuperscript inside math.
    """
    m = re.search(r'\\begin\{frontmatter\}', t)
    if not m:
        return t, '', ''
    start = m.end()

    title_m = re.search(r'\\title\{', t[start:])
    title = ''
    if title_m:
        title, _ = flatten_brace_arg(t, start + title_m.end() - 1)
        title = re.sub(r'\s+', ' ', title).strip()

    SUP = str.maketrans('0123456789', '\u2070\u00b9\u00b2\u00b3\u2074'
                                    '\u2075\u2076\u2077\u2078\u2079')

    def sup(n):
        return n.translate(SUP)

    cortexts = {}
    for cm in re.finditer(r'\\cortext\[([^\]]*)\]\{(.*?)\}\s*\n', t, re.S):
        cortexts[cm.group(1)] = re.sub(r'\s+', ' ', cm.group(2)).strip()

    authors = []
    for am in re.finditer(r'\\author\[([^\]]*)\]\{', t):
        aff = am.group(1).strip()
        name, _ = flatten_brace_arg(t, am.end() - 1)
        is_corr = 'corresponding_author' in name
        name = name.replace('\\corref{corresponding_author}', '')
        name = re.sub(r'\s+', ' ', name).strip()
        marker = sup(aff) if aff else ''
        star = '\u2217' if is_corr else ''
        authors.append(f'{name}{marker}{star}')

    affs = []
    for fm in re.finditer(r'\\affiliation\[([^\]]*)\]\{', t):
        key = fm.group(1).strip()
        body, _ = flatten_brace_arg(t, fm.end() - 1)
        fields = dict(re.findall(r'(\w+)\s*=\s*\{(.*?)\}\s*(?:,|$)', body, re.S))
        fields = {k: re.sub(r'\s+', ' ', v).strip() for k, v in fields.items()}
        order = ['organization', 'department', 'state', 'city', 'postcode',
                 'country']
        parts = [fields[k] for k in order if fields.get(k)]
        if parts:
            affs.append(sup(key) + ' ' + ', '.join(parts) + '.')

    # pandoc has no reader for elsarticle's ``keyword`` environment: it drops
    # the environment and turns ``\sep`` into nothing, leaving a comma-spliced
    # run-on. Extract the terms here and emit them as one labelled line.
    kw_m = re.search(r'\\begin\{keyword\}(.*?)\\end\{keyword\}', t[start:], re.S)
    keywords = []
    if kw_m:
        keywords = [re.sub(r'\s+', ' ', k).strip()
                    for k in re.split(r'\\sep', kw_m.group(1))]
        keywords = [k for k in keywords if k]

    lines = []
    if title:
        lines.append('\\textbf{' + title + '}')
    if authors:
        lines.append('\\textbf{' + ', '.join(authors) + '}')
    lines.extend(affs)
    for _, txt in cortexts.items():
        lines.append('\\textbf{' + txt + '}')
    if keywords:
        kw = '\\textbf{Keywords:} ' + '; '.join(keywords)
    else:
        kw = ''
    block = '\n\n'.join(lines) + '\n\n'

    end = t.find('\\begin{abstract}')
    body = t[:start] + '\n' + t[end:]
    # the environment sits after \end{abstract}, so it survives the cut above;
    # drop it to avoid a duplicate comma-spliced run-on next to the kw line.
    body = re.sub(r'\\begin\{keyword\}.*?\\end\{keyword\}', '', body, flags=re.S)
    return body, block, kw


def resolve_refs(t, refs):
    r"""\ref{lab} -> literal number from the compiled .aux (label -> number)."""
    def repl(m):
        return refs.get(m.group(1), m.group(1))
    return re.sub(r'\\(?:ref|eqref)\{([^}]*)\}', repl, t)


def unwrap_resizebox(t):
    r"""Remove ``\resizebox{w}{h}{ ... }`` wrappers, keeping the inner content.

    The third brace group contains the tabular; the two size arguments and the
    matching closing brace are dropped. A trailing "%" after \resizebox (the
    common ``{%`` idiom) is removed as well.
    """
    out = []
    i = 0
    while True:
        m = re.search(r'\\resizebox\s*\{', t[i:])
        if not m:
            out.append(t[i:])
            break
        start = i + m.start()
        out.append(t[i:start])
        k = start + len(r'\resizebox')
        # skip the two size argument groups
        for _ in range(2):
            k = t.index('{', k)
            _, k = flatten_brace_arg(t, k)
        # content group
        if t[k] != '{':
            out.append(t[start:])
            break
        inner, end = flatten_brace_arg(t, k)
        out.append(inner.lstrip('%\n '))
        i = end
    return ''.join(out)


def find_env_blocks(s, env):
    """Yield (begin, end, inner) spans of every balanced \\begin{env}...\\end{env}."""
    begin = r'\begin{' + env + '}'
    end = r'\end{' + env + '}'
    i, n = 0, len(s)
    out = []
    while True:
        b = s.find(begin, i)
        if b < 0:
            break
        depth, j = 1, b + len(begin)
        while j < n and depth:
            nb = s.find(begin, j)
            ne = s.find(end, j)
            if ne < 0:
                break
            if 0 <= nb < ne:
                depth += 1
                j = nb + len(begin)
            else:
                depth -= 1
                j = ne + len(end)
        out.append((b, j, s[b + len(begin):j - len(end)]))
        i = j
    return out


def split_multitabular_floats(t):
    """Give each tabular after the first inside a table float its own float.

    pandoc's LaTeX reader attaches the float's \\caption to *every* tabular it
    finds inside one table environment, so a multi-panel table (Tables 1, 3, 4
    and Table S3) ships in the .docx with the full caption repeated before
    every panel. Wrapping each later tabular in its own captionless float keeps
    a single caption (an empty \\caption is required: pandoc only turns a
    tabular into a Word table when it lives inside a float carrying a caption).
    """
    pieces = []
    cursor = 0
    for b, e, inner in find_env_blocks(t, 'table'):
        pieces.append(t[cursor:b])
        tab_blocks = find_env_blocks(inner, 'tabular')
        if len(tab_blocks) <= 1:
            pieces.append(t[b:e])
        else:
            first_b = tab_blocks[0][0]
            lead = inner[:first_b]  # keeps the original [placement] option
            # first tabular stays in the original float
            pieces.append('\\begin{table}' + lead)
            prev_end = 0
            for k, (tb, te, _) in enumerate(tab_blocks):
                if k == 0:
                    pieces.append(inner[tb:te])
                    prev_end = te
                    continue
                gap = inner[prev_end:tb]
                pieces.append('\\end{table}\n\n'
                              '\\begin{table}\n\\caption{\\phantom{x}}\n')
                # drop pure spacing glue (\smallskip, \vspace, \par, whitespace)
                gap = re.sub(r'\\(?:smallskip|medskip|bigskip|par\b|vspace\s*\{[^}]*\})',
                             '', gap).strip()
                if gap:
                    pieces.append(gap + '\n')
                pieces.append(inner[tb:te])
                prev_end = te
            pieces.append('\n\\end{table}')
        cursor = e
    pieces.append(t[cursor:])
    out = ''.join(pieces)
    # A tabular outside any table float (e.g. the software-versions list in a
    # center environment) is not parsed as a Word table either; wrap the whole
    # environment in a captionless float so it survives conversion.
    def wrap_loose(m):
        block = m.group(0)
        if '\\begin{tabular}' not in block:
            return block
        return ('\n\\begin{table}\n\\caption{\\phantom{x}}\n'
                + block + '\n\\end{table}\n')

    out = re.sub(r'\\begin\{(center|quote|quotation)\}.*?\\end\{\1\}',
                 wrap_loose, out, flags=re.S)
    return out


def number_floats(t, table_prefix='Table', figure_prefix='Figure'):
    """Prefix every float caption with its type and running number.

    pandoc keeps the \\caption text but drops the LaTeX-generated "Table 1"/
    "Figure 1" label, so the Word file would otherwise show captions and
    in-text "Table 1" references that never appear next to a numbered table.
    """
    counters = {'table': 0, 'figure': 0}

    def repl_env(m):
        kind, opt, body = m.group(1), m.group(2), m.group(3)
        cm = re.search(r'\\caption\{', body)
        # placeholder floats carrying the later panels of a split multi-panel
        # table (\\caption{\\phantom{x}}) are not numbered and get no label
        if cm and re.match(r'\\caption\{\s*\\phantom\{[^}]*\}\s*\}',
                           body[cm.start():]):
            return m.group(0)
        counters[kind] += 1
        prefix = {'table': table_prefix, 'figure': figure_prefix}[kind]
        # "Table S" is a stem prefix for supplementary numbering (S1, S2);
        # otherwise the running number follows a space (Table 1).
        label = f'{prefix}{counters[kind]}. ' if prefix.endswith('S') \
            else f'{prefix} {counters[kind]}. '
        body = re.sub(r'\\caption\{', r'\\caption{' + label, body, count=1)
        return f'\\begin{{{kind}}}{opt}{body}\\end{{{kind}}}'

    pat = re.compile(
        r'\\begin\{(table|figure)\}(\[[^\]]*\])?(.*?)\\end\{\1\}', re.S)
    return pat.sub(repl_env, t)


def convert_citations(t, cite_map):
    def repl(m):
        cmd, keys = m.group(1), m.group(2)
        parts = [k.strip() for k in keys.split(',')]
        nums = [cite_map.get(p) for p in parts]
        if any(n is None for n in nums):
            return '[' + ', '.join(str(n) for n in nums if n) + ']'
        return '[' + ', '.join(str(n) for n in nums) + ']'
    return re.sub(r'\\(citep|citet|cite)\*?\{([^}]*)\}', repl, t)


def main():
    targets = [('main', 'main.docx'), ('supplementary', 'supplementary.docx')]
    for stem, out in targets:
        tex_path = os.path.join(BASE, stem + '.tex')
        t = read(tex_path)
        cite_map, refs = parse_aux_numbering(stem)
        t, fm, kw = convert_frontmatter(t)
        # \citep/\cite are deliberately NOT pre-resolved here: pandoc's
        # citeproc handles them and emits both the in-text label and the
        # reference list. Pre-substituting [n] would leave citeproc with no
        # citations to collect, and the .docx would ship without references.
        use_citeproc = os.path.exists(
            os.path.join(BASE, 'references.bib'))
        if fm:
            # pandoc promotes \begin{abstract} to the very top of the output, so
            # a title block inserted into the body would always land after it.
            # Instead the abstract is unwrapped into ordinary paragraphs and the
            # title block is prepended, giving the journal's own reading order:
            # title page, then abstract, then the body.
            m0 = re.search(r'\\begin\{abstract\}', t)
            m1 = re.search(r'\\end\{abstract\}', t)
            if m0 and m1 and m0.start() < m1.start():
                inner = t[m0.end():m1.start()]
                # keep the structured headings as bold lines
                inner = re.sub(r'\\paragraph\{([^}]*)\}',
                               lambda mm: '\n\n\\textbf{' + mm.group(1) + '}\n\n',
                               inner)
                # Keywords follow the abstract in the Elsevier layout, so they
                # cannot live in the title block that is prepended above it.
                if kw:
                    inner = inner.rstrip() + '\n\n' + kw + '\n\n'
                t = t[:m0.start()] + inner + t[m1.end():]
            elif kw:
                fm = fm + kw + '\n\n'
            i = t.find('\\begin{document}')
            j = i + len('\\begin{document}')
            t = t[:j] + '\n\n' + fm + t[j:]
        # \resizebox{\textwidth}{!}{ <tabular> } is a graphicx scaling wrapper
        # that pandoc's LaTeX reader cannot parse: the whole float (caption
        # included) is silently dropped. Unwrap it, keeping the inner table.
        t = unwrap_resizebox(t)
        # pandoc repeats a table float's caption before every tabular inside
        # it, so multi-panel tables must be split into separate floats first.
        t = split_multitabular_floats(t)
        # pandoc cannot embed PDF vector graphics in .docx and silently drops
        # them. The figures are pre-rendered as 300-DPI PNGs (see code/) and
        # the includegraphics paths are repointed to those.
        t = re.sub(r'(\\includegraphics(?:\[[^\]]*\])?\{[^}]*)\.pdf\}',
                   r'\1.png}', t)
        # Outside the abstract, \paragraph is used only for the three dataset
        # names; pandoc promotes them to level-4 headings (getting odd
        # 3.1.0.x numbers), so render them as bold paragraphs instead.
        t = re.sub(r'\\paragraph\{([^}]*)\}',
                   r'\n\n\\textbf{\1}\n\n', t)
        # Resolve every cross-reference to the number the compiled PDF uses
        # (sections 4.7, tables S1, ...); pandoc's own ref links cannot number
        # floats once the LaTeX counters are gone.
        t = resolve_refs(t, refs)
        # pandoc strips the "Table N"/"Figure N" caption label; re-add it.
        # Supplementary tables are numbered S1-S5 in the PDF.
        tp = 'Table S' if stem == 'supplementary' else 'Table'
        t = number_floats(t, table_prefix=tp)
        # \bibliography{references} is expanded by pandoc's citeproc only when
        # the .bib file is passed explicitly; citeproc also omits the
        # "References" heading, so one is inserted just before \end{document}
        # (the reference list is always appended at the very end).
        if '\\bibliography{references}' in t:
            t = t.replace('\\bibliography{references}', '', 1)
            t = t.replace('\\end{document}',
                          '\\section*{References}\n\n\\end{document}', 1)
        tmp = os.path.join(BASE, '_conv_' + stem + '.tex')
        with open(tmp, 'w', encoding='utf-8') as f:
            f.write(t)
        cmd = [PANDOC, tmp, '-f', 'latex', '-t', 'docx',
               '--number-sections', '--resource-path', BASE,
               '-o', os.path.join(BASE, out)]
        bib = os.path.join(BASE, 'references.bib')
        if os.path.exists(bib):
            cmd += ['--bibliography', bib, '--citeproc',
                    '--csl', os.path.join(BASE, 'elsevier-with-titles.csl')]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if os.environ.get('KEEP_TMP'):
            print('kept', tmp)
        else:
            os.remove(tmp)
        status = 'OK' if r.returncode == 0 else 'FAIL'
        print(f'{stem} -> {out}: {status}')
        if r.returncode != 0:
            print(r.stderr[:1500])


if __name__ == '__main__':
    main()