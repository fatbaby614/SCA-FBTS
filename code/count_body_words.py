"""Count main-text words in paper/SleepMedicine/main.tex.

Scope: from \section{Introduction} to the end of \section{Conclusion},
excluding the starred back-matter sections (CRediT, declarations, ...).
Floats (table/figure environments), display equations, and LaTeX commands
are stripped before counting.
"""
import re
import sys

path = sys.argv[1] if len(sys.argv) > 1 else r"d:\THWork\Sleep-algorithms\paper\SleepMedicine\main.tex"
text = open(path, encoding="utf-8").read()

# Locate Introduction start and Conclusion end.
start = text.index(r"\section{Introduction}")
# Conclusion section ends at first \section* after it.
cpos = text.index(r"\section{Conclusion}", start)
tail = text[cpos:]
m = re.search(r"\\section\*\{", tail)
end = cpos + m.start() if m else len(text)
body = text[start:end]

# Remove float environments (greedy across nested content is fine here).
body = re.sub(r"\\begin\{(table|figure)\*?\}.*?\\end\{\1\*?\}", " ", body, flags=re.S)
# Remove display math \[...\] and equation environments.
body = re.sub(r"\\\[.*?\\\]", " ", body, flags=re.S)
body = re.sub(r"\\begin\{equation\*?\}.*?\\end\{equation\*?\}", " ", body, flags=re.S)
body = re.sub(r"\\begin\{align\*?\}.*?\\end\{align\*?\}", " ", body, flags=re.S)
# Remove comments.
body = re.sub(r"(?m)%.*$", " ", body)
# Remove citation/ref commands entirely (keep nothing from braces).
body = re.sub(r"\\[a-zA-Z@]+\*?(\[[^\]]*\])?", " ", body)
# Drop braces and remaining TeX punctuation.
body = re.sub(r"[{}~]", " ", body)

tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-/]*", body)
print("body words:", len(tokens))

# Per-section breakdown for transparency.
sections = re.split(r"(\\section\{[^}]+\}|\\subsection\{[^}]+\})", text[start:end])
name = "(preamble)"
buf = ""
parts = []
for chunk in sections:
    if chunk.startswith("\\section") or chunk.startswith("\\subsection"):
        parts.append((name, buf))
        name = re.sub(r"\\(?:sub)?section\{([^}]+)\}", r"\1", chunk)
        buf = ""
    else:
        buf += chunk
parts.append((name, buf))

def count_w(t):
    t = re.sub(r"\\begin\{(table|figure)\*?\}.*?\\end\{\1\*?\}", " ", t, flags=re.S)
    t = re.sub(r"\\\[.*?\\\]", " ", t, flags=re.S)
    t = re.sub(r"\\begin\{equation\*?\}.*?\\end\{equation\*?\}", " ", t, flags=re.S)
    t = re.sub(r"(?m)%.*$", " ", t)
    t = re.sub(r"\\[a-zA-Z@]+\*?(\[[^\]]*\])?", " ", t)
    t = re.sub(r"[{}~]", " ", t)
    return len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-/]*", t))

for name, buf in parts:
    if buf.strip():
        print(f"{count_w(buf):5d}  {name}")
