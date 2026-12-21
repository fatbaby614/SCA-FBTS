"""One-off: unify the manuscript to American English (Elsevier requires one
variant throughout). Operates on the exact tokens listed below only, so
technical terms such as 'centre' inside 'multi-centre' are handled explicitly
rather than by a blind regex."""
import re

P = r'd:\THWork\Sleep-algorithms\paper\SleepMedicine\main.tex'
t = open(P, encoding='utf-8').read()
orig = t

# (pattern, replacement) -- case-sensitive first, then a lowercase pass.
PAIRS = [
    (r'\bstandardisation\b', 'standardization'),
    (r'\boptimiser\b', 'optimizer'),
    (r'\boptimiser\b', 'optimizer'),
    (r'\bGeneralisation\b', 'Generalization'),
    (r'\bgeneralisation\b', 'generalization'),
    (r'\bbehaviour\b', 'behavior'),
    (r'\bmulti-centre\b', 'multi-center'),
    (r'\bcentres\b', 'centers'),
    (r'\bcentred\b', 'centered'),
    (r'\bapnoea\b', 'apnea'),
    (r'\bfavourable\b', 'favorable'),
    (r'\bcharacterise\b', 'characterize'),
    (r'\bcharacterised\b', 'characterized'),
    (r'\bcharacterises\b', 'characterizes'),
    (r'\bcharacterising\b', 'characterizing'),
    (r'\banalysed\b', 'analyzed'),
    (r'\bnormalisation\b', 'normalization'),
    (r'\brecognised\b', 'recognized'),
    (r'\butilisation\b', 'utilization'),
    (r'\blabelled\b', 'labeled'),
    (r'\bmodelled\b', 'modeled'),
    (r'\bsignalling\b', 'signaling'),
]

for pat, rep in PAIRS:
    t = re.sub(pat, rep, t)

open(P, 'w', encoding='utf-8').write(t)

left = re.findall(
    r'characteris\w*|standardis\w*|apnoea|behaviour|generalisation|'
    r'analysed|centre\w*|favourable|normalis\w*|optimis\w*|recognis\w*|'
    r'utilis\w*', t, re.I)
print('changed:', orig != t)
print('remaining British forms:', sorted(set(left)) or 'NONE')