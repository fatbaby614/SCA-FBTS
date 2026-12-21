import re

P = r'd:\THWork\Sleep-algorithms\paper\SleepMedicine\_dbg.tex'
t = open(P, encoding='utf-8').read()

# Walk char by char; report the line where a '$...$' span goes wrong.
lines = t.split('\n')
depth = 0
for n, ln in enumerate(lines, 1):
    s = ln.replace('\\\\', '')
    # ignore escaped \$
    s = s.replace('\\$', '')
    for ch in s:
        if ch == '$':
            depth ^= 1
    if depth == 1 and ln.strip().endswith(('$',)) is False and n > 1:
        pass

print('final depth (1 = unbalanced):', depth)
print()
print('=== lines containing an odd number of unescaped $ ===')
for n, ln in enumerate(lines, 1):
    s = ln.replace('\\$', '')
    c = s.count('$')
    if c % 2 == 1:
        print(f'  L{n}: {ln.strip()[:120]}')