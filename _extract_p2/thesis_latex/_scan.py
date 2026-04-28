import re, sys
log = open(sys.argv[1]).read()
stack = []; events = []
pat = re.compile(r'\(\.[^()\s]+|\)|Overfull \\hbox \(([\d.]+)pt too wide\) in paragraph at lines (\d+)(?:--\d+)?')
for m in pat.finditer(log):
    tok = m.group(0)
    if tok.startswith('('):
        stack.append(tok[1:])
    elif tok == ')':
        if stack: stack.pop()
    elif 'Overfull' in tok:
        pts = float(m.group(1)); line = m.group(2)
        if pts > 5.0:
            events.append((stack[-1] if stack else '?', line, pts))
print(f"Total overfulls > 5pt: {len(events)}")
for (f, l, p) in sorted(events, key=lambda x: -x[2])[:20]:
    print(f"  {f}: line {l} ({p:.1f}pt)")
