import re, html, sys, json
s = open(sys.argv[1], encoding='utf-8', errors='ignore').read()
# Try to locate article body
m = re.search(r'<article[\s\S]*?</article>', s)
body = m.group(0) if m else s
body = re.sub(r'<(script|style|noscript|svg)[\s\S]*?</\1>', ' ', body)
body = re.sub(r'<br\s*/?>', '\n', body)
body = re.sub(r'</(p|li|h\d|div|tr|blockquote)>', '\n', body)
body = re.sub(r'<li[^>]*>', '• ', body)
body = re.sub(r'<[^>]+>', '', body)
body = html.unescape(body).replace('\xa0', ' ').replace('⁠','').replace('­','')
lines = [l.strip() for l in body.split('\n')]
out, prev = [], None
for l in lines:
    if l and l != prev: out.append(l)
    prev = l
print('\n'.join(out))
