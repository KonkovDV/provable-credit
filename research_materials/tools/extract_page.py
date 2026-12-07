import re, json, html, sys, os
def clean(x):
    x = re.sub(r'<br\s*/?>', ' ', x)
    x = re.sub(r'</(p|li|h\d|div)>', '\n', x)
    x = re.sub(r'<li[^>]*>', '• ', x)
    x = re.sub(r'<[^>]+>', '', x)
    x = html.unescape(x).replace('\xa0', ' ')
    return '\n'.join(l.strip() for l in x.split('\n') if l.strip())
def walk(o, out):
    if isinstance(o, dict):
        for k, v in o.items():
            if k in ('analytics', 'meta', 'render', 'style', 'background', 'image', 'images', 'icon', 'seo'):
                continue
            if k == 'text' and isinstance(v, str):
                out.append(clean(v))
            elif k in ('url',) and isinstance(v, str) and v.startswith(('/', 'http')):
                out.append(f'[link: {v}]')
            else:
                walk(v, out)
    elif isinstance(o, list):
        for v in o:
            walk(v, out)
src, dst = sys.argv[1], sys.argv[2]
s = open(src, encoding='utf-8').read()
m = re.search(r'<script[^>]*id="__TRAMVAI_STATE__"[^>]*>([\s\S]*?)</script>', s)
data = json.loads(m.group(1))
route = data['stores']['router']['currentRoute']
out = []
walk(route.get('config', {}).get('content', {}), out)
res, prev = [], None
for o in out:
    if o and o != prev:
        res.append(o)
    prev = o
t = re.search(r'<title[^>]*>(.*?)</title>', s)
open(dst, 'w', encoding='utf-8').write((html.unescape(t.group(1)) if t else '') + '\n' + '\n'.join(res))
print(os.path.basename(dst), len('\n'.join(res)))
