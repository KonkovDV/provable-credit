import sys, os, subprocess, re, json, collections
EXT = {'.py':'Python','.pyi':'Python','.ts':'TypeScript','.tsx':'TypeScript','.js':'JavaScript','.jsx':'JavaScript','.mjs':'JavaScript',
       '.cs':'C#','.rs':'Rust','.cpp':'C++','.cc':'C++','.hpp':'C++','.h':'C/C++ hdr','.c':'C','.go':'Go','.java':'Java','.kt':'Kotlin',
       '.cu':'CUDA','.sql':'SQL','.sh':'Shell','.html':'HTML','.css':'CSS','.scss':'CSS','.lean':'Lean','.v':'Coq','.ipynb':'Notebook',
       '.yml':'YAML','.yaml':'YAML','.toml':'TOML','.md':'Markdown','.tex':'TeX','.swift':'Swift','.scala':'Scala','.r':'R','.proto':'Proto',
       '.dockerfile':'Docker','.xaml':'XAML','.vue':'Vue','.svelte':'Svelte','.cmake':'CMake'}
SKIP_DIRS = ('node_modules/','vendor/','dist/','build/','.venv/','venv/','third_party/','__pycache__/','site-packages/','.next/','target/','bin/','obj/')
def run(args, cwd):
    env = dict(os.environ, GIT_NO_LAZY_FETCH='1')
    return subprocess.run(args, cwd=cwd, capture_output=True, text=True, env=env, errors='replace').stdout
res = {}
for path in sys.argv[1:]:
    name = os.path.basename(path.rstrip('/'))
    files = run(['git','ls-files'], path).split('\n')
    files = [f for f in files if f]
    loc = collections.Counter(); nfiles = collections.Counter()
    tests = 0; test_files=[]
    for f in files:
        if any(s in f for s in SKIP_DIRS): continue
        base = os.path.basename(f).lower()
        ext = os.path.splitext(base)[1]
        if base == 'dockerfile' or base.startswith('dockerfile'): ext = '.dockerfile'
        lang = EXT.get(ext)
        if not lang: continue
        fp = os.path.join(path, f)
        try:
            if os.path.getsize(fp) > 1_500_000: continue
            with open(fp, 'rb') as fh: n = fh.read().count(b'\n')
        except Exception: continue
        loc[lang] += n; nfiles[lang] += 1
        if re.search(r'(^|/)(tests?|__tests__|spec)/|(^|/)test_[^/]*\.py$|_test\.(py|go|rs|cpp)$|\.(test|spec)\.(ts|tsx|js)$|Tests?\.cs$', f):
            tests += 1
    log = run(['git','log','--all','--format=%H|%an|%ae|%aI|%s'], path).strip().split('\n')
    log = [l for l in log if l]
    authors = collections.Counter(l.split('|')[1] for l in log)
    dates = sorted(l.split('|')[3][:10] for l in log)
    bodies = run(['git','log','--all','--format=%B%x00'], path)
    coauth = collections.Counter(m.strip() for m in re.findall(r'Co-[Aa]uthored-[Bb]y:\s*([^<\n]+)', bodies))
    sess = len(re.findall(r'claude\.ai/code|Generated with \[Claude|codex|Copilot|cursor', bodies, re.I))
    ci = [f for f in files if f.startswith('.github/workflows/')]
    dock = [f for f in files if re.search(r'(^|/)(Dockerfile[^/]*|docker-compose[^/]*\.ya?ml|compose\.ya?ml)$', f)]
    lic = [f for f in files if re.match(r'(LICEN[CS]E|COPYING)', os.path.basename(f), re.I)]
    readme = next((f for f in files if os.path.basename(f).lower() in ('readme.md','readme.rst','readme')), None)
    rlen = os.path.getsize(os.path.join(path, readme)) if readme and os.path.exists(os.path.join(path, readme)) else 0
    tags = run(['git','tag'], path).split()
    branches = [b.strip() for b in run(['git','branch','-r'], path).split('\n') if b.strip() and '->' not in b]
    manifests = [f for f in files if os.path.basename(f) in ('pyproject.toml','requirements.txt','package.json','Cargo.toml','go.mod','CMakeLists.txt','package.xml','setup.py') or f.endswith('.csproj') or f.endswith('.sln')]
    res[name] = dict(files=len(files), loc=dict(loc.most_common()), tests=tests, commits=len(log), authors=dict(authors.most_common(5)),
        first=dates[0] if dates else None, last=dates[-1] if dates else None, coauthors=dict(coauth.most_common(5)), ai_markers=sess,
        ci=len(ci), docker=len(dock), license=bool(lic), readme_bytes=rlen, tags=len(tags), branches=len(branches), manifests=manifests[:12])
json.dump(res, open(os.environ.get('OUT','/dev/stdout'),'w'), ensure_ascii=False, indent=1)
for n,r in sorted(res.items(), key=lambda x: -sum(x[1]['loc'].get(k,0) for k in x[1]['loc'] if k not in ('Markdown','YAML','TOML','HTML','CSS','Notebook'))):
    code = {k:v for k,v in r['loc'].items() if k not in ('Markdown','YAML','TOML')}
    print(f"== {n}: files={r['files']} commits={r['commits']} {r['first']}..{r['last']} tests={r['tests']} ci={r['ci']} docker={r['docker']} lic={r['license']} readme={r['readme_bytes']} tags={r['tags']} br={r['branches']}")
    print(f"   code: {dict(list(code.items())[:8])}  md={r['loc'].get('Markdown',0)}")
    print(f"   authors: {r['authors']} coauth: {r['coauthors']} ai_markers={r['ai_markers']}")
    print(f"   manifests: {r['manifests']}")
