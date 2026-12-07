import sys, re
for path in sys.argv[1:]:
    lines = open(path, encoding='utf-8').read().split('\n')
    lines = [l for l in lines if not l.startswith('[link:')]
    name = path.split('/')[-1][:-4]
    # find title index (line after 'Личный кабинет' block)
    try:
        ti = next(i for i,l in enumerate(lines) if i>3 and l.startswith(('Оплачиваемая стажировка','Стажировка')) and i>5) - 1
    except StopIteration:
        ti = 0
    end = next((i for i,l in enumerate(lines) if l.startswith('Следите за нами')), len(lines))
    body = lines[ti:end]
    def grab(start_pat, stop_pats, maxn=25):
        for i,l in enumerate(body):
            if re.search(start_pat, l):
                out=[l]
                for m in body[i+1:i+1+maxn]:
                    if any(re.search(p, m) for p in stop_pats): break
                    out.append(m)
                return out
        return []
    print(f'################ {name}: {body[0] if body else ""}')
    print(' | '.join(body[1:2]))
    tasks = grab(r'^(Бизнес-задачи|Реальный опыт|Чем (вы )?будете|Задачи)', [r'^(Для начинающих|Старт карьеры|Мы ждем|Идеально)'], 14)
    print('  [ЗАДАЧИ] ' + ' / '.join(tasks[:14]))
    req = grab(r'^(Мы ждем|Идеально|Наш идеальный|Ждем|Требования|Кого мы ждем|Вам подойдет)', [r'^(Как подготовиться|Отзывы|Примеры проектов|Подготовиться|Как пройти)'], 22)
    print('  [ТРЕБОВАНИЯ] ' + ' / '.join(req))
    sel = grab(r'^Как пройти отбор', [r'^ZZZ'], 16)
    print('  [ОТБОР] ' + ' / '.join(sel))
    print()
