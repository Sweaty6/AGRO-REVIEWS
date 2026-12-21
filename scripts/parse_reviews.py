#!/usr/bin/env python3
"""Сбор доступных текстовых отзывов Яндекс Карт в CSV."""
import argparse
import csv
import logging
import re
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit, unquote

FIELDS = ['university', 'source', 'url', 'rating', 'date', 'text', 'author']
CARD = '.business-review-view'
NAMES = {'1071076336': 'Донской ГАУ', '1170732233': 'Казанский ГАУ',
         '1201799192': 'Кубанский ГАУ', '1200981853': 'Омский ГАУ',
         '106941561960': 'РГАУ-МСХА'}
MONTHS = dict(zip('января февраля марта апреля мая июня июля августа сентября октября ноября декабря'.split(), range(1, 13)))
LOG = logging.getLogger('reviews')

class Blocked(Exception):
    pass

def clean(s):
    return ' '.join((s or '').split())

def check_url(url):
    p = urlsplit(url)
    if p.scheme not in ('http', 'https') or p.hostname not in ('yandex.ru', 'www.yandex.ru', 'yandex.com', 'www.yandex.com', 'yandex.kz', 'www.yandex.kz', 'yandex.by', 'yandex.com.tr', 'yandex.uz', 'yandex.az', 'yandex.ge', 'yandex.am', 'yandex.eu', 'yandex.maps', 'ya.ru') or p.username or p.password:
        raise ValueError('Ожидается ссылка на Яндекс Карты')
    return p

def org_id(url):
    m = re.search(r'/org/(?:[^/]+/)?(\d+)(?:/|$)', urlsplit(url).path)
    return m.group(1) if m else ''

def reviews_url(url):
    p = check_url(url)
    m = re.search(r'(/maps/(?:[^/]+/)*?org/(?:[^/]+/)?\d+)(?:/|$)', p.path)
    if m:
        return urlunsplit((p.scheme, p.netloc, m.group(1) + '/reviews/', '', ''))
    return url

def read_links(path):
    for no, raw in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        raw = raw.strip()
        if not raw or raw.startswith('#'):
            continue
        label, sep, url = raw.partition('|')
        if not sep:
            url, label = label, ''
        try:
            yield no, label.strip(), reviews_url(url.strip())
        except ValueError as exc:
            LOG.error('Строка %s: %s (%s)', no, exc, raw)
            yield no, '', None

def normalize_date(raw, today=None):
    today = today or date.today()
    s = clean(raw).lower().replace('ё', 'е')
    if not s:
        return ''
    try:
        return date.fromisoformat(s[:10]).isoformat()
    except ValueError:
        pass
    if s in ('сегодня', 'вчера', 'позавчера'):
        return (today - timedelta(days=('сегодня', 'вчера', 'позавчера').index(s))).isoformat()
    m = re.fullmatch(r'(\d{1,2})[./](\d{1,2})[./](\d{4})', s)
    if m:
        try:
            return date(int(m[3]), int(m[2]), int(m[1])).isoformat()
        except ValueError:
            return ''
    m = re.fullmatch(r'(\d{1,2})\s+([а-я]+)(?:\s+(\d{4})(?:\s*г\.?)?)?', s)
    if m and m[2] in MONTHS:
        try:
            d = date(int(m[3] or today.year), MONTHS[m[2]], int(m[1]))
            if not m[3] and d > today:
                d = d.replace(year=d.year - 1)
            return d.isoformat()
        except ValueError:
            return ''
    # Не угадываем дату по приблизительным формулировкам вроде «месяц назад».
    return ''

def normalize_rating(raw):
    try:
        n = float(str(raw).strip().replace(',', '.'))
        if 1 <= n <= 5 and n.is_integer():
            return f'{n:.1f}'
    except (ValueError, TypeError):
        pass
    return ''

# Извлечение только из DOM каждой карточки, а не общего рейтинга организации.
EXTRACT_JS = r'''cards => cards.map(c => {
    const first = (sels, root=c) => { for (const s of sels) { const e=root.querySelector(s); if(e) return e; } return null; };
    const txt = e => e ? (e.innerText || e.textContent || '').trim() : '';
    const val = e => e ? (e.getAttribute('content') || e.getAttribute('datetime') || txt(e)) : '';
    const body = first(['.business-review-view__body-text','[itemprop="reviewBody"]']);
    const a = first(['.business-review-view__author-name','[itemprop="author"] [itemprop="name"]','.business-review-view__author','[itemprop="author"]']);
    const d = first(['[itemprop="datePublished"]','.business-review-view__date time','.business-review-view__date','time']);
    const stars = first(['.business-review-view__rating','.business-rating-badge-view__stars','[itemprop="reviewRating"]']);
    let rating = val(first(['[itemprop="ratingValue"]']));
    if (!rating && stars) {
        for (const e of [stars,...stars.querySelectorAll('[aria-label],[title]')]) {
            const label = (e.getAttribute('aria-label') || e.getAttribute('title') || '').trim();
            const m = label.match(/(?:оценка\s*:?\s*)?([1-5])(?:[.,]0)?\s*(?:из\s*5|\/\s*5|зв[её]зд\w*|stars?)/i);
            if(m) {rating=m[1];break;}
        }
        if(!rating) {
            const full = stars.querySelectorAll('.business-rating-badge-view__star._full, .business-rating-badge-view__star._filled, [class*="star"][class*="_full"], [class*="star"][class*="_filled"]');
            if(full.length >= 1 && full.length <= 5) rating=String(full.length);
        }
    }
    return {text:txt(body),author:val(a),date:val(d),rating,
        id:c.getAttribute('data-review-id') || c.getAttribute('data-id') || ''};
})'''

# Прокручиваем ближайший прокручиваемый контейнер последней карточки.
SCROLL_JS = '''el => { let p=el.parentElement; while(p){ const s=getComputedStyle(p); if(/auto|scroll|overlay/.test(s.overflowY) && p.scrollHeight>p.clientHeight+10){p.scrollTop=p.scrollHeight; return true;} p=p.parentElement;} el.scrollIntoView({block:'end'}); return false; }'''

def check_block(page, response=None):
    if response and response.status in (403, 429):
        raise Blocked(f'HTTP {response.status}')
    if re.search(r'captcha|showcaptcha|checkcaptcha', page.url, re.I):
        raise Blocked('CAPTCHA')
    if page.locator('form[action*="captcha"], input[name="rep"], iframe[src*="smartcaptcha"]').count():
        raise Blocked('CAPTCHA')
    title = page.title().lower()
    if any(x in title for x in ('captcha', 'проверка браузера', 'вы не робот', 'подтвердите, что вы человек', 'ой!')):
        raise Blocked(title)

def resolve_name(page, label, url):
    if label:
        return label
    if org_id(url) in NAMES:
        return NAMES[org_id(url)]
    for sel in ('.orgpage-header-view__header', 'h1', '[itemprop="name"]'):
        loc = page.locator(sel).first
        if loc.count():
            name = clean(loc.inner_text(timeout=3000))
            if name:
                return name
    title = re.split(r'\s+[—–|]\s+', page.title())[0].strip()
    return title if title and 'яндекс карты' not in title.lower() else ''

def open_reviews(page, url):
    response = page.goto(url, wait_until='domcontentloaded', timeout=45000)
    check_block(page, response)
    if response and response.status >= 400:
        raise RuntimeError(f'HTTP {response.status}')
    target = reviews_url(page.url)
    if target != page.url and '/reviews/' in urlsplit(target).path and '/reviews/' not in urlsplit(page.url).path:
        response = page.goto(target, wait_until='domcontentloaded', timeout=45000)
        check_block(page, response)
    # Для ссылок без /reviews/ открываем вкладку, если она доступна.
    if '/reviews' not in urlsplit(page.url).path:
        tab = page.locator('a[href*="/reviews"]').first
        if tab.count() and tab.is_visible():
            tab.click(timeout=5000)
        else:
            tab = page.get_by_text(re.compile(r'^Отзывы(?:\s+\d[\d\s]*)?$')).first
            if tab.count() and tab.is_visible():
                tab.click(timeout=5000)
    check_block(page)
    return reviews_url(page.url)

def collect(page, url, label, emit, pause=2.5, max_scrolls=500, limit=0):
    from playwright.sync_api import TimeoutError as PWTimeout
    final_url = open_reviews(page, url)
    cards = page.locator(CARD)
    try:
        cards.first.wait_for(state='attached', timeout=18000)
    except PWTimeout:
        check_block(page)
        body = page.locator('body').inner_text(timeout=5000)
        if re.search(r'нет отзывов|пока нет отзывов|будьте первым, кто оставит отзыв', body, re.I):
            return 0, 'нет отзывов'
        raise RuntimeError('Карточки отзывов не найдены: возможно, изменилась вёрстка или страница не загрузилась')
    name = resolve_name(page, label, final_url)
    if not name:
        LOG.warning('Название организации не найдено: %s', final_url)
    seen = set()
    stagnant = 0
    for step in range(max_scrolls + 1):
        check_block(page)
        # Раскрываем только текст отзыва, исключая кнопки ответов организации.
        buttons = cards.locator('.business-review-view__expand, .business-review-view__body-text [role="button"], .business-review-view__body-text button, .business-review-view__body .spoiler-view__button')
        for i in range(buttons.count()):
            try:
                btn = buttons.nth(i)
                if btn.is_visible() and re.search(r'ещ[её]|полностью|далее|развернуть|читать', btn.inner_text(timeout=1000), re.I):
                    btn.click(timeout=1500)
            except PWTimeout:
                continue
        # Дополнительная кнопка раскрытия в некоторых версиях вёрстки.
        for btn in cards.get_by_text(re.compile(r'^(?:Читать полностью|Читать далее|Показать полностью|Ещё|Еще)$')).all():
            try:
                if btn.is_visible() and not btn.evaluate("e => !!e.closest('[class*=reply], [class*=answer]')"):
                    btn.click(timeout=1500)
            except PWTimeout:
                continue
        old_count = len(seen)
        for item in cards.evaluate_all(EXTRACT_JS):
            text = (item['text'] or '').strip()
            if not text:
                continue  # Только отзывы с текстом, не оценки без комментария.
            author = clean(item['author'])
            rating = normalize_rating(item['rating'])
            dt = normalize_date(item['date'])
            key = ('id', item['id']) if item['id'] else ('content', author, clean(item['date']), rating, text)
            if key in seen:
                continue
            seen.add(key)
            emit(dict(zip(FIELDS, (name, 'yandex_maps', final_url, rating, dt, text, author))))
            if limit and len(seen) >= limit:
                return len(seen), 'достигнут заданный лимит'
        LOG.info('%s: собрано %d отзывов', name, len(seen))
        stagnant = stagnant + 1 if len(seen) == old_count else 0
        if stagnant >= 5:
            return len(seen), 'новые текстовые отзывы не подгружаются; полнота не гарантируется'
        if step == max_scrolls:
            break
        if cards.count():
            cards.last.evaluate(SCROLL_JS)
        more = page.get_by_text(re.compile(r'^(?:Показать ещё отзывы|Показать еще отзывы|Ещё отзывы|Еще отзывы|Загрузить ещё)$')).first
        if more.count() and more.is_visible():
            try:
                more.click(timeout=2500)
            except PWTimeout:
                pass
        page.wait_for_timeout(int(pause * 1000))
    return len(seen), 'достигнут предел прокруток; возможна неполная выгрузка'

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('links', nargs='?', default='links.txt', type=Path, help='TXT: одна ссылка или название | ссылка на строку')
    parser.add_argument('-o', '--output', default=Path('yandex_reviews.csv'), type=Path)
    parser.add_argument('--pause', type=float, default=2.5, help='Пауза между прокрутками (минимум 2 сек.)')
    parser.add_argument('--max-scrolls', type=int, default=500)
    parser.add_argument('--limit', type=int, default=0, help='Максимум отзывов на организацию; 0 = без лимита')
    parser.add_argument('--headless', action='store_true', help='Запуск без окна браузера')
    args = parser.parse_args()
    if not args.links.is_file():
        parser.error(f'Файл не найден: {args.links}')
    if args.pause < 2 or args.max_scrolls < 1 or args.limit < 0:
        parser.error('Пауза >= 2, число прокруток >= 1, лимит >= 0')
    if args.links.resolve() == args.output.resolve():
        parser.error('Входной и выходной файлы должны различаться')
    if args.output.exists():
        parser.error(f'Файл уже существует: {args.output}. Укажи другое имя через -o или перемести старый файл.')
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        parser.error('Установи Playwright: python -m pip install playwright')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    log_path = args.output.with_suffix('.log')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', handlers=[logging.StreamHandler(), logging.FileHandler(log_path, encoding='utf-8')])
    entries = list(read_links(args.links))
    if not entries:
        LOG.error('В файле нет ссылок')
        return 1
    total, errors = 0, 0
    visited = set()
    # Запись сразу после каждого отзыва: частичный результат сохраняется при сбое.
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=args.headless)
            context = browser.new_context(locale='ru-RU', viewport={'width': 1440, 'height': 1000})
            with args.output.open('x', encoding='utf-8-sig', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=FIELDS)
                writer.writeheader(); f.flush()
                for no, label, url in entries:
                    if not url:
                        errors += 1; continue
                    k = org_id(url) or url
                    if k in visited:
                        continue
                    visited.add(k)
                    page = context.new_page()
                    LOG.info('Строка %d: %s', no, url)
                    def emit(row):
                        nonlocal total
                        writer.writerow(row); f.flush(); total += 1
                    try:
                        count, status = collect(page, url, label, emit, args.pause, args.max_scrolls, args.limit)
                        LOG.info('Итог: %d; %s', count, status)
                        if not count and status != 'нет отзывов':
                            errors += 1
                    except Blocked as exc:
                        errors += 1
                        LOG.error('Доступ ограничен (%s). Сбор остановлен, обход проверки не выполняется.', exc)
                        break
                    except Exception as exc:
                        errors += 1
                        LOG.error('Ошибка строки %s: %s', no, exc)
                    finally:
                        page.close()
                    if no != entries[-1][0]:
                        import time
                        time.sleep(max(3, args.pause))
            browser.close()
    except KeyboardInterrupt:
        LOG.warning('Сбор прерван пользователем. Уже записанные строки сохранены.')
        errors += 1
    except Exception as exc:
        LOG.error('Ошибка запуска/записи: %s. Проверь установку Chromium: python -m playwright install chromium', exc)
        return 1
    LOG.info('Всего записано: %d. Ошибок: %d. CSV: %s', total, errors, args.output.resolve())
    return 1 if errors else 0

if __name__ == '__main__':
    sys.exit(main())
