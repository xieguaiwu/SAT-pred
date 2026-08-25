#!/usr/bin/env python3
"""通用 SAT 扫描卷转录 worker（deepseek-v4-flash-vision-exp 主链）。

用法: python3 exam_worker.py <pdf_path> <book_name>
环境: SAT_OCR_BASE(默认 /opt/satpred/work), DEEPSEEK_KEY_FILE(默认 /opt/satpred/.key_deepseek)

输出: $SAT_OCR_BASE/raw_{book}.json —— {"{book}_{pdf_page}": {"book","pdf_page","text","model","count","expect"}}
断点续跑: 已有非空 text 的页自动跳过。增量保存，随时可杀。
"""
import base64, glob, json, os, re, subprocess, sys, time, urllib.request, urllib.error

PDF = sys.argv[1] if len(sys.argv) > 1 else ''
BOOK = sys.argv[2] if len(sys.argv) > 2 else (os.path.basename(PDF).replace('.pdf', '') if PDF else '')

BASE = os.environ.get('SAT_OCR_BASE', '/opt/satpred/work')
KEY_FILE = os.environ.get('DEEPSEEK_KEY_FILE', '/opt/satpred/.key_deepseek')
PAGES_DIR = os.path.join(BASE, 'pages')
OUT = os.path.join(BASE, f'raw_{BOOK}.json')
LOG = os.path.join(BASE, f'worker_{BOOK}.log')
MODEL = os.environ.get('DS_VISION_MODEL', 'deepseek-v4-flash-vision-exp')

PROMPT = """You are transcribing a scanned page from an SAT exam paper. Transcribe with 100% fidelity — do NOT summarize, skip, or rephrase anything.

Output EXACTLY this structure:

HEADER: <section title / header at top of page, verbatim>
PASSAGE: <all passage text verbatim. Preserve paragraph breaks. Mark underlined text as *[UL_START]*...*[UL_END]*. Mark blanks as [BLANK]. For notes-style questions ("While researching a topic..."), transcribe each note as its own line starting with "- ">
QUESTION1: <full question text verbatim>
OPTIONS1:
A) <verbatim>
B) <verbatim>
C) <verbatim>
D) <verbatim>
QUESTION2: ...
OPTIONS2: ...
FOOTER: <footer verbatim>
COUNT: <integer number of questions on this page>

Rules:
- If the page has more than one question, output QUESTION1..QUESTIONN / OPTIONS1..OPTIONSN blocks after the single shared PASSAGE.
- If a question has its own passage (not shared), put the passage immediately before that QUESTIONn block prefixed with "PASSAGEn: ".
- If there is no passage, output QUESTION directly after HEADER.
- Tables: pipe rows, e.g. | Month | Temp | then | October | 67 |. Transcribe ALL table cells exactly.
- If the page has no question (cover/TOC/blank), output exactly: NO_QUESTION
- Do not add any text outside this structure."""


def log(msg):
    with open(LOG, 'a') as f:
        f.write(f'[{time.strftime("%m-%d %H:%M:%S")}] {msg}\n')


def load_raw():
    if os.path.exists(OUT):
        try:
            return json.load(open(OUT))
        except Exception:
            pass
    return {}


def save_raw(raw):
    tmp = OUT + '.tmp'
    json.dump(raw, open(tmp, 'w'), ensure_ascii=False, indent=0)
    os.replace(tmp, OUT)


def render_pages():
    os.makedirs(PAGES_DIR, exist_ok=True)
    existing = set(glob.glob(os.path.join(PAGES_DIR, f'{BOOK}_-*.png')))
    if not existing:
        subprocess.run(['pdftoppm', '-png', '-r', '200', PDF,
                        os.path.join(PAGES_DIR, BOOK + '_-')], check=True)
    pages = sorted(glob.glob(os.path.join(PAGES_DIR, f'{BOOK}_-*.png')))
    return pages


def call_vision(img_b64, timeout=240, hard=300):
    """线程硬超时调用 deepseek vision。"""
    import threading
    key = open(KEY_FILE).read().strip()
    result, error = {}, {}

    def work():
        try:
            payload = {'model': MODEL, 'temperature': 0.1, 'max_tokens': 8000,
                       'messages': [{'role': 'user', 'content': [
                           {'type': 'image_url',
                            'image_url': {'url': 'data:image/png;base64,' + img_b64}},
                           {'type': 'text', 'text': PROMPT}]}]}
            req = urllib.request.Request(
                'https://api.deepseek.com/chat/completions',
                data=json.dumps(payload).encode(),
                headers={'Content-Type': 'application/json',
                         'Authorization': 'Bearer ' + key})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = json.load(r)
            result['v'] = d['choices'][0]['message']['content']
        except Exception as e:
            error['e'] = e

    t = threading.Thread(target=work, daemon=True)
    t.start()
    t.join(hard)
    if t.is_alive():
        raise TimeoutError(f'hard timeout {hard}s')
    if 'e' in error:
        raise error['e']
    return result['v']


def count_questions(text):
    m = re.findall(r'^COUNT:\s*(\d+)', text, re.M)
    return int(m[-1]) if m else -1


def transcribe_page(png):
    img_b64 = base64.b64encode(open(png, 'rb').read()).decode()
    for attempt, delay in enumerate([0, 8, 20, 45]):
        try:
            txt = call_vision(img_b64)
            if 'NO_QUESTION' in txt[:200]:
                return txt.strip(), 0
            return txt.strip(), count_questions(txt)
        except urllib.error.HTTPError as e:
            body = ''
            try:
                body = e.read().decode()[:150]
            except Exception:
                pass
            log(f'  HTTP {e.code} attempt{attempt}: {body}')
            if e.code == 402:
                raise RuntimeError('余额耗尽，停止')
        except Exception as e:
            log(f'  {str(e)[:100]} attempt{attempt}, retry {delay}s')
        time.sleep(delay)
    return '', -1


def main():
    assert PDF and os.path.exists(PDF), f'PDF 不存在: {PDF}'
    log(f'=== start {BOOK}: {PDF} model={MODEL} ===')
    raw = load_raw()
    pages = render_pages()
    log(f'pages rendered: {len(pages)}')
    done = skipped = failed = 0
    total_q = 0
    for i, png in enumerate(pages, 1):
        pg_key = str(i)
        prev = raw.get(pg_key)
        if prev and prev.get('count', -1) >= 0 and prev.get('text'):
            skipped += 1
            total_q += prev.get('count', 0)
            continue
        txt, nq = transcribe_page(png)
        if nq < 0 and not txt:
            failed += 1
            log(f'p{i}: FAILED permanently')
            continue
        raw[pg_key] = {'book': BOOK, 'pdf_page': i, 'text': txt,
                       'model': MODEL, 'count': max(nq, 0)}
        done += 1
        total_q += max(nq, 0)
        save_raw(raw)
        if done % 5 == 0:
            log(f'progress p{i}/{len(pages)} done={done} q={total_q}')
        time.sleep(0.6)  # 温和限速
    save_raw(raw)
    log(f'=== finish {BOOK}: done={done} skip={skipped} fail={failed} questions~={total_q} ===')
    print(f'[worker] {BOOK}: done={done} skip={skipped} fail={failed} q~={total_q}')


if __name__ == '__main__':
    main()
