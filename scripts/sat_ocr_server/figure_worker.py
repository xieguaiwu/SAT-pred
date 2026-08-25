#!/usr/bin/env python3
"""figure 裁剪图 vision 转录（deepseek-v4-flash-vision-exp）。

用法: python3 figure_worker.py <jobs_dir>
输入: jobs.json [{file, test, page, qnum, section, module}]
输出: figure_out.json {"<file>": {"question","options":[],"figure":"<brief>|<none>","error":null}}
断点续跑：已成功的 file 跳过。
"""
import base64, json, os, threading, time, urllib.request
from pathlib import Path

BASE = os.environ.get('SAT_OCR_BASE', '/opt/satpred/work')
KEY_FILE = '/opt/satpred/.key_deepseek'
MODEL = 'deepseek-v4-flash-vision-exp'

PROMPT = """You are transcribing a cropped region from an official SAT Math or Reading & Writing practice test page. The region contains ONE question (possibly with a figure/table/chart).

Output EXACTLY this JSON (no other text):
{"question": "<full question text verbatim>", "options": ["<A text>", "<B text>", "<C text>", "<D text>"], "figure": "<one-sentence description of the figure/table, or none>"}

Rules:
- Transcribe question text 100% verbatim, including numbers, units, and wording.
- If the question has no options (grid-in / student-produced response), output options: [].
- If there is a figure, chart, or table, describe it briefly in "figure" (it matters for solving).
- If the text is a page header, footer, or answer key, output {"question": "", "options": [], "figure": "none"}."""


def call_vision(img_b64, timeout=240, hard=300):
    import threading
    key = Path(KEY_FILE).read_text().strip()
    result, error = {}, {}

    def work():
        try:
            payload = {'model': MODEL, 'temperature': 0, 'max_tokens': 3000,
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
        raise TimeoutError('hard timeout')
    if 'e' in error:
        raise error['e']
    return result['v']


def parse_json_output(raw: str):
    import re
    m = re.search(r'\{.*\}', raw, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def main():
    jobs_file = os.path.join(BASE, 'jobs.json')
    crops_dir = os.path.join(BASE, 'crops')
    out_file = os.path.join(BASE, 'figure_out.json')
    jobs = json.load(open(jobs_file))
    out = {}
    if os.path.exists(out_file):
        out = json.load(open(out_file))
    ok = fail = 0
    t0 = time.time()
    for i, j in enumerate(jobs):
        f = j['file']
        if f in out:
            ok += 1
            continue
        png = os.path.join(crops_dir, f)
        if not os.path.exists(png):
            out[f] = {'error': 'missing crop'}
            fail += 1
            continue
        b64 = base64.b64encode(open(png, 'rb').read()).decode()
        got = None
        for attempt, delay in enumerate([0, 8, 20, 45]):
            try:
                raw = call_vision(b64)
                obj = parse_json_output(raw)
                if obj is not None:
                    got = {'question': obj.get('question', ''),
                           'options': obj.get('options', []),
                           'figure': obj.get('figure', 'none'),
                           'error': None}
                    break
            except Exception as e:
                pass
            time.sleep(delay)
        if got is None:
            out[f] = {'error': 'vision failed'}
            fail += 1
        else:
            out[f] = got
            ok += 1
        if (i + 1) % 10 == 0:
            json.dump(out, open(out_file, 'w'), ensure_ascii=False, indent=1)
            print(f'progress {i+1}/{len(jobs)} ok={ok} fail={fail} '
                  f'{(time.time()-t0):.0f}s', flush=True)
        time.sleep(0.5)
    json.dump(out, open(out_file, 'w'), ensure_ascii=False, indent=1)
    print(f'DONE ok={ok} fail={fail} total={len(jobs)}')


if __name__ == '__main__':
    main()
