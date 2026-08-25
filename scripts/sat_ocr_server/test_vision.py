import base64, json, sys, urllib.request, io
from pathlib import Path

# 渲染测试图：白底黑字 "SESSION 2026-06 SCORE 1520"
try:
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (320, 90), "white")
    d = ImageDraw.Draw(img)
    try:
        from PIL import ImageFont
        f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
    except Exception:
        f = None
    d.text((12, 25), "SESSION 2026-06", fill="black", font=f)
    img.save("/tmp/vtest.png")
except Exception as e:
    print("PIL unavailable:", e); sys.exit(1)

b64 = base64.b64encode(Path("/tmp/vtest.png").read_bytes()).decode()
prompt = "Read and output exactly the text in this image."

def test(name, url, model, key, extra=None):
    body = {"model": model,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]}],
            "max_tokens": 100}
    if extra: body.update(extra)
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    try:
        r = urllib.request.urlopen(req, timeout=30)
        out = json.loads(r.read())
        txt = out.get("choices",[{}])[0].get("message",{}).get("content","")
        print(f"OK   {name}: {txt[:60]!r}")
    except Exception as e:
        msg = getattr(e, "read", lambda: b"")() 
        msg = msg[:150].decode(errors="replace") if msg else str(e)[:150]
        print(f"FAIL {name}: {msg}")

kd = Path("/opt/satpred/.key_deepseek").read_text().strip()
kv = Path("/opt/satpred/.key_volcengine").read_text().strip()
kn = Path("/opt/satpred/.key_nvidia").read_text().strip()
kk = Path("/opt/satpred/.key_kimi").read_text().strip()

test("volcengine-doubao-vision", "https://ark.cn-beijing.volces.com/api/v3/chat/completions", "doubao-1.5-vision-pro-32k", kv)
test("nvidia-qwen2vl", "https://integrate.api.nvidia.com/v1/chat/completions", "qwen/qwen2.5-vl-7b-instruct", kn)
test("kimi-vision", "https://api.moonshot.cn/v1/chat/completions", "moonshot-v1-8k-vision-preview", kk)
test("deepseek-text-only", "https://api.deepseek.com/chat/completions", "deepseek-chat", kd)
