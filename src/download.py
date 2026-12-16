import shutil
import time
import urllib.request
from pathlib import Path

REV = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
MODEL = Path("artifacts/work") / REV

if __name__ == "__main__":
    MODEL.mkdir(exist_ok=True, parents=True)
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        dst = MODEL / name
        if dst.exists():
            continue
        temp = dst.with_suffix(".partial")
        for attempt in range(4):
            try:
                url = f"https://huggingface.co/intfloat/multilingual-e5-small/resolve/{REV}/{name}"
                with urllib.request.urlopen(url, timeout=90) as r, temp.open("wb") as f:
                    shutil.copyfileobj(r, f)
                    if r.headers.get("content-length"):
                        assert f.tell() == int(r.headers["content-length"])
                temp.replace(dst)
                print(dst, dst.stat().st_size)
                break
            except Exception as exc:
                print(exc)
                if attempt == 3:
                    raise
                time.sleep(3)
