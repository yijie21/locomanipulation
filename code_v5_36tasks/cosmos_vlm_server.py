"""Lightweight Thread-Safe Local HTTP Server for Cosmos-Reason2-2B VLM Diagnosis (saves 4.4 GiB VRAM per harvest worker)."""
from __future__ import annotations

import argparse
import base64
import io
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

VLM_PATH = "/wuji-vefps-D/wuji-il/lzicong/checkpoints/Cosmos-Reason2-2B"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18833)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    print("[CosmosVLMServer] Loading %s onto %s..." % (VLM_PATH, args.device), flush=True)
    proc = AutoProcessor.from_pretrained(VLM_PATH)
    vlm = AutoModelForImageTextToText.from_pretrained(
        VLM_PATH, dtype=torch.bfloat16, device_map=args.device
    ).eval()
    lock = threading.Lock()
    print("[CosmosVLMServer] Ready on 127.0.0.1:%d" % args.port, flush=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            return

        def do_GET(self):
            if self.path.startswith("/health"):
                body = b"{\"ok\": true}"
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            if not self.path.startswith("/diagnose"):
                self.send_response(404)
                self.end_headers()
                return
            try:
                ln = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(ln).decode("utf-8"))
                im_a = Image.open(io.BytesIO(base64.b64decode(req["anc_b64"]))).convert("RGB")
                im_f = Image.open(io.BytesIO(base64.b64decode(req["fail_b64"]))).convert("RGB")
                txt_prompt = str(req["txt_prompt"])
                msgs = [{
                    "role": "user",
                    "content": [
                        {"type": "image", "image": im_a},
                        {"type": "image", "image": im_f},
                        {"type": "text", "text": txt_prompt},
                    ],
                }]
                with lock:
                    chat = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                    inp = proc(text=[chat], images=[im_a, im_f], return_tensors="pt").to(args.device)
                    with torch.inference_mode():
                        out = vlm.generate(**inp, max_new_tokens=44, do_sample=False)
                    raw = proc.batch_decode(out[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0]
                m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
                res = {"raw": raw[:80]}
                if m:
                    try:
                        res = json.loads(m.group(0))
                    except Exception:
                        pass
                body = json.dumps({"ok": True, "result": res}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as e:
                body = json.dumps({"ok": False, "error": repr(e), "result": {}}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    srv.serve_forever()


if __name__ == "__main__":
    main()
