"""QwenWarehouse: frozen Qwen workers fill orders for cars at the dock, watched in 3D.

python3.13 server.py            then open http://127.0.0.1:8000

Needs sense.pt from MotorCircuitLLM2Claude (python3.13 sensation.py there).
"""
import argparse
import json
import os
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import qwen
import sense as S
from brain import Brain
from game import Shift

HERE = os.path.dirname(os.path.abspath(__file__))


def build(args):
    if args.tiny:
        model, tok = qwen.tiny(extra_texts=tiny_words())
        import torch
        proj = S.Projector(model.get_input_embeddings().weight.shape[1]).to(next(model.parameters()).device)
    else:
        if not os.path.exists(args.sense):
            raise SystemExit(f'No sensation projector at {args.sense}.\nRun "python3.13 sensation.py" in '
                             f'MotorCircuitLLM2Claude first, or pass --sense <path to sense.pt>.')
        model, tok = qwen.load(args.model, args.revision, args.device)
        proj = S.load_projector(args.sense, next(model.parameters()).device)
    return Shift(Brain(model, tok, proj, batch=args.batch), seed=args.seed, n=args.workers,
                 car_every=args.car_every, patience=args.patience, max_items=args.max_items)


def tiny_words():
    from warehouse import CATALOG, CAR_COLORS
    return ['you are a worker on shift in busy warehouse customers wait cars pick deliver wait car aisle',
            ' '.join(n for goods in CATALOG.values() for n, _ in goods), ' '.join(CATALOG),
            ' '.join(c for c, _ in CAR_COLORS), 'where is answer in one short sentence thought action',
            ' '.join(S.PHRASES.values()), S.MARK.lower(), 'yes no name reply with only . , : ? - " !']


def run_threads(game, stop):
    def sim():
        last = time.time()
        while not stop.is_set():
            now = time.time()
            game.tick(min(0.1, now - last))
            last = now
            time.sleep(0.05)

    def mind():
        while not stop.is_set():
            if game.paused:
                time.sleep(0.2)
                continue
            try:
                did = game.think()
            except Exception as e:  # keep the world running; show the error in the log
                with game.lock:
                    game.event(f'(brain error: {e!r})')
                did = 'error'
                time.sleep(1.0)
            if did == 'idle':
                time.sleep(0.2)

    ts = [threading.Thread(target=sim, daemon=True), threading.Thread(target=mind, daemon=True)]
    for t in ts:
        t.start()
    return ts


def handler(game):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, body, ctype='application/json'):
            self.send_response(200)
            self.send_header('Content-Type', ctype)
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith('/layout'):
                self.send(json.dumps(game.layout()).encode())
            elif self.path.startswith('/state'):
                self.send(json.dumps(game.state()).encode())
            elif self.path in ('/', '/index.html'):
                with open(os.path.join(HERE, 'static', 'index.html'), 'rb') as f:
                    self.send(f.read(), 'text/html; charset=utf-8')
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            if self.path.startswith('/cmd'):
                n = int(self.headers.get('Content-Length', 0))
                cmd = json.loads(self.rfile.read(n) or b'{}')
                self.send(json.dumps(game.command(cmd)).encode())
            else:
                self.send_response(404)
                self.end_headers()
    return H


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--sense', default=os.path.join(HERE, '..', 'MotorCircuitLLM2Claude', 'results_sense', 'sense.pt'))
    ap.add_argument('--model', default=qwen.MODEL)
    ap.add_argument('--revision', default=qwen.REVISION)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--car-every', type=float, default=30.0, help='average seconds between arriving cars')
    ap.add_argument('--patience', type=float, default=300.0, help='seconds a customer waits before leaving')
    ap.add_argument('--max-items', type=int, default=3)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--no-browser', action='store_true')
    ap.add_argument('--tiny', action='store_true', help='random tiny Qwen3, for testing the plumbing only')
    args = ap.parse_args(argv)
    print('loading Qwen and starting the shift...', flush=True)
    game = build(args)
    stop = threading.Event()
    run_threads(game, stop)
    srv = ThreadingHTTPServer(('127.0.0.1', args.port), handler(game))
    url = f'http://127.0.0.1:{args.port}'
    print(f'QwenWarehouse is running at {url}  (Ctrl+C to stop)', flush=True)
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        stop.set()


if __name__ == '__main__':
    main()
