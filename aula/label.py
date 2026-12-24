"""A local page to compare 100 pairs by hand without knowing which model wrote each answer. Keys: 1, 2, 3."""

import argparse
import json
import random
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer

from .common import ARTIFACTS, CONFIG, append_row, read_json, read_rows

PAGE = """<!doctype html><html lang="es"><meta charset="utf-8"><title>Comparar respuestas</title><style>
body{font:17px/1.5 system-ui;margin:0 auto;max-width:1300px;padding:20px;background:#0a0f1e;color:#fff}
pre{white-space:pre-wrap;font:inherit;margin:0}#q{max-height:32vh;overflow:auto;color:#8892b0}
.two{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:16px 0}.two pre{border:1px solid #8892b0;padding:14px}
button{font:inherit;padding:10px 18px;margin-right:8px;background:#64ffda;border:0;cursor:pointer}</style>
<p id="n"></p><pre id="q"></pre><div class="two"><pre id="a"></pre><pre id="b"></pre></div>
<button onclick="vote('left')">1 · Izquierda</button><button onclick="vote('tie')">2 · Empate</button>
<button onclick="vote('right')">3 · Derecha</button><script>
let id;const $=x=>document.getElementById(x);
async function next(){const r=await(await fetch('/next')).json();$('n').textContent=r.id?`${r.done} de ${r.total}`:'Listo. Puedes cerrar.';
id=r.id;$('q').textContent=r.prompt||'';$('a').textContent=r.left||'';$('b').textContent=r.right||'';scrollTo(0,0)}
async function vote(v){if(!id)return;const sent=id;id=null;await fetch('/vote',{method:'POST',body:JSON.stringify({id:sent,vote:v})});next()}
onkeydown=e=>{const v={1:'left',2:'tie',3:'right'}[e.key];if(v&&!e.repeat)vote(v)};next()</script></html>"""


def points(vote: str, tuned_left: bool) -> float:
    if vote == "tie":
        return 0.5
    return float((vote == "left") == tuned_left)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="main")
    run = parser.parse_args().run
    path = ARTIFACTS / "eval" / f"human-{run}.jsonl"
    cases = {c["id"]: c["prompt"] for c in read_rows(ARTIFACTS / "evalset.jsonl")}
    base, tuned = (
        {a["id"]: a["answer"] for a in read_json(ARTIFACTS / "eval" / f"{name}.json")["answers"]}
        for name in ("base", run)
    )
    rng = random.Random(CONFIG["seed"])
    order = [
        (key, rng.random() < 0.5) for key in rng.sample(sorted(cases), min(CONFIG["eval"]["human_pairs"], len(cases)))
    ]

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body: str, kind: str = "application/json") -> None:
            data = body.encode()
            self.send_response(200)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path != "/next":
                return self.reply(PAGE, "text/html")
            done = {r["id"] for r in read_rows(path)}
            for key, left in order:
                if key not in done:
                    one, two = (tuned, base) if left else (base, tuned)
                    row = {"id": key, "prompt": cases[key], "left": one[key], "right": two[key]}
                    return self.reply(json.dumps(row | {"done": len(done) + 1, "total": len(order)}))
            return self.reply("{}")

        def do_POST(self) -> None:
            vote = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            left = dict(order)[vote["id"]]
            if vote["id"] not in {r["id"] for r in read_rows(path)}:
                append_row(path, {"id": vote["id"], "tuned": points(vote["vote"], left)})
            self.reply("{}")

        def log_message(self, *args) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 8765), Handler)
    print("Open http://127.0.0.1:8765 and press Ctrl+C here when it says it is done.")
    webbrowser.open("http://127.0.0.1:8765")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
