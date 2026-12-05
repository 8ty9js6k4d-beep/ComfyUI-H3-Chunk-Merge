#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""GUI 工作流 → API prompt → POST /prompt 校验（不真的跑图）。"""
import json
import sys
import urllib.request

BASE = "http://127.0.0.1:8188"


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=60) as r:
        return json.load(r)


def post(path, payload):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        try:
            return e.code, json.loads(body)
        except Exception:
            return e.code, body


LINK_TYPES = {"IMAGE", "LATENT", "MODEL", "CLIP", "VAE", "CONDITIONING", "SAMPLER", "SIGMAS",
              "NOISE", "GUIDER", "AUDIO", "MASK", "VIDEO", "LATENT_UPSCALE_MODEL", "INT", "FLOAT",
              "STRING", "BOOLEAN", "COMBO", "ANY", "VHS_BatchManager", "VHS_VIDEOINFO", "A"}


def is_widget(spec):
    """spec 是 object_info 里该输入的定义；字符串=连线输入，数组/对象=widget。"""
    if isinstance(spec, str):
        return False
    if isinstance(spec, list) and len(spec) >= 2 and isinstance(spec[1], dict):
        return True
    if isinstance(spec, list) and len(spec) == 2 and isinstance(spec[1], (list, tuple)):
        return True  # COMBO
    return False


def to_api(wf, defs):
    links = {l[0]: l for l in wf["links"]}
    nodes = {n["id"]: n for n in wf["nodes"]}
    api = {}
    problems = []
    for nid, n in nodes.items():
        t = n["type"]
        d = defs.get(t)
        if d is None:
            problems.append(f"{nid} {t}: 服务器没有这个节点类型")
            continue
        idefs = {}
        for section in ("required", "optional", "hidden"):
            for name, spec in (d.get("input", {}).get(section) or {}).items():
                idefs.setdefault(name, spec)
        inputs = {}
        wv = n.get("widgets_values")
        widget_names = [name for name, spec in idefs.items() if is_widget(spec)]
        if isinstance(wv, dict):
            for k, v in wv.items():
                if k in idefs and is_widget(idefs[k]):
                    inputs[k] = v
        elif isinstance(wv, list):
            vals = [v for v in wv if v is not None]
            for i, name in enumerate(widget_names):
                if i < len(vals):
                    inputs[name] = vals[i]
        # 连线
        for idx, inp in enumerate(n.get("inputs", [])):
            if inp.get("link") is None:
                continue
            l = links.get(inp["link"])
            if l is None:
                problems.append(f"{nid} {t}.{inp['name']}: link {inp['link']} 不存在")
                continue
            src = l[1]
            inputs[inp["name"]] = [str(src), l[2]]
        api[str(nid)] = {"class_type": t, "inputs": inputs, "_meta": {"title": n.get("properties", {}).get("title", t)}}
    return api, problems


def main():
    wf_path = next((a for a in sys.argv[1:] if not a.startswith("-")),
                   r"C:\Users\yuw\Documents\Strata\Workspace\H3老视频修复_分块2K.json")
    with open(wf_path, "r", encoding="utf-8") as fh:
        wf = json.load(fh)
    defs = get("/object_info")
    api, problems = to_api(wf, defs)
    print(f"转换节点 {len(api)} 个；本地问题 {len(problems)} 个")
    for p in problems[:40]:
        print("  -", p)

    status, body = post("/prompt", {"prompt": api, "client_id": "strata-check"})
    print("HTTP", status)
    if status == 200:
        pid = body.get("prompt_id")
        print("校验通过。prompt_id:", pid, "| prompt 键数:", len(body.get("prompt", {})))
        if pid and "--keep" not in sys.argv:
            st2, q = post("/queue", {"prompt_id": pid, "delete": True})
            print(f"已从队列删除该测试任务: HTTP {st2}")
            st3, cur = get("/queue")
            running = [i[0] for i in cur.get("queue_running", [])]
            print("队列状态: running", running, "pending", len(cur.get("queue_pending", [])))
            if pid in running:
                st4, _ = post("/interrupt", {})
                print("该任务已开始执行，已发送 interrupt:", st4)
    else:
        err = body.get("error") if isinstance(body, dict) else body
        print("错误类型:", body.get("node_errors") if isinstance(body, dict) else "")
        print(json.dumps(err, ensure_ascii=False, indent=1)[:4000])


if __name__ == "__main__":
    main()
