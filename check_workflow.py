#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""静态自检：工作流里自定义节点的 inputs 顺序 / widgets_values 数量是否与节点定义一致。

（服务器重启加载新 nodes.py 之前，/prompt 校验看不到新增的 seg_ 输入，所以先用本地定义核对。）
"""
import importlib.util
import json
import os
import sys

COMFY = r"E:\Comfy-Desktop\ComfyUI-Installs\ComfyUI\ComfyUI"
sys.path.insert(0, COMFY)
import folder_paths  # noqa: E402

WIDGET_TYPES = ("STRING", "INT", "FLOAT", "BOOLEAN")


def load_nodes():
    p = os.path.join(COMFY, "custom_nodes", "ComfyUI-H3-Chunk-Merge", "nodes.py")
    if not os.path.isfile(p):
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nodes.py")
    spec = importlib.util.spec_from_file_location("h3nodes", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def def_of(cls):
    it = cls.INPUT_TYPES()
    allv = {}
    allv.update(it.get("required", {}))
    allv.update(it.get("optional", {}))
    keys = list(it.get("required", {})) + list(it.get("optional", {}))
    widgets = [k for k in keys
               if isinstance(allv[k], tuple)
               and (isinstance(allv[k][0], list) or allv[k][0] in WIDGET_TYPES)]
    return keys, widgets


def main():
    path = next((a for a in sys.argv[1:] if not a.startswith("-")),
                r"C:\Users\yuw\Documents\Strata\Workspace\H3老视频修复_分块2K.json")
    m = load_nodes()
    wf = json.load(open(path, encoding="utf-8"))
    bad = 0
    for name in ("ComfyUIH3ChunkPlanner", "ComfyUIH3ChunkCrossfade", "ComfyUIH3ChunkVideoMerge"):
        keys, widgets = def_of(getattr(m, name))
        nodes = [n for n in wf["nodes"] if n["type"] == name]
        print(f"== {name}  定义输入 {len(keys)} 个，其中面板控件 {len(widgets)} 个")
        for n in nodes:
            names = [i["name"] for i in n["inputs"]]
            if names != keys:
                bad += 1
                print(f"   !! 节点 {n['id']} inputs 顺序 ≠ 定义: {names}")
            wv = n["widgets_values"]
            if len(wv) != len(widgets):
                bad += 1
                print(f"   !! 节点 {n['id']} widgets_values 有 {len(wv)} 项 ≠ 控件 {len(widgets)} 项: {wv}")
            for i, inp in enumerate(n["inputs"]):
                if inp["link"] is not None and inp["name"] not in keys:
                    bad += 1
                    print(f"   !! 节点 {n['id']} 连线指向未定义输入 {inp['name']}")
        linked = [(i["name"], i["link"]) for n in nodes for i in n["inputs"] if i["link"] is not None]
        if name == "ComfyUIH3ChunkVideoMerge":
            print(f"   合并节点入线 {len(linked)} 条: {[x[0] for x in linked]}")
    print("自检结果:", "全部一致 OK" if bad == 0 else f"{bad} 处不一致")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
