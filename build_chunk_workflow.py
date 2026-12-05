#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
生成「MiniMax H3 老视频修复 · 分块 2K」ComfyUI 工作流（GUI 格式）。

以你现成的 MiniMax+H3+老视频修复+LMS.json 为模板，复制每个复用节点的
widgets_values / 输入输出声明顺序（保证 slot 索引正确），
再按参数展开成 N 个分块支路 + 交叉淡化 + 合并节点。

用法（在 ComfyUI venv 里跑）：
  python build_chunk_workflow.py --duration 90 --chunk-seconds 10 --overlap-seconds 1
"""

import argparse
import copy
import json
import math
import os
import sys

TEMPLATE_DEFAULT = r"G:\strata  comfyui model\工作流\MiniMax+H3+老视频修复+LMS.json"


# ---------------------------------------------------------------- 分块数学
def snap_up(n):
    n = max(5, int(round(n)))
    return n + ((5 - (n % 17)) % 17)


def chunk_plan(total_seconds, chunk_seconds, overlap_seconds, fps):
    total = max(1, int(round(total_seconds * fps)))
    chunk = snap_up(chunk_seconds * fps)
    overlap = max(0, int(round(overlap_seconds * fps)))
    if overlap >= chunk:
        overlap = max(0, chunk - 17)
    advance = max(1, chunk - overlap)
    count = max(1, math.ceil((total - overlap) / advance))
    segs = []
    for k in range(count):
        start_frame = k * advance
        cap = min(chunk, total - start_frame)
        segs.append({"k": k, "start_frame": start_frame, "start_time": round(start_frame / fps, 3),
                     "cap": cap})
    return {"total": total, "chunk": chunk, "overlap": overlap, "advance": advance,
            "count": count, "segments": segs}


# ---------------------------------------------------------------- 模板
def load_template(path):
    with open(path, "r", encoding="utf-8") as fh:
        wf = json.load(fh)
    by_id = {n["id"]: n for n in wf["nodes"]}
    return wf, by_id


# ---------------------------------------------------------------- 生成器
class Builder:
    def __init__(self, tpl_by_id):
        self.T = tpl_by_id
        self.N = {}
        self.links = []
        self._lid = 0
        self._nid = 100

    def add(self, tpl_id, pos, widget=None, title=None, nid=None):
        t = self.T[tpl_id]
        nid = nid or self._nid
        self._nid = max(self._nid, nid) + 1
        n = {
            "id": nid,
            "type": t["type"],
            "pos": [int(pos[0]), int(pos[1])],
            "size": list(t.get("size") or [210, 100]),
            "flags": {},
            "order": 0,
            "mode": 0,
            "inputs": [{"name": i["name"], "type": i["type"], "link": None} for i in t.get("inputs", [])],
            "outputs": [{"name": o["name"], "type": o["type"], "links": []} for o in t.get("outputs", [])],
            "properties": copy.deepcopy(t.get("properties", {})),
            "widgets_values": copy.deepcopy(t.get("widgets_values", [])),
        }
        n["properties"].pop("ue_properties", None)
        n["properties"]["Node name for S&R"] = t["type"]
        if title:
            n["properties"]["title"] = title
        if widget:
            if isinstance(widget, (list, tuple)):
                n["widgets_values"] = list(widget)
            elif isinstance(widget, dict):
                wv = n["widgets_values"]
                if isinstance(wv, dict):
                    for k, v in widget.items():
                        wv[k] = v
                else:
                    for idx, v in widget.items():
                        wv[int(idx)] = v
        self.N[nid] = n
        return nid

    def slot(self, nid, name):
        for i, x in enumerate(self.N[nid]["inputs"]):
            if x["name"] == name:
                return i
        raise KeyError(f"节点 {nid}({self.N[nid]['type']}) 没有输入 {name}")

    def out_slot(self, nid, name):
        for i, x in enumerate(self.N[nid]["outputs"]):
            if x["name"] == name:
                return i
        raise KeyError(f"节点 {nid}({self.N[nid]['type']}) 没有输出 {name}")

    def link(self, src, src_name, dst, dst_name):
        s = self.out_slot(src, src_name)
        d = self.slot(dst, dst_name)
        lid = self._lid
        self._lid += 1
        self.N[src]["outputs"][s]["links"].append(lid)
        self.N[dst]["inputs"][d]["link"] = lid
        self.links.append([lid, src, s, dst, d, self.N[src]["outputs"][s]["type"]])
        return lid


def build_custom_node(b, node_id_type, pos, widgets, ins, outs, title=None):
    """新建没有模板可用的节点（原生新类型 / 自定义节点）。"""
    nid = b._nid
    b._nid += 1
    n = {
        "id": nid, "type": node_id_type, "pos": [int(pos[0]), int(pos[1])],
        "size": [260, 40 + 22 * len(ins) + 22 * len(widgets)], "flags": {}, "order": 0, "mode": 0,
        "inputs": [{"name": nm, "type": ty, "link": None} for nm, ty in ins],
        "outputs": [{"name": nm, "type": ty, "links": []} for nm, ty in outs],
        "properties": {"Node name for S&R": node_id_type},
        "widgets_values": list(widgets),
    }
    if title:
        n["properties"]["title"] = title
    b.N[nid] = n
    return nid


def topo_order(b):
    indeg = {nid: 0 for nid in b.N}
    for lid, s, ss, d, ds, ty in b.links:
        indeg[d] += 1
    order, stack = [], [nid for nid, v in indeg.items() if v == 0]
    seen = set(stack)
    while stack:
        nid = stack.pop()
        order.append(nid)
        for o in b.N[nid]["outputs"]:
            for l in (o.get("links") or []):
                d = b.links[l][3]
                indeg[d] -= 1
                if indeg[d] == 0 and d not in seen:
                    seen.add(d)
                    stack.append(d)
    for nid in b.N:
        if nid not in seen:
            order.append(nid)
    for i, nid in enumerate(order):
        b.N[nid]["order"] = i


def validate(b):
    got = {}
    for lid, s, ss, d, ds, ty in b.links:
        assert s in b.N and d in b.N, f"link {lid} 端点不存在"
        got.setdefault(lid, 0)
        got[lid] += 1
    for nid, n in b.N.items():
        for i, inp in enumerate(n["inputs"]):
            l = inp["link"]
            if l is None:
                continue
            assert l in got, f"节点 {nid} 输入 {inp['name']} 的 link {l} 不在 links 里"
            assert b.links[l][3] == nid and b.links[l][4] == i, f"节点 {nid} 输入 {inp['name']} link 指向不符"
        for o in n["outputs"]:
            for l in (o.get("links") or []):
                assert l in got and b.links[l][1] == nid, f"节点 {nid} 输出 link {l} 不符"
    return len(b.links)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", default=TEMPLATE_DEFAULT)
    ap.add_argument("--out", default=r"C:\Users\yuw\Documents\Strata\Workspace\H3老视频修复_分块2K.json")
    ap.add_argument("--video", default="grainy_perfume_shot_crf32.mp4")
    ap.add_argument("--duration", type=float, default=90.0)
    ap.add_argument("--chunk-seconds", type=float, default=10.0)
    ap.add_argument("--overlap-seconds", type=float, default=1.0)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--base-width", type=int, default=1280)
    ap.add_argument("--base-height", type=int, default=720)
    ap.add_argument("--upscale-factor", type=float, default=2.0)
    ap.add_argument("--target-multiple", type=int, default=16,
                    help="目标分辨率的对齐倍数（H3 视频 VAE 的空间比例是 16；原来用 32 会把 1.5× 的非 16:9 目标凑歪）")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=666)
    ap.add_argument("--attention", default="pytorch attention")
    ap.add_argument("--color-strength", type=float, default=0.35)
    ap.add_argument("--color-clamp", type=float, default=0.12)
    ap.add_argument("--no-color-match", action="store_true",
                    help="关掉块间颜色对齐（省一点点内存和算力，块边界色差会更明显）")
    ap.add_argument("--refine-steps", type=int, default=2,
                    help="latent 放大后再补几步低 denoise 重采样（LMS 放大流程的本来的用法；0 = 放大完直接解码）")
    ap.add_argument("--refine-denoise", type=float, default=0.30,
                    help="补采样的 denoise：越大细节越多、也越容易偏离原片/块间漂移")
    ap.add_argument("--no-refine", action="store_true", help="等价于 --refine-steps 0")
    ap.add_argument("--crf", type=int, default=12)
    ap.add_argument("--prefix", default="H3VSR/chunk_",
                    help="分段前缀（含子目录）。不同长度的片子用不同前缀，避免上次残留的分段污染")
    ap.add_argument("--output-name", default="H3VSR/final_2K", help="成片输出名（含子目录）")
    ap.add_argument("--no-preview-override", action="store_true",
                    help="不插 ModelPreviewOverrideKJ（模板里有就默认插上：预览走 tiny VAE，省显存）")
    ap.add_argument("--compare", action="store_true",
                    help="每块额外输出「原片/修复」上下对比视频（会多占一份解码后的图像）")
    ap.add_argument("--compare-prefix", default="",
                    help="对比视频前缀，留空 = 把 --prefix 里的 chunk_ 换成 cmp_")
    ap.add_argument("--unet", default="minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors")
    ap.add_argument("--clip", default="qwen3vl_32b_minimax_h3_int8_convrot.safetensors")
    ap.add_argument("--vae", default="minimax_h3_video_vae_int8_convrot.safetensors")
    ap.add_argument("--upscaler", default="h3_upscaler_lms_v0.1_fp32.safetensors")
    ap.add_argument("--turbo-lora", default="minimax_h3_fl2v_lightx2v_turbo_4step_v0.1_comfy.safetensors")
    ap.add_argument("--lms-lora", default="minimax_h3_lms_v1.0_r64.safetensors")
    ap.add_argument("--prompt", default="Enhance this video with sharp, crisp details while preserving a natural photorealistic appearance.")
    args = ap.parse_args()

    _, T = load_template(args.template)

    # 模板 id 选择（按类型取第一个，LoRA 取指定 id）
    by_type = {}
    for n in T.values():
        by_type.setdefault(n["type"], n["id"])
    need = ["VHS_LoadVideoFFmpeg", "ImageResizeKJv2", "GetImageSize", "ComfyMathExpression",
            "ImageFromBatch", "CLIPLoader", "PrimitiveStringMultiline", "CLIPTextEncode",
            "EmptyMiniMaxH3LatentAV", "VAELoader", "MiniMaxH3AddGuide", "UNETLoader",
            "MiniMaxH3SigmaShift", "ModelAttentionBackend", "MiniMaxLowVRAMAttention",
            "MiniMaxChunkFeedForward", "CFGGuider", "BasicScheduler", "KSamplerSelect",
            "RandomNoise", "SamplerCustomAdvanced", "LTXVSeparateAVLatent", "VAEDecode",
            "VHS_VideoCombine"]
    missing = [t for t in need if t not in by_type]
    if missing:
        sys.exit(f"模板里缺少节点类型：{missing}")

    b = Builder(T)
    plan = chunk_plan(args.duration, args.chunk_seconds, args.overlap_seconds, args.fps)

    # ---------------- 共享：模型链 ----------------
    X0, Y0 = -1200, 120
    unet = b.add(by_type["UNETLoader"], (X0, Y0), {0: args.unet, 1: "default"}, "① 基座 int8")
    sig = b.add(by_type["MiniMaxH3SigmaShift"], (X0, Y0 + 140), {0: 12, 1: 3}, "sigma shift 12/3")
    b.link(unet, "MODEL", sig, "model")
    attn = b.add(by_type["ModelAttentionBackend"], (X0, Y0 + 280), {0: args.attention}, "注意力后端")
    b.link(sig, "MODEL", attn, "model")
    lva = b.add(by_type["MiniMaxLowVRAMAttention"], (X0, Y0 + 420), {0: 4}, "低显存注意力")
    b.link(attn, "model", lva, "model")
    ffn = b.add(by_type["MiniMaxChunkFeedForward"], (X0, Y0 + 560), {0: 4, 1: 4352}, "FFN 分块")
    b.link(lva, "model", ffn, "model")
    turbo = b.add(by_type["LoraLoaderModelOnly"], (X0, Y0 + 700), {0: args.turbo_lora, 1: 0.7}, "turbo 4step @0.7")
    b.link(ffn, "model", turbo, "model")
    lms = b.add(by_type["LoraLoaderModelOnly"], (X0, Y0 + 840), {0: args.lms_lora, 1: 1.0}, "LMS 修复 @1.0")
    b.link(turbo, "MODEL", lms, "model")

    # 预览覆盖：预览用 tiny VAE（taeh3）+ 限宽，避免 int8 VAE 预览再吃一份显存
    model_out = lms
    model_out_name = "MODEL"
    if "ModelPreviewOverrideKJ" in by_type and not args.no_preview_override:
        pv = b.add(by_type["ModelPreviewOverrideKJ"], (X0 + 340, Y0 + 60), None, "预览覆盖（tiny VAE）")
        b.link(lms, "MODEL", pv, "model")
        model_out = pv
        model_out_name = "MODEL"

    clip = b.add(by_type["CLIPLoader"], (X0, Y0 + 980), {0: args.clip, 1: "minimax", 2: "default"}, "文本编码器")
    ptext = b.add(by_type["PrimitiveStringMultiline"], (X0, Y0 + 1120), {0: args.prompt}, "修复提示词")
    cond = b.add(by_type["CLIPTextEncode"], (X0, Y0 + 1260), None, "CLIP 文本")
    b.link(clip, "CLIP", cond, "clip")
    b.link(ptext, "STRING", cond, "text")

    vae = b.add(by_type["VAELoader"], (X0, Y0 + 1400), {0: args.vae}, "视频 VAE int8")
    noise = b.add(by_type["RandomNoise"], (X0, Y0 + 1540), {0: args.seed}, "种子")
    refine = (not args.no_refine) and args.refine_steps > 0
    noise2 = None
    if refine:
        noise2 = b.add(by_type["RandomNoise"], (X0 + 340, Y0 + 1540), {0: args.seed + 1}, "补采样种子")
    ksamp = b.add(by_type["KSamplerSelect"], (X0, Y0 + 1660), {0: "euler"}, "euler")
    sched = b.add(by_type["BasicScheduler"], (X0, Y0 + 1780), {0: "simple", 1: args.steps, 2: 1.0}, f"{args.steps} 步 denoise=1")
    b.link(model_out, model_out_name, sched, "model")
    upld = build_custom_node(b, "LatentUpscaleModelLoader", (X0, Y0 + 1920), [args.upscaler],
                             [("model_name", "COMBO")], [("LATENT_UPSCALE_MODEL", "LATENT_UPSCALE_MODEL")],
                             "latent 放大模型")

    planner = build_custom_node(
        b, "ComfyUIH3ChunkPlanner", (X0 - 340, Y0 - 260),
        [args.duration, args.chunk_seconds, args.overlap_seconds, args.fps],
        [("total_seconds", "FLOAT"), ("chunk_seconds", "FLOAT"),
         ("overlap_seconds", "FLOAT"), ("fps", "INT")],
        [("块数", "INT"), ("每块帧数", "INT"), ("每块净推进帧", "INT"), ("总帧数", "INT"), ("分块表", "STRING")],
        "分块规划（核对块数）")

    # 目标分辨率 = 基准 × 系数（用第 0 块的实测尺寸，兼容非 16:9）
    f = args.upscale_factor
    m = args.target_multiple
    tw = b.add(by_type["ComfyMathExpression"], (X0 + 340, Y0 + 2060),
               [f"int(max({m}, round(a * {f} / {m}) * {m}))"], "目标宽 ×系数")
    th = b.add(by_type["ComfyMathExpression"], (X0 + 340, Y0 + 2180),
               [f"int(max({m}, round(a * {f} / {m}) * {m}))"], "目标高 ×系数")

    # ---------------- 每块支路 ----------------
    cmp_prefix = args.compare_prefix or args.prefix.replace("chunk_", "cmp_")
    first_size = None
    prev_tail = None
    chunk_vcs = []
    for seg in plan["segments"]:
        k = seg["k"]
        y = 120 + k * (900 if refine else 620)
        x = 180
        ld = b.add(by_type["VHS_LoadVideoFFmpeg"], (x, y),
                   {"video": args.video, "force_rate": args.fps, "frame_load_cap": seg["cap"],
                    "start_time": seg["start_time"], "force_size": "Disabled"},
                   f"块{k} 载入（start {seg['start_time']}s, {seg['cap']}帧）")
        rs = b.add(by_type["ImageResizeKJv2"], (x + 340, y),
                   {0: args.base_width, 1: args.base_height, 2: "lanczos", 3: "resize",
                    4: "0, 0, 0", 5: "center", 6: 32, 7: "cpu"}, f"块{k} 缩到基准分辨率")
        b.link(ld, "IMAGE", rs, "image")
        sz = b.add(by_type["GetImageSize"], (x + 340, y + 220), None, f"块{k} 取尺寸")
        b.link(rs, "IMAGE", sz, "image")
        if k == 0:
            first_size = sz
        nn = b.add(by_type["ComfyMathExpression"], (x + 340, y + 340),
                   ["max(5, a - ((a - 5) % 17))"], f"块{k} 帧数对齐 17k+5")
        b.link(sz, "batch_size", nn, "values.a")
        gf = b.add(by_type["ImageFromBatch"], (x + 680, y), {0: 0}, f"块{k} 引导帧")
        b.link(rs, "IMAGE", gf, "image")
        b.link(nn, "INT", gf, "length")
        lat = b.add(by_type["EmptyMiniMaxH3LatentAV"], (x + 680, y + 160), None, f"块{k} AV latent")
        b.link(sz, "width", lat, "width")
        b.link(sz, "height", lat, "height")
        b.link(nn, "INT", lat, "length")
        ag = b.add(by_type["MiniMaxH3AddGuide"], (x + 680, y + 300), {0: 0}, f"块{k} AddGuide")
        b.link(cond, "CONDITIONING", ag, "positive")
        b.link(lat, "LATENT", ag, "latent")
        b.link(vae, "VAE", ag, "vae")
        b.link(gf, "IMAGE", ag, "image")
        gu = b.add(by_type["CFGGuider"], (x + 1020, y), {0: args.cfg}, f"块{k} guider")
        b.link(model_out, model_out_name, gu, "model")
        b.link(ag, "positive", gu, "positive")
        b.link(ag, "positive", gu, "negative")
        sp = b.add(by_type["SamplerCustomAdvanced"], (x + 1020, y + 160), None, f"块{k} 采样")
        b.link(noise, "NOISE", sp, "noise")
        b.link(gu, "GUIDER", sp, "guider")
        b.link(ksamp, "SAMPLER", sp, "sampler")
        b.link(sched, "SIGMAS", sp, "sigmas")
        b.link(lat, "LATENT", sp, "latent_image")
        up_w = int(max(m, round(args.base_width * f / m) * m))
        up_h = int(max(m, round(args.base_height * f / m) * m))
        if refine:
            # 放大放在分离之前：AV latent 保持嵌套、音频原样透传；
            # 而且第二次 AddGuide 只接受 AV latent（单视频 latent 会被它拒绝）
            up = build_custom_node(b, "MiniMaxH3LatentUpscaleWithModel", (x + 1320, y + 320),
                                   [up_w, up_h],
                                   [("model", "LATENT_UPSCALE_MODEL"), ("samples", "LATENT"),
                                    ("width", "INT"), ("height", "INT")],
                                   [("LATENT", "LATENT")], f"块{k} latent → 2K")
            b.link(upld, "LATENT_UPSCALE_MODEL", up, "model")
            b.link(sp, "output", up, "samples")
            b.link(tw, "INT", up, "width")
            b.link(th, "INT", up, "height")
            ag2 = b.add(by_type["MiniMaxH3AddGuide"], (x + 1320, y + 60), {0: 0}, f"块{k} AddGuide（2K 引导）")
            b.link(cond, "CONDITIONING", ag2, "positive")
            b.link(up, "LATENT", ag2, "latent")
            b.link(vae, "VAE", ag2, "vae")
            b.link(gf, "IMAGE", ag2, "image")
            gu2 = b.add(by_type["CFGGuider"], (x + 1620, y + 60), {0: args.cfg}, f"块{k} guider（补采样）")
            b.link(model_out, model_out_name, gu2, "model")
            b.link(ag2, "positive", gu2, "positive")
            b.link(ag2, "positive", gu2, "negative")
            sch2 = b.add(by_type["BasicScheduler"], (x + 1620, y + 190),
                         {0: "simple", 1: args.refine_steps, 2: args.refine_denoise},
                         f"块{k} 补采样调度（{args.refine_steps} 步 / denoise {args.refine_denoise}）")
            b.link(model_out, model_out_name, sch2, "model")
            sp2 = b.add(by_type["SamplerCustomAdvanced"], (x + 1620, y + 320), None, f"块{k} 补采样")
            b.link(noise2, "NOISE", sp2, "noise")
            b.link(gu2, "GUIDER", sp2, "guider")
            b.link(ksamp, "SAMPLER", sp2, "sampler")
            b.link(sch2, "SIGMAS", sp2, "sigmas")
            b.link(up, "LATENT", sp2, "latent_image")
            sep = b.add(by_type["LTXVSeparateAVLatent"], (x + 1620, y + 470), None, f"块{k} 分离视频latent")
            b.link(sp2, "output", sep, "av_latent")
            dec = b.add(by_type["VAEDecode"], (x + 1620, y + 600), None, f"块{k} 解码")
            b.link(sep, "video_latent", dec, "samples")
            b.link(vae, "VAE", dec, "vae")
        else:
            sep = b.add(by_type["LTXVSeparateAVLatent"], (x + 1020, y + 320), None, f"块{k} 分离视频latent")
            b.link(sp, "output", sep, "av_latent")
            up = build_custom_node(b, "MiniMaxH3LatentUpscaleWithModel", (x + 1320, y + 320),
                                   [up_w, up_h],
                                   [("model", "LATENT_UPSCALE_MODEL"), ("samples", "LATENT"),
                                    ("width", "INT"), ("height", "INT")],
                                   [("LATENT", "LATENT")], f"块{k} latent → 2K")
            b.link(upld, "LATENT_UPSCALE_MODEL", up, "model")
            b.link(sep, "video_latent", up, "samples")
            b.link(tw, "INT", up, "width")
            b.link(th, "INT", up, "height")
            dec = b.add(by_type["VAEDecode"], (x + 1620, y + 320), None, f"块{k} 解码")
            b.link(up, "LATENT", dec, "samples")
            b.link(vae, "VAE", dec, "vae")
        cf = build_custom_node(b, "ComfyUIH3ChunkCrossfade", (x + 1900, y + 320),
                               [plan["overlap"], True, (not args.no_color_match), args.color_strength, args.color_clamp],
                               [("frames", "IMAGE"), ("overlap_frames", "INT"), ("fade", "BOOLEAN"),
                                ("prev_tail", "IMAGE"), ("color_match", "BOOLEAN"),
                                ("color_strength", "FLOAT"), ("color_clamp", "FLOAT")],
                               [("输出帧", "IMAGE"), ("尾帧（给下一块）", "IMAGE")], f"块{k} 交叉淡化")
        b.link(dec, "IMAGE", cf, "frames")
        if prev_tail is not None:
            b.link(prev_tail, "尾帧（给下一块）", cf, "prev_tail")
        prev_tail = cf
        vc = b.add(by_type["VHS_VideoCombine"], (x + 2200, y + 320),
                   {"filename_prefix": f"{args.prefix}{k:02d}", "frame_rate": args.fps,
                    "format": "video/h264-mp4", "crf": args.crf, "pix_fmt": "yuv420p",
                    "save_output": True, "save_metadata": False, "loop_count": 0,
                    "pingpong": False, "trim_to_audio": False, "no_preview": False,
                    "videopreview": ""}, f"块{k} 写分段")
        b.link(cf, "输出帧", vc, "images")
        chunk_vcs.append(vc)

        if args.compare and "ImageConcatMulti" in by_type:
            cc = b.add(by_type["ImageConcatMulti"], (x + 1900, y + 620), None, f"块{k} 原片/修复对比")
            b.link(gf, "IMAGE", cc, "image_1")
            b.link(dec, "IMAGE", cc, "image_2")
            cvc = b.add(by_type["VHS_VideoCombine"], (x + 2500, y + 620),
                        {"filename_prefix": f"{cmp_prefix}{k:02d}", "frame_rate": args.fps,
                         "format": "video/h264-mp4", "crf": args.crf, "pix_fmt": "yuv420p",
                         "save_output": True, "save_metadata": False, "loop_count": 0,
                         "pingpong": False, "trim_to_audio": False, "no_preview": True,
                         "videopreview": ""}, f"块{k} 对比视频")
            b.link(cc, "output", cvc, "images")
            b.link(ld, "audio", cvc, "audio")

    # 目标尺寸取自第 0 块的实测宽高
    b.link(first_size, "width", tw, "values.a")
    b.link(first_size, "height", th, "values.a")

    if len(chunk_vcs) > 16:
        sys.exit(f"块数 {len(chunk_vcs)} 超过合并节点的 16 个 seg_ 输入，请加大每块秒数")

    merge = build_custom_node(
        b, "ComfyUIH3ChunkVideoMerge", (-1200, 2300),
        [args.prefix, args.video, args.output_name, "copy（无损拼接，最快）", args.crf,
         plan["count"], False, "aac", 0, ""],
        [("segment_prefix", "STRING"), ("audio_source", "STRING"), ("output_name", "STRING"),
         ("codec", ["copy（无损拼接，最快）", "re-encode（重编，兼容性优先）"]), ("crf", "INT"),
         ("expected_segments", "INT"), ("delete_segments", "BOOLEAN"),
         ("audio_codec", ["aac", "copy"]), ("max_width", "INT")]
        + [(f"seg_{i:02d}", "VHS_FILENAMES") for i in range(16)]
        + [("extra_note", "STRING")],
        [("STRING", "成片路径"), ("INT", "分段数"), ("STRING", "报告")],
        "合并分段 + 原声回贴")

    # 每块「写分段」的 Filenames → 合并节点，保证顺序 + 用真实路径
    for k, vc in enumerate(chunk_vcs):
        b.link(vc, "Filenames", merge, f"seg_{k:02d}")

    topo_order(b)
    n_links = validate(b)

    out = {
        "last_node_id": max(b.N),
        "last_link_id": n_links - 1,
        "nodes": [b.N[k] for k in sorted(b.N)],
        "links": b.links,
        "groups": [],
        "config": {},
        "extra": {"workflow_info": f"H3 老视频修复分块版：{plan['count']} 块 × {plan['chunk']} 帧 "
                                   f"(推进 {plan['advance']}), 目标 {args.base_width}×{args.base_height} → ×{args.upscale_factor}"},
        "version": 0.4,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)

    print(f"总帧数 {plan['total']} · 每块 {plan['chunk']} 帧 · 重叠 {plan['overlap']} 帧 "
          f"· 推进 {plan['advance']} 帧 · 块数 {plan['count']}")
    print(f"节点 {len(b.N)} · 连线 {n_links}")
    print(f"输出：{args.out}")


if __name__ == "__main__":
    main()
