#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""离线冒烟测试：放大权重的键能否被原生判型 + 自定义节点的纯计算逻辑。"""
import json
import os
import shutil
import struct
import sys

COMFY = r"E:\Comfy-Desktop\ComfyUI-Installs\ComfyUI\ComfyUI"
sys.path.insert(0, COMFY)
sys.path.insert(0, os.path.join(COMFY, "custom_nodes"))


def st_keys(path):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        head = json.loads(fh.read(n))
    return [k for k in head.keys() if k != "__metadata__"]


print("=" * 60)
print("1) latent 放大权重判型")
import folder_paths  # noqa: E402

cand = os.path.join(r"E:\Comfy-Desktop\ComfyUI-Shared\models\latent_upscale_models",
                    "h3_upscaler_lms_v0.1_fp32.safetensors")
ks = st_keys(cand)
needed = ["in_blocks.0.emb_layers.1.weight", "conv_in.weight", "in_blocks.1.dwconv.weight"]
print("  文件键数:", len(ks))
for k in needed:
    print("   ", ("OK  " if any(x.endswith(k) or x == k for x in ks) else "MISS"), k)
print("  前 12 个键:", ks[:12])

alt = os.path.join(os.path.dirname(cand), "minimax_h3_latent_upscaler_3d_fp16.safetensors")
ka = st_keys(alt)
print("  对照 minimax_h3_latent_upscaler_3d_fp16:")
for k in needed:
    print("   ", ("OK  " if any(x.endswith(k) or x == k for x in ka) else "MISS"), k)

print("=" * 60)
print("2) 自定义节点纯逻辑")
import torch  # noqa: E402


def load_nodes():
    import importlib.util

    p = os.path.join(COMFY, "custom_nodes", "ComfyUI-H3-Chunk-Merge", "nodes.py")
    if not os.path.isfile(p):
        p = r"C:\Users\yuw\Documents\Strata\Workspace\ComfyUI-H3-Chunk-Merge\nodes.py"
    spec = importlib.util.spec_from_file_location("h3chunk_nodes", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


try:
    m = load_nodes()
except Exception as e:
    print("  导入 nodes.py 失败:", e)
    sys.exit(1)

pl = m.ComfyUIH3ChunkPlanner().plan(90.0, 10.0, 1.0, 24)
print("  planner:", pl[0], "块 / 每块", pl[1], "帧 / 推进", pl[2], "帧 / 总帧", pl[3])

cf = m.ComfyUIH3ChunkCrossfade()
a = torch.ones(30, 8, 8, 3) * 0.2   # 块0：纯 0.2
b = torch.ones(30, 8, 8, 3) * 0.8   # 块1：纯 0.8
o0 = cf.blend(a, 10, True, None, False, 0.35, 0.12)
print("  块0: 输出", tuple(o0[0].shape), "尾帧", tuple(o0[1].shape), "尾帧值", float(o0[1][0, 0, 0, 0]))
o1 = cf.blend(b, 10, True, o0[1], False, 0.35, 0.12)
vals = [float(o1[0][i, 0, 0, 0]) for i in (0, 4, 5, 9, 10, 29)]
print("  块1(关颜色对齐) 淡化区/接缝后取值 [f0,f4,f5,f9,f10,f29]:", [round(v, 3) for v in vals])
print("   期望: 0.2 → ~0.5 → 0.8(淡化终点) → 0.8(无台阶)")
o2 = cf.blend(b, 10, True, o0[1], True, 0.35, 0.12)
print("  块1(开颜色对齐) 本块均值:", round(float(o2[0].mean()), 3), "(原 0.8，应向 0.2 靠拢但受 clamp 限制)")
o3 = cf.blend(torch.ones(5, 4, 4, 3) * 0.8, 10, True, o0[1], False, 0.35, 0.12)
print("  分辨率不一致自检(尾帧 8x8 / 本块 4x4): 输出", tuple(o3[0].shape), "尾帧", tuple(o3[1].shape))
o4 = cf.blend(b, 0, True, o0[1], False, 0.35, 0.12)
print("  overlap=0 自检: 输出", tuple(o4[0].shape), "尾帧", tuple(o4[1].shape), "首帧", float(o4[0][0, 0, 0, 0]))

print("=" * 60)
print("2b) 交叉淡化「fp16 分片版」与整批 fp32 参考实现的一致性")


def ref_blend(frames, ov, prev_tail, cs, clampv):
    ref = prev_tail.float()
    ref_mean = ref.mean(dim=(0, 1, 2))
    ref_std = ref.std(dim=(0, 1, 2)).clamp_min(1e-5)
    tgt = frames.float()
    tgt_mean = tgt.mean(dim=(0, 1, 2))
    tgt_std = tgt.std(dim=(0, 1, 2)).clamp_min(1e-5)
    scale = (ref_std / tgt_std).clamp(1.0 - clampv, 1.0 + clampv)
    shift = (ref_mean - tgt_mean).clamp(-clampv, clampv)
    out = (tgt * (1.0 + (scale - 1.0) * cs) + shift * cs).clamp(0, 1)
    mm = min(int(prev_tail.shape[0]), ov, int(frames.shape[0]))
    w = torch.linspace(0, 1, mm).view(mm, 1, 1, 1)
    head = prev_tail[:mm].float() * (1 - w) + out[:mm] * w
    return torch.cat([head, out[mm:]], dim=0)


# 30 帧 1920×1200：单帧 6.9M 元素 → 分片上限 28 帧，会真的走多片路径
big = torch.rand(30, 1200, 1920, 3)
tail_in = torch.rand(12, 1200, 1920, 3)
before = float(big.mean())
got, gtail = cf.blend(big, 12, True, tail_in, True, 0.35, 0.12)
exp = ref_blend(big, 12, tail_in, 0.35, 0.12)
diff = (got.float() - exp).abs().max()
print("   输出 dtype:", got.dtype, "形状:", tuple(got.shape), "尾帧形状:", tuple(gtail.shape))
print("   与整批 fp32 参考的最大偏差:", round(float(diff), 5), "(fp16 量化，应 < 0.005)")
print("   尾帧是独立副本(不拖住整块内存):", gtail.data_ptr() != got[-12:].data_ptr())
print("   输入未被就地改写:", round(float(big.mean()), 6) == round(before, 6))

print("=" * 60)
print("3) ffmpeg")
ff = m._ffmpeg_exe()
print("  ", ff)

print("=" * 60)
print("4) 合并节点端到端（临时目录，不碰你的 output）")
import subprocess  # noqa: E402

tmp = r"C:\Users\yuw\Documents\Strata\Workspace\_merge_test\out"
seg_dir = os.path.join(tmp, "H3VSR")
shutil.rmtree(os.path.dirname(tmp), ignore_errors=True)   # 上次跑留下的 nested/ 也一起清掉
os.makedirs(seg_dir, exist_ok=True)
folder_paths.get_output_directory = lambda: tmp
folder_paths.get_input_directory = lambda: r"E:\Comfy-Desktop\ComfyUI-Shared\input"

for name, color in (("chunk_00_00001.mp4", "red"), ("chunk_01_00001.mp4", "blue")):
    p = subprocess.run([ff, "-hide_banner", "-y", "-f", "lavfi", "-i",
                        f"color=c={color}:s=64x48:d=1:r=24", "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", os.path.join(seg_dir, name)],
                        capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(f"   造分段 {name}: exit {p.returncode}")

src_audio = ""
try:
    import subprocess as _sp

    for cand in sorted(os.listdir(folder_paths.get_input_directory())):
        if not cand.lower().endswith(".mp4"):
            continue
        p = _sp.run([ff, "-hide_banner", "-i", os.path.join(folder_paths.get_input_directory(), cand)],
                    capture_output=True, text=True, encoding="utf-8", errors="replace")
        if "Stream #" in (p.stderr or "") and "Audio:" in (p.stderr or ""):
            src_audio = cand
            break
    print("   音轨源（自动挑一个有音轨的 input 视频）:", src_audio or "无 → 走无声路径")
except Exception as e:
    print("   音轨源探测失败:", e)

try:
    path, cnt, rep = m.ComfyUIH3ChunkVideoMerge().merge(
        "H3VSR/chunk_", src_audio, "H3VSR/final_test",
        "copy（无损拼接，最快）", 18, 2, False, "aac", 0)
    print("   合并:", cnt, "段 →", os.path.basename(path), f"{os.path.getsize(path)/1024:.0f} KB")
    print("   报告:", rep.replace("\n", " | "))
    probe = subprocess.run([ff, "-hide_banner", "-i", path], capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
    streams = [ln.strip() for ln in probe.stderr.splitlines() if "Stream #" in ln]
    dur = [ln.strip() for ln in probe.stderr.splitlines() if "Duration" in ln]
    for ln in streams:
        print("   ", ln)
    print("   ", dur[0] if dur else "无 Duration")
except Exception as e:
    print("   合并失败:", e)

try:
    m.ComfyUIH3ChunkVideoMerge().merge("H3VSR/chunk_", src_audio, "H3VSR/final_bad",
                                       "copy（无损拼接，最快）", 18, 9, False, "aac", 0)
    print("   分段数校验没生效（异常）")
except Exception as e:
    print("   分段数不符时正确报错:", str(e).splitlines()[0])

print("=" * 60)
print("5) 合并节点：接线传路径（修复「跑太早找不到分段」）")

v0 = (True, [{"filename": "chunk_00_00001.mp4", "subfolder": "H3VSR", "type": "output"}])
v1 = (True, [{"filename": "chunk_01_00001.mp4", "subfolder": "H3VSR", "type": "output"},
             {"filename": "ignore_me.png", "subfolder": "H3VSR", "type": "output"}])
try:
    path, cnt, rep = m.ComfyUIH3ChunkVideoMerge().merge(
        "H3VSR/chunk_", src_audio, "H3VSR/final_link", "copy（无损拼接，最快）", 18, 2, False, "aac", 0,
        seg_00=v0, seg_01=v1)
    print("   按接线合并:", cnt, "段 →", os.path.basename(path), f"{os.path.getsize(path)/1024:.0f} KB")
    probe = subprocess.run([ff, "-hide_banner", "-i", path], capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
    for ln in [l for l in probe.stderr.splitlines() if "Stream #" in l]:
        print("   ", ln.strip())
except Exception as e:
    print("   按接线合并失败:", e)

# 分段不在 segment_prefix 的目录里时，接线仍应工作
moved = os.path.join(tmp, "elsewhere")
os.makedirs(moved, exist_ok=True)
for f in ("chunk_00_00001.mp4", "chunk_01_00001.mp4"):
    src = os.path.join(seg_dir, f)
    if os.path.isfile(src):
        shutil.move(src, os.path.join(moved, f))
folder_paths.get_output_directory = lambda: tmp
try:
    v0m = (True, [{"filename": f, "subfolder": "elsewhere", "type": "output"}
                  for f in ("chunk_00_00001.mp4", "chunk_01_00001.mp4")])
    path, cnt, rep = m.ComfyUIH3ChunkVideoMerge().merge(
        "H3VSR/chunk_", src_audio, "H3VSR/final_moved", "copy（无损拼接，最快）", 18, 2, False, "aac", 0,
        seg_00=v0m)
    print("   分段在别的子目录: 按接线照样合并", cnt, "段 →", os.path.basename(path))
except Exception as e:
    print("   分段在别的子目录失败:", str(e).splitlines()[0])

# 空目录 + 没接线 → 报错信息应给出目录内容和补救提示
try:
    m.ComfyUIH3ChunkVideoMerge().merge("H3VSR/chunk_", "", "H3VSR/final_none",
                                       "copy（无损拼接，最快）", 18, 2, False, "aac", 0)
    print("   空目录没报错（异常）")
except Exception as e:
    print("   空目录报错信息:", str(e).replace("\n", " ⏎ ")[:260])

# 递归扫描兜底：把文件放回 H3VSR 的子目录
nested = os.path.join(seg_dir, "nested")
os.makedirs(nested, exist_ok=True)
for f in ("chunk_00_00001.mp4", "chunk_01_00001.mp4"):
    shutil.move(os.path.join(moved, f), os.path.join(nested, f))
try:
    path, cnt, rep = m.ComfyUIH3ChunkVideoMerge().merge("H3VSR/chunk_", "", "H3VSR/final_scan",
                                                        "copy（无损拼接，最快）", 18, 2, False, "aac", 0)
    print("   递归扫描兜底:", cnt, "段 →", os.path.basename(path))
except Exception as e:
    print("   递归扫描兜底失败:", str(e).splitlines()[0])

shutil.rmtree(os.path.dirname(tmp), ignore_errors=True)
print("临时目录已清理")
