"""
Strata H3 老视频修复 · 分块辅助节点

三个节点：
  ComfyUIH3ChunkPlanner        —— 把「每块秒数」换算成实际分块表（含 H3 的 17k+5 帧网格对齐），只在面板上显示
  ComfyUIH3ChunkCrossfade      —— 相邻两块的重叠区做交叉淡化 + 颜色对齐，避免块边界闪烁/色差
  ComfyUIH3ChunkVideoMerge     —— 按文件名顺序拼接各分段 mp4，并整段回贴原始音轨

依赖：venv 里的 imageio_ffmpeg（ComfyUI 自带）。
"""

from __future__ import annotations

import logging
import math
import os
import shutil
import subprocess

import folder_paths

LOG = logging.getLogger(__name__)


def _ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        found = shutil.which("ffmpeg")
        if found:
            return found
        raise RuntimeError("找不到 ffmpeg：venv 里没有 imageio_ffmpeg，PATH 里也没有 ffmpeg。")


def _snap_up(n: int) -> int:
    """向上贴到 H3 的时间网格 17k+5。"""
    n = max(5, int(n))
    return n + ((5 - (n % 17)) % 17)


def _snap_down(n: int) -> int:
    """向下贴到 17k+5。"""
    n = max(5, int(n))
    return max(5, n - ((n - 5) % 17))


# 「指定块数」的支持区间（面板上 target_chunks 的可填范围）
MIN_CHUNKS = 3
MAX_CHUNKS = 10


def _solve_chunk_for_count(total: int, target: int, overlap: int):
    """给定总帧数、目标块数和固定重叠，在 17k+5 网格里反推每块帧数。

    返回 (丢帧数, 每块帧数, 每块净推进, 末块实取帧数)；无解返回 None。
    """
    best = None
    start = _snap_up(total / max(1, target))
    for chunk in range(start, total + 1, 17):
        advance = chunk - overlap
        if advance < 1 or overlap >= chunk:
            continue
        count = max(1, math.ceil((total - overlap) / advance))
        if count != target:
            continue
        last_start = (count - 1) * advance
        last = min(chunk, total - last_start)
        last = _snap_down(last) if last >= 5 else 0
        loss = max(0, total - (last_start + last))
        cand = (loss, chunk, advance, last)
        if best is None or cand < best:
            best = cand
    return best


def _solve_any_overlap(total: int, target: int, want_overlap: int, max_overlap: int = 150):
    """按目标块数求解，只有「请求的重叠凑不出解」时才微调重叠（17 帧一档，H3 时间网格的自然步长）。

    优先尽量保持请求的重叠（交叉淡化长度是质量参数，不能为了省几帧尾而缩短），
    其次末尾丢帧最少，再其次每块更小（内存更省）。
    返回 (overlap, chunk, advance, last, loss)；无解返回 None。
    """
    cands = [want_overlap]
    for d in range(1, 9):
        cands.append(want_overlap - 17 * d)
        cands.append(want_overlap + 17 * d)
    cands.extend(range(max(0, want_overlap - 4), want_overlap + 5))
    seen = set()
    best = None
    for ov in cands:
        if ov < 0 or ov > max_overlap or ov in seen:
            continue
        seen.add(ov)
        r = _solve_chunk_for_count(total, target, ov)
        if r is None:
            continue
        loss, chunk, advance, last = r
        key = (abs(ov - want_overlap), loss, chunk)
        if best is None or key < best[0]:
            best = (key, ov, chunk, advance, last, loss)
    if best is None:
        return None
    return best[1:]


# ---------------------------------------------------------------------------
# 1) 分块规划
# ---------------------------------------------------------------------------
class ComfyUIH3ChunkPlanner:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "total_seconds": ("FLOAT", {"default": 90.0, "min": 1.0, "max": 3600.0, "step": 0.5}),
                "chunk_seconds": ("FLOAT", {"default": 10.0, "min": 1.0, "max": 120.0, "step": 0.5,
                                            "tooltip": "每块时长。会被对齐到 H3 的 17k+5 帧网格，所以实际每块略长于此值。"
                                                       "填了下面的「指定块数」时此项只用于显示。"}),
                "overlap_seconds": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 5.0, "step": 0.1,
                                              "tooltip": "相邻块的重叠帧区间，用于交叉淡化与运动连续性。"}),
                "fps": ("INT", {"default": 24, "min": 1, "max": 60, "step": 1}),
            },
            "optional": {
                "target_chunks": ("INT", {"default": 0, "min": 0, "max": MAX_CHUNKS, "step": 1,
                                          "tooltip": f"直接指定块数（{MIN_CHUNKS}–{MAX_CHUNKS}）：反推每块帧数，"
                                                     f"使块数正好等于此值且末尾丢帧最少。0 = 按上面的每块秒数自动算。"}),
            },
        }

    RETURN_TYPES = ("INT", "INT", "INT", "INT", "STRING", "FLOAT", "INT")
    RETURN_NAMES = ("块数", "每块帧数", "每块净推进帧", "总帧数", "分块表", "建议每块秒数", "末尾丢帧")
    FUNCTION = "plan"
    CATEGORY = "ComfyUI/H3"
    OUTPUT_NODE = True
    DESCRIPTION = ("把「每块秒数」或「指定块数(3–10)」换算成实际分块表（对齐 17k+5 帧网格）。"
                   "指定块数时反推每块帧数，块数正好等于该值且末尾丢帧最少。")

    def plan(self, total_seconds, chunk_seconds, overlap_seconds, fps, target_chunks=0):
        total = max(1, int(round(total_seconds * fps)))
        overlap = max(0, int(round(overlap_seconds * fps)))
        target = int(target_chunks or 0)

        if target < 0:
            raise ValueError(f"「指定块数」不能为负（0 = 自动，{MIN_CHUNKS}–{MAX_CHUNKS} = 指定）")
        if target != 0 and not (MIN_CHUNKS <= target <= MAX_CHUNKS):
            raise ValueError(
                f"「指定块数」只支持 {MIN_CHUNKS}–{MAX_CHUNKS}（或 0 = 自动），当前 {target}。"
                f"要更少的块就把每块秒数调大 / 重叠调小；要更多块就反过来。"
            )

        solved = target != 0
        want_overlap = overlap
        overlap_note = ""
        if solved:
            got = _solve_any_overlap(total, target, overlap)
            if got is None:
                raise ValueError(
                    f"{total} 帧（{total_seconds:g}s × {fps}fps）在 17k+5 网格下凑不出正好 {target} 块"
                    f"（重叠 0–150 帧都试过）。把 fps/时长改成能被整除的组合，或换块数。"
                )
            overlap, chunk, advance, _last, tail_lost = got
            if overlap != want_overlap:
                overlap_note = f"（重叠从 {want_overlap} 帧调到 {overlap} 帧才能正好凑成 {target} 块）"
        else:
            chunk = _snap_up(chunk_seconds * fps)
            if overlap >= chunk:
                overlap = max(0, chunk - 17)
            advance = max(1, chunk - overlap)

        count = max(1, math.ceil((total - overlap) / advance))

        lines = [
            f"源 {total_seconds:g}s × {fps}fps = {total} 帧",
            (f"指定块数 {target} → 反推每块 {chunk} 帧（{chunk / fps:.2f}s，17k+5 网格）" if solved
             else f"每块请求 {chunk_seconds:g}s → 对齐后 {chunk} 帧（{chunk / fps:.2f}s，17k+5 网格）"),
            f"重叠 {overlap} 帧（{overlap / fps:.2f}s）{overlap_note} → 每块净推进 {advance} 帧（{advance / fps:.2f}s）",
            f"实际块数 = {count}" + ("" if solved else f"（要 {MIN_CHUNKS}–{MAX_CHUNKS} 块就填「指定块数」）"),
            "",
            "块号  start_time(s)  取帧数  覆盖源帧区间",
        ]
        tail_lost = 0
        for k in range(count):
            start_frame = k * advance
            cap = min(chunk, total - start_frame)
            if cap >= 5:
                cap = _snap_down(cap)
            if k == count - 1:
                tail_lost = max(0, total - (start_frame + cap))
            lines.append(
                f"{k:>3}   {start_frame / fps:>12.3f}   {cap:>5}   [{start_frame}, {start_frame + cap})"
            )
        if tail_lost:
            lines.append(f"末尾会因网格向下对齐舍弃约 {tail_lost} 帧（{tail_lost / fps:.2f}s）")
        table = "\n".join(lines)
        LOG.info("[H3分块规划]\n%s", table)
        return (count, chunk, advance, total, table, round(chunk / fps, 3), tail_lost)


# ---------------------------------------------------------------------------
# 2) 块间交叉淡化 + 颜色对齐
# ---------------------------------------------------------------------------
class ComfyUIH3ChunkCrossfade:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "frames": ("IMAGE", {"tooltip": "本块解码后的帧（含与上一块重叠的开头部分）"}),
                "overlap_frames": ("INT", {"default": 24, "min": 0, "max": 240, "step": 1}),
                "fade": ("BOOLEAN", {"default": True, "tooltip": "关掉 = 直接硬接，只做裁剪"})
            },
            "optional": {
                "prev_tail": ("IMAGE", {"tooltip": "上一块输出的最后若干帧（本节点的 tail 输出）。第一块不接。"}),
                "color_match": ("BOOLEAN", {"default": True}),
                "color_strength": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.05,
                                             "tooltip": "本块整体向上一块尾部颜色统计靠拢的强度；0 关 1 全量。链式累积，建议 ≤0.5"}),
                "color_clamp": ("FLOAT", {"default": 0.12, "min": 0.0, "max": 1.0, "step": 0.01,
                                          "tooltip": "每通道均值/标准差的最大调整幅度，防止连锁偏色"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("输出帧", "尾帧（给下一块）")
    FUNCTION = "blend"
    CATEGORY = "ComfyUI/H3"
    DESCRIPTION = "用上一块尾帧对本块开头做线性交叉淡化，并可选做颜色对齐；输出尾帧供下一块继续。全程 fp16 分片处理，2K 长块不整批复制。"

    def blend(self, frames, overlap_frames, fade=True, prev_tail=None,
              color_match=True, color_strength=0.35, color_clamp=0.12):
        """内存友好版：全程 fp16 工作副本 + 逐帧分片，不整批复制。

        2K 一块 243 帧 fp32 约 10.7GB；旧写法在颜色对齐和 torch.cat 时各再复制一份，
        峰值 ~32GB，加上常驻的 20GB 基座 + 26GB 文本编码器就顶穿 64GB 了。
        """
        import torch

        n = int(frames.shape[0])
        ov = min(int(overlap_frames), n)

        # 上一块与本块分辨率不一致时（改过基准分辨率 / 源宽高比变化），先把尾帧缩到本块尺寸
        if prev_tail is not None and prev_tail.shape[0] > 0 and prev_tail.shape[1:3] != frames.shape[1:3]:
            import torch.nn.functional as F

            prev_tail = F.interpolate(
                prev_tail.permute(0, 3, 1, 2).float(),
                size=(int(frames.shape[1]), int(frames.shape[2])),
                mode="bilinear", align_corners=False,
            ).permute(0, 2, 3, 1)

        work = frames.to(torch.float16) if frames.dtype != torch.float16 else frames.clone()
        dev = work.device

        if color_match and prev_tail is not None and prev_tail.shape[0] > 0 and color_strength > 0:
            ref = prev_tail.to(dev, torch.float16)
            ref_mean = ref.mean(dim=(0, 1, 2)).double()
            ref_std = ref.std(dim=(0, 1, 2)).double().clamp_min(1e-5)

            # 本块统计：分片累加，不整批转 fp32
            h, w = int(work.shape[1]), int(work.shape[2])
            slab_n = max(1, min(n, int(2.0e8 // max(1, h * w * 3))))
            s1 = torch.zeros(3, dtype=torch.float64, device=dev)
            s2 = torch.zeros(3, dtype=torch.float64, device=dev)
            cnt = 0
            for i in range(0, n, slab_n):
                slab = work[i:i + slab_n].float()
                s1 += slab.sum(dim=(0, 1, 2), dtype=torch.float64)
                s2 += (slab * slab).sum(dim=(0, 1, 2), dtype=torch.float64)
                cnt += int(slab.shape[0]) * h * w
                del slab
            tgt_mean = s1 / max(1, cnt)
            tgt_std = (s2 / max(1, cnt) - tgt_mean * tgt_mean).clamp_min(0.0).sqrt().clamp_min(1e-5)

            gain = (ref_std / tgt_std).clamp(1.0 - color_clamp, 1.0 + color_clamp)
            shift = (ref_mean - tgt_mean).clamp(-color_clamp, color_clamp)
            a = 1.0 + (gain - 1.0) * float(color_strength)
            b = shift * float(color_strength)
            for i in range(0, n, slab_n):
                slab = work[i:i + slab_n]
                slab.copy_((slab.float() * a + b).clamp_(0.0, 1.0).to(work.dtype))
                del slab

        if fade and prev_tail is not None and prev_tail.shape[0] > 0 and ov > 0:
            m = min(int(prev_tail.shape[0]), ov, n)
            wgt = (torch.ones(1, device=dev, dtype=torch.float16) if m == 1
                   else torch.linspace(0.0, 1.0, m, device=dev, dtype=torch.float16))
            wgt = wgt.view(m, 1, 1, 1)
            head = prev_tail[:m].to(dev, work.dtype) * (1.0 - wgt) + work[:m] * wgt
            work[:m] = head.clamp_(0.0, 1.0)

        tail = work[-ov:].clone() if ov > 0 else work[:0]
        return (work, tail)


# ---------------------------------------------------------------------------
# 3) 分段合并 + 原声回贴
# ---------------------------------------------------------------------------
class ComfyUIH3ChunkVideoMerge:
    # 可选分段输入的数量上限（每块接一个 Video Combine 的 Filenames 输出）
    MAX_SEG_LINKS = 16

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "segment_prefix": ("STRING", {"default": "H3VSR/chunk_",
                                              "tooltip": "分段文件名前缀（含子目录）。分段按文件名升序拼接，前缀须保证排序=时间顺序。"}),
                "audio_source": ("STRING", {"default": "",
                                            "tooltip": "提供音轨的原始视频（input 目录相对路径或绝对路径）。留空 = 无声。"}),
                "output_name": ("STRING", {"default": "H3VSR/final_2K"}),
                "codec": (["copy（无损拼接，最快）", "re-encode（重编，兼容性优先）"], {"default": "copy（无损拼接，最快）"}),
                "crf": ("INT", {"default": 18, "min": 0, "max": 51, "step": 1}),
                "expected_segments": ("INT", {"default": 0, "min": 0, "max": 512, "step": 1,
                                              "tooltip": f"期望分段数；0 = 不检查。数量不符会报错，避免把上次残留的分段拼进来。"
                                                         f"接线方式最多 {cls.MAX_SEG_LINKS} 段，常用块数 {MIN_CHUNKS}–{MAX_CHUNKS}。"}),
                "delete_segments": ("BOOLEAN", {"default": False}),
                "audio_codec": (["aac", "copy"], {"default": "aac"}),
                "max_width": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 16, "tooltip": "重编时限宽，0 = 不限"}),
            },
            "optional": dict(
                {
                    f"seg_{i:02d}": ("VHS_FILENAMES", {
                        "tooltip": f"接第 {i} 块「写分段」节点的 Filenames 输出。"
                                   f"接上后合并节点一定等所有分段落盘才执行，并且直接用真实文件路径，不靠扫目录。"
                    })
                    for i in range(cls.MAX_SEG_LINKS)
                },
                extra_note=("STRING", {"default": "", "multiline": True}),
            ),
        }

    RETURN_TYPES = ("STRING", "INT", "STRING")
    RETURN_NAMES = ("成片路径", "分段数", "报告")
    FUNCTION = "merge"
    CATEGORY = "ComfyUI/H3"
    OUTPUT_NODE = True
    DESCRIPTION = "按文件名顺序拼接分段 mp4（默认无损 copy），并整段回贴原始音轨。"

    VIDEO_EXTS = (".mp4", ".mkv", ".mov", ".webm")

    @staticmethod
    def _paths_from_links(seg_links):
        """从 Video Combine 的 VHS_FILENAMES 输出里还原分段文件绝对路径。

        VHS 返回值形如 (save_output, [{filename, subfolder, type}, ...])。
        """
        out_root = folder_paths.get_output_directory()
        tmp_root = folder_paths.get_temp_directory()
        paths = []
        for name in sorted(seg_links):
            if not name.startswith("seg_"):
                continue
            v = seg_links[name]
            if v is None:
                continue
            save_output, files = True, v
            if isinstance(v, (tuple, list)) and len(v) == 2 and isinstance(v[0], bool):
                save_output, files = v[0], v[1]
            if isinstance(files, dict):
                files = [files]
            if not isinstance(files, (list, tuple)):
                continue
            root = out_root if save_output else tmp_root
            for f in files:
                if not isinstance(f, dict):
                    continue
                fn = f.get("filename")
                if not fn or not str(fn).lower().endswith(ComfyUIH3ChunkVideoMerge.VIDEO_EXTS):
                    continue
                paths.append(os.path.abspath(os.path.join(root, f.get("subfolder") or "", fn)))
        return sorted(set(paths))

    @classmethod
    def _scan_dir(cls, search_dir, base):
        """递归扫目录找分段（没接连线时的兜底）。"""
        hits = []
        for root, _dirs, names in os.walk(search_dir):
            for f in names:
                if (f.startswith(base) and f.lower().endswith(cls.VIDEO_EXTS)
                        and not f.lower().startswith("final")
                        and not f.lower().endswith(".txt")):
                    hits.append(os.path.abspath(os.path.join(root, f)))
        return sorted(set(hits))

    def merge(self, segment_prefix, audio_source, output_name, codec, crf,
              expected_segments, delete_segments, audio_codec, max_width, extra_note="", **seg_links):
        out_root = folder_paths.get_output_directory()
        rel = segment_prefix.strip().replace("\\", "/")
        sub, base = os.path.split(rel)
        search_dir = os.path.join(out_root, sub) if sub else out_root

        segs = self._paths_from_links(seg_links)
        from_links = bool(segs)
        if not from_links:
            if not os.path.isdir(search_dir):
                raise RuntimeError(f"分段目录不存在：{search_dir}（先跑完前面的分段，或把各块的 Filenames 接到本节点）")
            segs = self._scan_dir(search_dir, base)
            if not segs:
                listing = []
                for root, _d, names in os.walk(search_dir):
                    listing.extend(sorted(names)[:20])
                raise RuntimeError(
                    f"在 {search_dir} 里找不到前缀为 “{base}” 的分段。\n"
                    f"该目录现有内容：{listing if listing else '（空）'}\n"
                    f"提示：把每块「写分段」节点的 Filenames 输出接到本节点的 seg_00…seg_{self.MAX_SEG_LINKS - 1:02d}，"
                    f"就不必靠文件名匹配。"
                )

        out_rel = output_name.strip().replace("\\", "/")
        o_sub, o_base = os.path.split(out_rel)
        o_dir = os.path.join(out_root, o_sub) if o_sub else out_root
        os.makedirs(o_dir, exist_ok=True)
        out_path = os.path.join(o_dir, f"{o_base}.mp4")
        segs = [p for p in segs if p != out_path]

        missing = [p for p in segs if not os.path.isfile(p) or os.path.getsize(p) == 0]
        if missing:
            raise RuntimeError("分段文件缺失或为空：" + "; ".join(missing[:5]))
        if expected_segments > self.MAX_SEG_LINKS:
            raise RuntimeError(
                f"期望分段数 {expected_segments} 超过本节点的 {self.MAX_SEG_LINKS} 个 seg_ 输入上限；"
                f"常用区间是 {MIN_CHUNKS}–{MAX_CHUNKS} 块（每块更长或分块解码后手拼）。"
            )
        if expected_segments > 0 and len(segs) != expected_segments:
            src = "接线的 seg_ 输入" if from_links else f"目录 {search_dir}"
            raise RuntimeError(
                f"分段数 {len(segs)} ≠ 期望 {expected_segments}（来源：{src}）。"
                f"可能是上次运行的残留，或某块没跑完。"
            )

        os.makedirs(search_dir, exist_ok=True)
        list_path = os.path.join(search_dir, f"{base}concat_list.txt")
        with open(list_path, "w", encoding="utf-8") as fh:
            fh.write("# concat demuxer\n")
            for s in segs:
                fh.write("file '%s'\n" % os.path.abspath(s).replace("'", "'\\''"))

        cmd = [_ffmpeg_exe(), "-hide_banner", "-y", "-f", "concat", "-safe", "0", "-i", list_path]

        audio_file = None
        if audio_source.strip():
            if os.path.isabs(audio_source) and os.path.isfile(audio_source):
                audio_file = audio_source
            else:
                cand = os.path.join(folder_paths.get_input_directory(), audio_source)
                if not os.path.isfile(cand):
                    raise RuntimeError(f"音轨源找不到：{audio_source}")
                audio_file = cand
            cmd += ["-i", audio_file]

        cmd += ["-map", "0:v:0"]
        if audio_file:
            cmd += ["-map", "1:a:0?", "-shortest"]

        if codec.startswith("copy"):
            cmd += ["-c:v", "copy"]
        else:
            vf = []
            if max_width > 0:
                vf.append(f"scale={max_width}:-2")
            if vf:
                cmd += ["-vf", ",".join(vf)]
            cmd += ["-c:v", "libx264", "-crf", str(int(crf)), "-preset", "medium", "-pix_fmt", "yuv420p"]

        cmd += (["-c:a", "copy" if audio_codec == "copy" else "aac", "-b:a", "192k"]
                if audio_file else ["-an"])
        cmd += ["-movflags", "+faststart", out_path]

        LOG.info("[H3合并] %s", " ".join(cmd))
        # encoding/errors 必须显式给：ffmpeg 的 stderr 里会带中文路径，Windows 默认按 GBK 解码会抛
        # UnicodeDecodeError（在 communicate 的读线程里冒出来，整个节点直接崩）
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            tail = (proc.stderr or "").strip().splitlines()[-8:]
            raise RuntimeError("ffmpeg 拼接失败（可改用 re-encode）：\n" + "\n".join(tail))
        if not os.path.isfile(out_path) or os.path.getsize(out_path) == 0:
            raise RuntimeError(f"输出为空：{out_path}")

        try:
            os.remove(list_path)
        except OSError:
            pass
        if delete_segments:
            for s in segs:
                try:
                    os.remove(s)
                except OSError:
                    pass

        mb = os.path.getsize(out_path) / 1024 / 1024
        report = (f"分段 {len(segs)} 段 → {os.path.basename(out_path)}（{mb:.1f} MB，{codec}，"
                  f"音轨 {'整段回贴自 ' + os.path.basename(audio_file) if audio_file else '无'}）")
        if extra_note.strip():
            report += "\n" + extra_note.strip()
        LOG.info("[H3合并] %s", report)
        return (out_path, len(segs), report)


NODE_CLASS_MAPPINGS = {
    "ComfyUIH3ChunkPlanner": ComfyUIH3ChunkPlanner,
    "ComfyUIH3ChunkCrossfade": ComfyUIH3ChunkCrossfade,
    "ComfyUIH3ChunkVideoMerge": ComfyUIH3ChunkVideoMerge,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "ComfyUIH3ChunkPlanner": "ComfyUI H3 分块规划（秒→帧表）",
    "ComfyUIH3ChunkCrossfade": "ComfyUI H3 块间交叉淡化 + 颜色对齐",
    "ComfyUIH3ChunkVideoMerge": "ComfyUI H3 分段合并（无损拼接 + 原声回贴）",
}
