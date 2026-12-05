# MiniMax H3 老视频修复 · 分块 2K 工作流

给 RTX 3060 12GB + 62GB 内存用的一条长视频修复链：**自动按秒分块 → 逐块修复 → latent 放大到 2K → 逐块解码写盘 → 自动拼接 + 原声回贴**。

文件：

- `H3老视频修复_35s_4块.json` —— **35 秒版（按你 input 里那条片子实测参数生成）**：源 `金渤瀚公司开业 00_00_00-00_00_35.mp4`（35.08s · 720×576 · 存储像素 5:4 · **25fps** · AAC）。4 块；基准 1120×896（保持 5:4，1.0MP）→ 输出 **1680×1344**；分段写 `output/H3VSR35/chunk_00…03.mp4`，成片 `H3VSR35/final_2K.mp4`；76 节点。**放大完直接解码**（细节靠插值，偏软）
- `H3老视频修复_35s_4块_补采样.json` —— **清晰度优先版**：同上参数，但 latent 放大到 2K 之后**再补 2 步低 denoise（0.30）重采样**（LMS 放大流程本来的用法），分段写 `output/H3VSR35R/chunk_00…03.mp4`，成片 `H3VSR35R/final_2K.mp4`；93 节点。前缀和上面分开，两种跑法互不污染
- `H3老视频修复_分块2K.json` —— 90 秒版（10 块；基准 1280×720 → 输出 2560×1440；分段写 `output/H3VSR/chunk_00…09.mp4`，成片 `H3VSR/final_2K.mp4`；160 节点；`--no-refine`）
- `H3老视频修复_35s_5块_无预览对比.json` —— **最新这条：35 秒分 5 块、无预览覆盖、无对比**（从你上传的原工作流改造，去掉 `ModelPreviewOverrideKJ`，也不生成上下对比视频）。5 块 × 209 帧（末块 141 帧），起点 0 / 7.36 / 14.72 / 22.08 / 29.44s，877 帧一帧不丢；基准 1120×896 → 输出 **2240×1792**（真 2K，5:4）；放大后补 2 步 denoise 0.30；crf 12；分段写 `output/H3VSR35X/chunk_00…04.mp4`，成片 `H3VSR35X/final_2K.mp4`；110 节点
- `ComfyUI-H3-Chunk-Merge/` —— 配套自定义节点（3 个）+ 生成脚本 + 三个自检脚本

各条的 `--prefix` 不同，分段目录互不干扰；共用一个目录会把上次残留的分段拼进来（合并节点的 `expected_segments` 会拦住并报数量不符）。

---

## 1. 装自定义节点

把整个 `ComfyUI-H3-Chunk-Merge` 文件夹复制到：

```
E:\Comfy-Desktop\ComfyUI-Installs\ComfyUI\ComfyUI\custom_nodes\
```

重启 ComfyUI。三个节点在菜单 `ComfyUI/H3` 下：

| 注册名 | 显示名 | 作用 |
|---|---|---|
| `ComfyUIH3ChunkPlanner` | ComfyUI H3 分块规划（秒→帧表） | 把「每块秒数」换算成真实分块表，面板上直接看块数 |
| `ComfyUIH3ChunkCrossfade` | ComfyUI H3 块间交叉淡化 + 颜色对齐 | 相邻块的重叠区做线性交叉淡化 + 颜色靠拢，压块边界闪烁/色差 |
| `ComfyUIH3ChunkVideoMerge` | ComfyUI H3 分段合并（无损拼接 + 原声回贴） | 按文件名顺序拼接分段 mp4（默认 `-c copy`），整段回贴原音轨。有 `seg_00…seg_15` 输入接各块的 `Filenames` 输出 |

合并用的是 ComfyUI 自带的 ffmpeg（`imageio_ffmpeg`，已确认存在：`ffmpeg-win-x86_64-v9.0.2.exe`）。

> **合并节点的 `seg_00…seg_15` 必须接上**（新版 JSON 已经自动接好）。ComfyUI 是按依赖顺序执行的：合并节点没有任何输入连线时，它会被当成「无依赖节点」**第一个执行**，那时分段还没写盘，就会报「找不到前缀为 chunk_ 的分段」。接上之后它一定排在所有分段落盘之后，并且直接用真实文件路径，不再靠扫目录猜文件名。

---

## 2. 打开工作流后要改的两处

**35 秒版**这两处已经填好你那条片子，直接跑就行；换片子才需要改：

1. **每个「块k 载入」节点**的 `video` —— 选你的源视频。
2. **「ComfyUI H3 分段合并」节点**的 `audio_source` —— 填同一个源视频文件名（音轨从这里整段回贴）。

注意：**换片子要按它的 fps 和宽高比重建 JSON**（`--fps`、`--base-width/--base-height`）。基准分辨率和源片宽高比不一致时会被拉变形——这条片子是 5:4，所以基准用 1120×896，不是默认的 1280×720。

其余不用动。

---

## 3. 链条

```
模型链（共享一份，跨块复用）
  UNETLoader minimax_h3_hybrid_fl2va_ref2va_b25-49-int8
    → MiniMaxH3SigmaShift 12/3
    → ModelAttentionBackend（默认 pytorch attention）
    → MiniMaxLowVRAMAttention head_chunks=4
    → MiniMaxChunkFeedForward chunks=4 / seq_threshold=4352
    → LoRA turbo_4step @0.7
    → LoRA minimax_h3_lms_v1.0_r64 @1.0

每一块（块 0…块 N-1）
  VHS_LoadVideoFFmpeg（start_time = 块起点, frame_load_cap = 本块帧数, force_rate=24）
    → ImageResizeKJv2 1280×720 lanczos（采样基准分辨率，0.92MP，在 MAX_PIXELS 内）
    → GetImageSize → ComfyMathExpression 帧数向下对齐 17k+5
    → ImageFromBatch（本块引导帧）
    → EmptyMiniMaxH3LatentAV（宽/高/长度全部由上面驱动）
    → MiniMaxH3AddGuide frame_idx=0（修复入口：原片当 keyframes，模型整段重采样）
    → CFGGuider cfg=1 → SamplerCustomAdvanced（euler / 8 步 / denoise=1.0）
    → LTXVSeparateAVLatent 取 video_latent
    → MiniMaxH3LatentUpscaleWithModel → 2560×1440（h3_upscaler_lms_v0.1_fp32）
    → VAEDecode（int8 VAE，本块解完就写盘、张量随即释放）
    → ComfyUIH3ChunkCrossfade（用上一块尾帧淡化本块开头 + 颜色对齐）
    → VHS_VideoCombine 写 H3VSR/chunk_0k.mp4

终点
  ComfyUIH3ChunkVideoMerge：chunk_00…chunk_0N 无损拼接 → H3VSR/final_2K.mp4 + 原声
```

要点：**收益全在「逐块解码 + 逐块写盘」**。H3 的解码输出是 fp32 的整块缓冲（`comfy/ldm/minimax/vae.py` 的 `decode_temporal`：`torch.empty(..., dtype=torch.float32, device=intermediate_device())`，解码分片会流出显存，所以显存只吃一个内部 clip，但**整块的帧会落到内存**）。35s 全片一次解码 = 877 帧 × 1680×1344 × 3 × 4B ≈ **17.7GB**，2K（2560×1440）全片更是 ≈ 37GB，加上常驻的 48GB 权重就顶穿 62GB 了。分块之后每块只驻 260 帧 ≈ 7.0GB，写盘即释放。

---

## 3.5 清晰度：原工作流 vs 分块版（实测对比）

拿你上传的 `MiniMax+H3+老视频修复+LMS.json` 逐条比，分块版更糊的原因按影响排序：

1. **原工作流没有 latent 放大**（它的节点里没有任何 `Upscale`），输出就是采样分辨率 1344×768 —— 细节是模型在 1.03MP 上真采样出来的。分块版多一步 `MiniMaxH3LatentUpscaleWithModel` 把 latent ×2 再解码，而这个放大模型在 LMS 流程里的本职是「放大 latent，然后再重采样」的**前置**步骤；不补采样就等于只插值、不生成细节 → 2K 看着软。
2. **crf**：原工作流 `crf 12`，分块版原来 `crf 18`。同一条片子取 2 秒实测（对近无损参考）：crf 12 → SSIM **0.9938** / 1.73MB；crf 18 → SSIM **0.9872** / 0.89MB。合并是 `-c copy` 无损拼接，所以成片质量 = 分段 crf。生成脚本默认已改成 **12**。
3. **采样基准像素预算**：原 1344×768 = 1.032MP（正好 MAX_PIXELS）；1280×720 = 0.922MP；1120×896 = 1.004MP。
4. **画幅比**：那条片子是 5:4，1280×720 + `keep_proportion=resize` 会横向拉成 16:9（90s 版和旧的 35s 版如此）；35s 版已按 5:4。
5. 次要：`pytorch attention`（原用 `comfy kitchen attention`，数学等价）；交叉淡化 + 颜色对齐只在重叠区和整体色调上略微压平。

**补采样版**的每块链条（`H3老视频修复_35s_4块_补采样.json`）：

```
块k 采样（8 步 denoise=1，基准 1120×896）
  → latent → 2K（1680×1344，AV latent 保持嵌套、音频原样透传）
  → AddGuide（2K 引导）：正/负都接同一份，frame_idx=0，VAE 现场把引导帧编到 2K
  → 补采样调度（simple / 2 步 / denoise 0.30）+ guider(cfg 1) + euler + 独立种子 667
  → 分离视频 latent → VAEDecode → 交叉淡化 → 写分段
```

为什么放大要在「分离」之前：`MiniMaxH3AddGuide` 明确只接受 **AV 嵌套 latent**（单视频 latent 会被它 `raise`），而且放大节点对音频张量是透传的。引导帧不用另缩到 2K——AddGuide 内部会按 latent 尺寸 `_resize`。

调参（在 UI 上就能改）：「块k 补采样调度」节点的 `denoise`（0.3 保守；0.4–0.5 细节更多但更容易偏离原片、块间更容易漂）、`steps`（2 步起步，4 步更狠）。脚本侧：`--refine-steps`、`--refine-denoise`、`--no-refine`。

代价：补采样的 token 数是基准的 ~4 倍（面积 ×2 的平方），2 步 ≈ 基准 4.5 步的量 → **每块耗时约 +55%**（4 块粗估 20–50 分钟）。内存不增（2K latent 才 ~55MB，解码缓冲不变）。

想要真 ×2（2240×1792）又保持 4 块：内存峰值会到 ≈66.7GB（>物理 62GB），要么 `--chunk-seconds 5`（8 块，峰值 ≈58GB），要么接受分页。

---


## 4. 分块参数（改这些要重新生成 JSON）

用生成脚本重跑，参数全在里面：

```powershell
& 'E:\Comfy-Desktop\ComfyUI-Installs\ComfyUI\ComfyUI\.venv\Scripts\python.exe' `
  'ComfyUI-H3-Chunk-Merge\build_chunk_workflow.py' `
  --duration 35.08 --chunk-seconds 10 --overlap-seconds 1 --fps 25 `
  --base-width 1120 --base-height 896 --upscale-factor 1.5 --target-multiple 16 `
  --steps 8 --cfg 1.0 --seed 666 `
  --video '金渤瀚公司开业 00_00_00-00_00_35.mp4' `
  --attention "pytorch attention" `
  --color-strength 0.35 --color-clamp 0.12 --crf 12 `
  --refine-steps 2 --refine-denoise 0.30 `
  --prefix 'H3VSR35R/chunk_' --output-name 'H3VSR35R/final_2K' `
  --out 'H3老视频修复_35s_4块_补采样.json'
```

去掉 `--refine-steps` 那行、加 `--no-refine`、前缀换回 `H3VSR35/`，就是「放大完直接解码」的 `H3老视频修复_35s_4块.json`。

35 秒版算出来是 **877 帧 → 4 块**（每块 260 帧、重叠 25 帧、推进 235 帧），起点 0 / 9.4 / 18.8 / 28.2 秒，最后一块取 172 帧、向下对齐到 158 帧，末尾舍弃 14 帧（0.56s），合并 `-shortest` 把音轨对齐。

其他可用开关：`--compare`（每块额外输出「原片/修复」上下对比视频，前缀 `cmp_`，多占一份解码后的图像）、`--no-color-match`（关块间颜色对齐，省一点内存）、`--no-preview-override`（不插 `ModelPreviewOverrideKJ`，预览就不走 tiny VAE）、`--steps 4`（更快）、`--upscaler`（换放大权重）。

**当前默认（90s / 每块 10s / 重叠 1s / 24fps）算出来是 10 块，不是 9 块**：H3 的时间网格是 `5+17m` 帧，10s=240 帧会被对齐到 243 帧，重叠 24 帧 → 每块净推进 219 帧（9.1s），2160 帧 → 10 块。面板上那个「分块规划」节点会把这张表打出来，包括每块的 `start_time` 和取帧数。

末尾可能因网格向下对齐舍弃 ≤16 帧（约 0.67s），合并时 `-shortest` 会把音轨对齐到视频长度。

---

## 5. 显存 / 内存预算（62GB 物理内存）

常驻权重（都在内存里逐层搬运，进不了 12GB 显存）：

| 件 | 文件 | 大小 |
|---|---|---|
| 基座 | `minimax_h3_hybrid_fl2va_ref2va_b25-49-int8` | 20.0GB |
| 文本编码器 | `qwen3vl_32b_minimax_h3_int8_convrot` | 25.3GB |
| 视频 VAE | `minimax_h3_video_vae_int8_convrot` | 2.6GB |
| 合计 | | **≈ 47.9GB** |

每块的图像缓冲（fp32 解码缓冲 + 交叉淡化的 fp16 工作副本）：

| 配置 | 每块帧数 | 目标分辨率 | 解码 fp32 | fp16 副本 | 峰值合计 |
|---|---|---|---|---|---|
| **5 块版（真 2K，×2）** | 209 | 2240×1792 | 10.1GB | 5.0GB | ≈ **63.0GB** △ 顶格（64GB 标称可用，物理 62GB 会分页一点） |
| **5 块版改成 ×1.5** | 209 | 1680×1344 | 5.7GB | 2.8GB | **≈ 56.4GB ✓** |
| 4 块版（×1.5） | 260 | 1680×1344 | 7.0GB | 3.5GB | ≈ 58.4GB ✓ |
| 4 块版改成 ×2 | 260 | 2240×1792 | 12.5GB | 6.3GB | ≈ 66.7GB ✗ 顶穿 |
| 90s 版（×2） | 243 | 2560×1440 | 10.8GB | 5.4GB | ≈ 64.0GB △ 边界 |

内存顶不住时的降档顺序（保块数优先动第一个）：`--upscale-factor 1.5` → `--chunk-seconds` 调小（块数增多、每块变小）→ `--no-color-match` → `--no-refine`。

**预览**：`--no-preview-override` 之后工作流里没有 `ModelPreviewOverrideKJ`，采样时的预览就回到 int8 视频 VAE（每步多一次解码，显存/耗时都吃亏）。要彻底不预览：前端 Settings → Execution → Preview Method 选 `none`（或服务器加 `--disable-preview`）。对比视频本来就没接（`--compare` 才会加 `ImageConcatMulti` + 第二个 Video Combine）。

补充：`qwen3vl_32b_minimax_h3_nvfp4_awq`（14.6GB，省 10.7GB）**在 3060 上用不了**——`comfy.model_management.supports_nvfp4_compute()` 要求计算能力 ≥ 10（Blackwell），3060 是 8.6，nvfp4 会被直接 disable。

显存侧：`ModelAttentionBackend pytorch attention` + `MiniMaxLowVRAMAttention head_chunks=4` + `MiniMaxChunkFeedForward chunks=4/seq_threshold=4352`；解码分片会流出显存，所以显存峰值主要是「当前层 + 一个内部解码 clip」。

耗时：每块 8 步（turbo@0.7），粗估 3–8 分钟，4 块 ≈ **12–32 分钟**；10 块 ≈ 40–80 分钟。想更快 `--steps 4`；`comfy kitchen attention` 在 Turing 上不一定支持，报错就换回 pytorch。

---

## 6. 测试顺序建议

先用 **20 秒源片 + `--chunk-seconds 5`** 跑一遍（4 块），确认：

1. 分块规划节点显示的块数/时间对得上；
2. 每块的 `chunk_0k.mp4` 都正常；
3. 合并节点的报告显示分段数和成片大小；
4. 块边界不明显闪烁（闪烁就加大 `--overlap-seconds` 到 1.5，或 `--color-strength` 到 0.5）。

没问题再上 90 秒。

---

## 7. 已知的坑

- **报「在 …\output\H3VSR 里找不到前缀为 “chunk_” 的分段」**：合并节点跑太早（没接 `seg_` 线），不是目录问题。用新版 JSON（合并节点已接好：35s 版 4 条、90s 版 10 条），并确保 `custom_nodes` 里是新版 `nodes.py`，然后**重启 ComfyUI**。分段目录不用手工建，`Video Combine` 会自己创建。
- 没接线时节点会退化成「扫目录」（递归扫），报错信息会列出目录里现有的文件名，方便看出是残留还是没跑出来。
- 自检脚本：`python ComfyUI-H3-Chunk-Merge\check_workflow.py [工作流.json]` —— 核对 JSON 的 `inputs`/`widgets_values` 与节点定义的顺序、数量是否一致；`smoke_test.py` 测节点逻辑和 ffmpeg 端到端；`validate_workflow.py` 转 API 并 `POST /prompt`（通过后自动从队列删掉测试任务）。改了 `nodes.py` 之后建议三个都跑一遍。

- **中文路径 + ffmpeg**：Windows 上 Python 默认按 GBK 解码子进程 stderr，ffmpeg 日志里带中文文件名就会抛 `UnicodeDecodeError`，合并节点直接崩。已在 `nodes.py` 里显式 `encoding="utf-8", errors="replace"`（冒烟测试用的就是你那条中文文件名的片子验证过）。
- 交叉淡化节点已改成 **fp16 分片**处理（30 帧 1920×1200 与整批 fp32 参考实现比对，最大偏差 0.0011；尾帧是独立副本、不拖住整块内存；不改写输入张量）。旧写法在 2K 长块上要 3 份整批 fp32，正是 64GB 顶穿的主因。
- `--preview-override`（默认开）会把原工作流里的 `ModelPreviewOverrideKJ`（tiny VAE `taeh3` + 预览限宽 1024）接回模型链，采样时预览不再用 int8 VAE 吃显存。
- `h3_upscaler_lms_v0.1_fp32.safetensors` 若被 `LatentUpscaleModelLoader` 判型失败，换成 `minimax_h3_latent_upscaler_3d_fp16.safetensors`（改 `--upscaler`；两个权重的张量键都已确认能被原生判型）。
- `XiantuVSRDecodeStreamSave` 这个流式解码节点**只认 RelayVSR Flash 解码器**，明确拒绝 H3 原生 VAE，所以没用它。
- `MMH3SplitUpscale` 是「同分辨率分块重采样」，不是放大；块间锚定做得比本工作流更细（motion/identity 锚 + 颜色钉源 + seam polish）。如果块边界仍不稳，可以把它换上：`EmptyMiniMaxH3LatentAV(整片) → AddGuide(整片) → MMH3SplitUpscale`，然后仍然按块解码写盘。
- `ImageConcatMulti` 是**空间**拼接，别拿来接分段；本工作流的段间衔接在像素级由交叉淡化完成，最终合并由 ffmpeg 完成。
