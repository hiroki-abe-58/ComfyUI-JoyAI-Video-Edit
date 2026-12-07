# JoyAI-Video-Edit 1.1 reference-image smoke test

On 2026-12-08 JST, the integration loaded the 1.1 checkpoint and completed one 48-frame reference-image character
replacement job on an RTX 5090. All 48 RGB output PNGs decoded at 840x480; the worker unloaded cleanly. No loading
exception, CUDA OOM, memory-guard stop or CUDA-graph capture failure was observed in this run.

**Visual limitation:** inspection of frames 1, 24 and 48 shows the man on the left replaced with a yellow cartoon
character, with the dining scene and broad hand/utensil positions retained. However, the output has a green tuft,
different eyes and a different body design from the supplied Nailong image. Other people's faces are also stylized.
This supports loading and end-to-end reference-conditioned execution, **not faithful character identity or unchanged
backgrounds**. No no-reference ablation, quantitative motion benchmark or human quality study was performed.

## Reproduce the tested setup

| Item | Actual run |
|---|---|
| Integration runtime code | `9544653abeab2594139aa6e8f2956ecf1a94c165` (additional model-free tests in `83e068f`) |
| Upstream runtime | `ca17e1d1030f454cb98b0ed549b4d31a60139ceb`, clean checkout; not current upstream main |
| Host | Windows 11 build 26300.9974; 64 GB RAM; automatic pagefile, observed commit limit 111.391 GiB |
| WSL | 3.0.5.0; running kernel `6.18.58.1-microsoft-standard-WSL2`; dedicated Ubuntu distro |
| GPU | RTX 5090, 32607 MiB reported; driver 610.88 |
| ComfyUI | v0.38.0; Python 3.12.13; host launched with `--cpu`, worker uses CUDA |
| Worker | Python 3.10.21, torch 2.9.1+cu128, transformers 4.57.6, diffusers 0.36.0, SageAttention 2.2.0 |
| Placement | This integration's existing `joyai_lowram` loaders; FP8 image/text blocks, low-VRAM placement, resident pinned text-encoder weights, CUDA graphs |
| Other weights | Existing VAE and MiMo-VL-7B-RL-2508 from the original setup; no weight or dependency upgrade apart from the DiT |
| Job | 48 frames at 24 fps, source 1280x720, output 840x480, seed 42, 2 steps, 8 temporal ids; raw prompt, prompt enhancement and detector gates off |

Checkpoint: [`dit/joyai_video_edit_dit_1101_face++.pth`](https://huggingface.co/jdopensource/JoyAI-Video-Edit/blob/a70fc34d8dd8609cb25f458b2f48bb48b3c2fac6/dit/joyai_video_edit_dit_1101_face%2B%2B.pth),
HF revision `a70fc34d8dd8609cb25f458b2f48bb48b3c2fac6`, 32,527,642,399 bytes.
SHA-256 `6671c85b641195cb2adbab7db4514297d41118a2a186b021a67c7063fea78da6` matched on Windows and after staging into WSL.

Use the first 48 decoded RGB frames of upstream [`assets/input.mp4`](https://github.com/jd-opensource/JoyAI-Video-Edit/blob/ca17e1d1030f454cb98b0ed549b4d31a60139ceb/assets/input.mp4)
and [`deploy/rv2v_reference/nailong.png`](https://github.com/jd-opensource/JoyAI-Video-Edit/blob/ca17e1d1030f454cb98b0ed549b4d31a60139ceb/deploy/rv2v_reference/nailong.png).
The clip was losslessly encoded as RGB PNG-in-MOV without audio, and all decoded RGB bytes matched the original 48 frames.
These are upstream public example assets, not private user media.

Prompt:

> Replace the man on the left in the black T-shirt with the yellow cartoon character from the reference image. Preserve his movements and keep the other people, table and background unchanged.

Register a dedicated runtime named `joyai-11-rtx5090`, pointing `dit_ckpt` at the verified 1.1 file and preserving the
normal guard settings. Put the clip in ComfyUI/input as `upstream_first48_rgb.mov` and the reference as
`upstream_nailong.png`. Submit the [API workflow](validation-1.1/workflow.json) to a dedicated ComfyUI instance.
It connects LoadImage to the optional reference input, saves all frames, and runs Unload after the edit.
The existing `scripts/gpu_e2e.py --workflow-json` harness accepts this graph.

## Measured results

| Measurement | Observed value |
|---|---|
| Worker load, including warmup (existing kernel cache) | 69.823 s; FP8 installed in all 40 image and all 40 text blocks |
| Reference-conditioned engine session | 4.797 s; first output at 3.004 s |
| Worker job, including input/output files | 5.741 s |
| Whole ComfyUI workflow | 79.99 s, including load, generation, PNG saving and unload |
| Output | 48/48 RGB frames; reference flag true; log reports `ref_tokens=960` |
| PyTorch job peak allocated / end reserved | 22.947 GiB / 24.625 GiB; not total device memory |
| Worker process peak RSS (`VmHWM`) | 29.330 GiB; not total Windows commit |
| Windows commit | 19.024 GiB at load admission; highest recorded snapshot 74.648 / 111.391 GiB (67.014%), immediately before unload |
| Unload | Clean exit, zero owned processes remaining; immediate commit 49.266 GiB while WSL retained memory |

The 5-second nominal sampler saw a lower commit peak (71.197 GiB) and 24461 MiB device usage; it missed part of the
short generation. The 74.648 GiB figure includes the node's unload snapshot and is an **observed lower bound**, not a
continuously measured maximum. Device usage also includes other host GPU users. The usual 65 GiB load-headroom rule,
90% admission cap and 95% running-stop threshold were retained. Copying the checkpoint initially left WSL memory
above load admission; waiting for normal WSL reclamation cleared it without changing guards or stopping other apps.

This uses the integration's existing low-host-RAM placement, **not validation of the separate proposed upstream loader
PR** or an unmodified official-loader run. One short clip does not establish long-video stability, all reference inputs,
other GPUs or benchmark throughput. The fixed seed does not make model output bitwise repeatable.

## Evidence and implementation checks

- [Machine-readable selected results and hashes](validation-1.1/result.json)
- [Two-second H.264 viewing copy](validation-1.1/output.mp4) (lossy; original output was RGB PNG)
- Original PNG examples: [frame 1](validation-1.1/frame-001.png), [frame 24](validation-1.1/frame-024.png), [frame 48](validation-1.1/frame-048.png)
- Model-free tests: focused 58 passed; full suite 186 passed / 2 process-liveness failures in the Windows sandbox,
  followed by both passing outside it; added API-boundary/admission tests 28 passed / 1 symlink-creation skip.
  Ruff passed. These are local results, not CI results and not model-quality tests.
- Independent code review found no actionable issue; follow-up tests covered actual Engine-to-PIL/reference API
  delivery without weights and refusal before job-file creation under insufficient memory.

Implementation, tests and this report were prepared with AI assistance (Codex, including an independent agent review).
The GPU results above came from actual local hardware execution. Visual observations are AI inspection of the stated
frames, not a human quality rating.
