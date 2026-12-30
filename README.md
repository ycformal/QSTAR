# QSTAR

Run from this folder in the model’s QSTAR or vidagent environment with data in `../vidagent/dataset/`. Use a fresh output directory for each run. Accuracy prints automatically.

## QSTAR

Choose a script from the table. For example, run `python main_internvl78b.py --out_dir runs/nextqa-78b`.

| Dataset | InternVL3.5-38B | InternVL3-78B | LLaVA-Video-72B-Qwen2 | Qwen2.5-VL-72B |
| --- | --- | --- | --- | --- |
| NeXT-QA (`nextqa`) | `main.py` | `main_internvl78b.py` | `main_qwen.py` | `main_qwenvl.py` |
| EgoSchema (`egoschema`) | `main_ego.py` | `main_ego_internvl78b.py` | `main_ego_qwen.py` | `main_ego_qwenvl.py` |
| LongVideoBench (`lvb`) | `main_lvbench.py` | `main_lvbench_internvl78b.py` | `main_lvbench_qwen.py` | `main_lvbench_qwenvl.py` |
| MLVU (`mlvu`) | `main_mlvu.py` | `main_mlvu_internvl78b.py` | `main_mlvu_qwen.py` | `main_mlvu_qwenvl.py` |
| Video-MME (`videomme`) | `main_mme.py` | `main_mme_internvl78b.py` | `main_mme_qwen.py` | `main_mme_qwenvl.py` |

For Video-MME with subtitles, add `--use_subtitle` and choose a separate `--out_dir`.

## Direct VLM baselines

Use any dataset key above and any model below. Set `--model all` to run all 11. Video-MME runs both subtitle conditions.

```bash
python vlm.py --dataset nextqa --model LLaVA-NeXT-Video-7B --out_dir runs/nextqa-llava
```

- `LLaVA-NeXT-Video-7B`, `LLaVA-NeXT-Video-34B`, `VideoLLaMA3-7B`
- `LLaVA-Video-7B-Qwen2`, `LLaVA-Video-72B-Qwen2`
- `Qwen2.5-VL-7B`, `Qwen2.5-VL-32B`, `Qwen2.5-VL-72B`
- `InternVL3.5-8B`, `InternVL3.5-38B`, `InternVL3-78B`
