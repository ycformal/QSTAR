import os
import math
from typing import List, Tuple, Dict

import json
import hashlib

import numpy as np
import torch
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode
from decord import VideoReader, cpu
from PIL import Image
import pandas as pd
from tqdm import tqdm
import argparse
from pathlib import Path
from qstar_config import CONFIG
import re

from collections import OrderedDict
import threading

from transformers import AutoModel, AutoTokenizer
from conversation import get_conv_template

# Optional dep (used by Code-1-style least-squares)
try:
    from scipy.optimize import minimize_scalar
except Exception:
    minimize_scalar = None

# --- semantic packages (NO hard-coded stopword list in your code) ---
try:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as _EN_STOPWORDS
    _EN_STOPWORDS = set(_EN_STOPWORDS)
except Exception:
    _EN_STOPWORDS = set()

try:
    # contains "no/not/never/..." etc. (we keep negations as meaningful)
    from nltk.sentiment.util import NEGATION_RE as _NEGATION_RE
except Exception:
    _NEGATION_RE = re.compile(r"$^")  # matches nothing


# ============================================================
# Fast VideoReader cache (reduces long-video latency massively)
# ============================================================

class _VideoReaderCache:
    """
    LRU cache of decord.VideoReader objects + metadata.
    Big win: long videos stop paying repeated open/seek/fps probing costs.
    """
    def __init__(self, max_items: int = 8, num_threads: int = None):
        self.max_items = int(max_items)
        if num_threads is None:
            num_threads = int(os.environ.get("DECORD_NUM_THREADS", "4"))
        self.num_threads = max(1, int(num_threads))

        self._lock = threading.Lock()
        self._cache = OrderedDict()  # path -> dict(vr, total, fps, duration)

    def get(self, video_path: str) -> Dict:
        video_path = str(video_path)

        with self._lock:
            item = self._cache.get(video_path, None)
            if item is not None:
                self._cache.move_to_end(video_path)
                return item

            vr = VideoReader(video_path, ctx=cpu(0), num_threads=self.num_threads)
            total = int(len(vr))
            fps = float(vr.get_avg_fps()) if total > 0 else 30.0
            if fps <= 0 or math.isnan(fps):
                fps = 30.0
            duration = (total / fps) if total > 0 else 0.0

            item = {"vr": vr, "total": total, "fps": fps, "duration": duration}
            self._cache[video_path] = item
            self._cache.move_to_end(video_path)

            while len(self._cache) > self.max_items:
                _, old = self._cache.popitem(last=False)
                try:
                    del old["vr"]
                except Exception:
                    pass

            return item


VR_CACHE = _VideoReaderCache(
    max_items=int(os.environ.get("VR_CACHE_SIZE", "8")),
    num_threads=int(os.environ.get("DECORD_NUM_THREADS", "4")),
)


# ============================================================
# 0. GLOBAL CONFIG
# ============================================================

DTYPE = torch.bfloat16

# Layers you identified as crucial (kept; TAM ignores but call-site keeps same)
IMPORTANT_LAYERS = CONFIG["important_layers"]
LAYERS_PER_FORWARD = CONFIG["layers_per_forward"]

# EM hyperparameters
EM_MAX_ITERS = CONFIG["max_iterations"]
EM_KL_TOL = CONFIG["tau"]
EPS = CONFIG["eps"]

DEFAULT_NUM_QA_FRAMES = CONFIG["frames_per_iteration"]

# --- TAM-related caps ---
TAM_MAX_NEW_TOKENS = CONFIG["tam_max_new_tokens"]
TAM_MAX_ANSWER_TOKENS_FOR_SALIENCY = CONFIG["tam_max_answer_tokens_for_saliency"]
TAM_RGF_KERNEL = CONFIG["tam_rgf_kernel"]


# ============================================================
# 1. InternVL3.5-38B wrapper (matching your working style)
# ============================================================

class InternVL3538B:
    def __init__(self):
        path = 'OpenGVLab/InternVL3_5-38B'
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        print(f"Loading InternVL3.5-38B from {path} onto {self.device} ...")
        # NOTE: device_map='auto', NO .to(self.device); matches your working code.
        self.model = AutoModel.from_pretrained(
            path,
            torch_dtype=DTYPE,
            low_cpu_mem_usage=True,
            use_flash_attn=True,
            trust_remote_code=True,
            device_map='auto' if self.device == 'cuda' else None,
        ).eval()

        self.tokenizer = AutoTokenizer.from_pretrained(
            path, trust_remote_code=True, use_fast=False
        )
        self.generation_config = dict(max_new_tokens=CONFIG["qa_max_new_tokens"], do_sample=False, temperature=0.0)

        # cache transforms by input_size
        self._transform_cache: Dict[int, T.Compose] = {}


    # --------------------- image / video preprocessing ---------------------

    def build_transform(self, input_size):
        if int(input_size) in self._transform_cache:
            return self._transform_cache[int(input_size)]

        IMAGENET_MEAN = (0.485, 0.456, 0.406)
        IMAGENET_STD = (0.229, 0.224, 0.225)

        transform = T.Compose([
            T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
            T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])
        self._transform_cache[int(input_size)] = transform
        return transform

    def find_closest_aspect_ratio(self, aspect_ratio, target_ratios, width, height, image_size):
        best_ratio_diff = float('inf')
        best_ratio = (1, 1)
        area = width * height
        for ratio in target_ratios:
            target_aspect_ratio = ratio[0] / ratio[1]
            ratio_diff = abs(aspect_ratio - target_aspect_ratio)
            if ratio_diff < best_ratio_diff:
                best_ratio_diff = ratio_diff
                best_ratio = ratio
            elif ratio_diff == best_ratio_diff:
                if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                    best_ratio = ratio
        return best_ratio

    def dynamic_preprocess(self, image, min_num=1, max_num=12, image_size=336, use_thumbnail=False):
        # FAST PATH when max_num == 1
        if int(min_num) == 1 and int(max_num) == 1:
            return [image.resize((image_size, image_size))]

        orig_width, orig_height = image.size
        aspect_ratio = orig_width / orig_height

        target_ratios = set(
            (i, j)
            for n in range(min_num, max_num + 1)
            for i in range(1, n + 1)
            for j in range(1, n + 1)
            if i * j <= max_num and i * j >= min_num
        )
        target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

        target_aspect_ratio = self.find_closest_aspect_ratio(
            aspect_ratio, target_ratios, orig_width, orig_height, image_size
        )

        target_width = image_size * target_aspect_ratio[0]
        target_height = image_size * target_aspect_ratio[1]
        blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

        resized_img = image.resize((target_width, target_height))
        processed_images = []
        for i in range(blocks):
            box = (
                (i % (target_width // image_size)) * image_size,
                (i // (target_width // image_size)) * image_size,
                ((i % (target_width // image_size)) + 1) * image_size,
                ((i // (target_width // image_size)) + 1) * image_size
            )
            split_img = resized_img.crop(box)
            processed_images.append(split_img)
        assert len(processed_images) == blocks

        if use_thumbnail and len(processed_images) != 1:
            thumbnail_img = image.resize((image_size, image_size))
            processed_images.append(thumbnail_img)
        return processed_images

    def load_video(self, video_path, frame_indices, input_size=448, max_num=1):
        """
        SPEEDUP:
          - reuse VideoReader from VR_CACHE
          - decode in one shot via vr.get_batch(indices)
        """
        meta = VR_CACHE.get(video_path)
        vr = meta["vr"]
        total = meta["total"]
        if total <= 0:
            return torch.empty((0, 3, input_size, input_size)), []

        idxs = [int(i) for i in frame_indices]
        idxs = [min(max(i, 0), total - 1) for i in idxs]

        frames = vr.get_batch(idxs).asnumpy()  # (B, H, W, 3)

        pixel_values_list, num_patches_list = [], []
        transform = self.build_transform(input_size=input_size)

        for arr in frames:
            img = Image.fromarray(arr).convert('RGB')
            img_tiles = self.dynamic_preprocess(
                img, image_size=input_size, use_thumbnail=True, max_num=max_num
            )
            pixel_values = [transform(tile) for tile in img_tiles]
            pixel_values = torch.stack(pixel_values, dim=0)
            num_patches_list.append(pixel_values.shape[0])
            pixel_values_list.append(pixel_values)

        pixel_values = (
            torch.cat(pixel_values_list, dim=0)
            if len(pixel_values_list) > 0
            else torch.empty((0, 3, input_size, input_size))
        )
        return pixel_values, num_patches_list

    def get_video_duration(self, video_path: str) -> float:
        return float(VR_CACHE.get(video_path)["duration"])

    def get_video_fps(self, video_path: str) -> float:
        return float(VR_CACHE.get(video_path)["fps"])

    def get_answer(self, video_path: str, query: str, frame_indices: List[int], duration: float, frame_times: List[float]) -> str:
        pixel_values, num_patches_list = self.load_video(
            video_path, frame_indices, input_size=448, max_num=1
        )
        pixel_values = pixel_values.to(DTYPE).to(self.device)

        video_prefix = ''.join([f'Frame{i+1}: <image>\n' for i in range(len(num_patches_list))])
        time_hint = (
            f"The clip is {duration:.2f}s long; "
            f"frames were sampled at times: {', '.join(f'{t:.2f}s' for t in frame_times)}.\n"
        )
        full_question = video_prefix + time_hint + query

        response, history = self.model.chat(
            self.tokenizer,
            pixel_values,
            full_question,
            self.generation_config,
            num_patches_list=num_patches_list,
            history=None,
            return_history=True,
        )
        return response


# ============================================================
# 2. Frame sampling helpers
# ============================================================

def get_candidate_frame_indices_2fps(video_path: str) -> List[int]:
    meta = VR_CACHE.get(video_path)
    total = meta["total"]
    fps = meta["fps"]

    if total <= 0:
        return []

    step = int(round(fps / 2.0))
    step = max(step, 1)

    indices = list(range(0, total, step))
    if len(indices) == 0:
        indices = [0]

    if indices[-1] != total - 1:
        indices.append(total - 1)

    return indices


# ============================================================
# 4. TAM helpers (minimal, self-contained)
# ============================================================

def _get_lm_base_model(lm):
    base = getattr(lm, "model", None)
    if base is None:
        base = getattr(lm, "transformer", None)
    if base is None:
        base = lm
    return base


def _unpack_base_out(out):
    if hasattr(out, "last_hidden_state"):
        h = out.last_hidden_state
        past = out.past_key_values if hasattr(out, "past_key_values") else None
        return h, past
    if isinstance(out, (tuple, list)) and len(out) >= 2:
        return out[0], out[1]
    if isinstance(out, (tuple, list)) and len(out) == 1:
        return out[0], None
    raise RuntimeError("Cannot unpack base model output.")


@torch.no_grad()
def _greedy_decode_with_features(
    tokenizer,
    base_model,
    lm_head,
    past_key_values,
    next_logits,
    attention_mask,
    max_new_tokens: int,
    cap_tokens: int,
):
    device = next_logits.device
    head_dtype = lm_head.weight.dtype

    gen_ids: List[int] = []
    Fa_list: List[torch.Tensor] = []
    cur_attn = attention_mask

    for _ in range(int(max_new_tokens)):
        next_id = int(torch.argmax(next_logits, dim=-1).item())
        if tokenizer.eos_token_id is not None and next_id == int(tokenizer.eos_token_id):
            break

        gen_ids.append(next_id)

        in_ids = torch.tensor([[next_id]], device=device, dtype=torch.long)
        cur_attn = torch.cat(
            [cur_attn, torch.ones((1, 1), device=device, dtype=cur_attn.dtype)],
            dim=1
        )

        out = base_model(
            input_ids=in_ids,
            attention_mask=cur_attn,
            past_key_values=past_key_values,
            use_cache=True,
            return_dict=True,
        )
        h_new, past_key_values = _unpack_base_out(out)

        h_tok = h_new[:, -1, :]
        Fa_list.append(h_tok.squeeze(0).to(torch.float32))
        next_logits = lm_head(h_tok.to(dtype=head_dtype)).to(torch.float32)

        if len(gen_ids) >= int(cap_tokens):
            break

    Fa = (
        torch.stack(Fa_list, dim=0)
        if len(Fa_list) > 0
        else torch.empty((0, lm_head.weight.shape[1]), device=device, dtype=torch.float32)
    )
    return gen_ids, Fa


def _infer_hw_from_num_tokens(n: int) -> Tuple[int, int]:
    if n <= 0:
        return (1, 1)
    h = int(round(math.sqrt(n)))
    if h * h == n:
        return (h, h)
    h = max(1, int(math.floor(math.sqrt(n))))
    w = int(math.ceil(n / h))
    return (h, w)


def _pad_or_trim_to_hw(x: np.ndarray, h: int, w: int) -> np.ndarray:
    x = x.reshape(-1)
    need = h * w
    if x.size == need:
        return x.reshape(h, w)
    if x.size > need:
        return x[:need].reshape(h, w)
    out = np.zeros((need,), dtype=x.dtype)
    out[:x.size] = x
    return out.reshape(h, w)


def rank_guassian_filter(img, kernel_size=3):
    filtered_img = np.zeros_like(img)
    pad_width = kernel_size // 2
    padded_img = np.pad(img, pad_width, mode='reflect')
    ax = np.array(range(kernel_size ** 2)) - kernel_size ** 2 // 2

    for i in range(pad_width, img.shape[0] + pad_width):
        for j in range(pad_width, img.shape[1] + pad_width):
            window = padded_img[i - pad_width:i + pad_width + 1,
                                j - pad_width:j + pad_width + 1]
            sorted_window = np.sort(window.flatten())
            mean = sorted_window.mean()
            if mean > 0:
                sigma = sorted_window.std() / mean
                sigma = max(float(sigma), 1e-6)
                kernel = np.exp(-(ax**2) / (2 * sigma**2))
                kernel = kernel / np.sum(kernel)
                value = (sorted_window * kernel).sum()
            else:
                value = 0
            filtered_img[i - pad_width, j - pad_width] = value
    return filtered_img


def _least_squares_closed_form(map1: np.ndarray, map2: np.ndarray, eps: float = 1e-8) -> float:
    a = float(np.sum(map1 * map2))
    b = float(np.sum(map2 * map2)) + eps
    s = a / b
    if not np.isfinite(s):
        s = 0.0
    return s


def least_squares(map1, map2):
    if minimize_scalar is None:
        return _least_squares_closed_form(map1, map2, eps=1e-8)

    def diff(x, map1_, map2_):
        return np.sum((map1_ - map2_ * x) ** 2)

    result = minimize_scalar(diff, args=(map1, map2))
    try:
        return float(result.x)
    except Exception:
        return _least_squares_closed_form(map1, map2, eps=1e-8)


def _select_prompt_text_token_positions(tokenizer, input_ids: torch.Tensor, attention_mask: torch.Tensor, img_context_token_id: int) -> torch.Tensor:
    ids = input_ids[0].detach().cpu()
    am = attention_mask[0].detach().cpu()
    L = ids.numel()

    img_pos = torch.nonzero(ids == img_context_token_id, as_tuple=False).squeeze(-1)
    start = int(img_pos.max().item()) + 1 if img_pos.numel() > 0 else 0
    start = max(0, min(start, L - 1))

    pos = torch.arange(start, L, dtype=torch.long)
    pos = pos[am[pos].bool()]

    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])

    keep = []
    for p in pos.tolist():
        tid = int(ids[p].item())
        if tid == img_context_token_id:
            continue
        if tid in special_ids:
            continue
        ts = tokenizer.convert_ids_to_tokens([tid])[0]
        ts_norm = ts.replace("▁", " ").strip()
        if ts_norm.startswith("<") and ts_norm.endswith(">"):
            continue
        if ts_norm == "":
            continue
        keep.append(p)

    if len(keep) == 0:
        keep = [int(pos[-1].item())] if pos.numel() > 0 else [L - 1]
    return torch.tensor(keep, dtype=torch.long)


# ============================================================
# Code-1-style meaningful token selection (spaCy -> sklearn -> fallback)
# ============================================================

def _load_semantic_nlp():
    try:
        import spacy
        try:
            nlp = spacy.load("en_core_web_sm", disable=["ner"])
        except Exception:
            nlp = spacy.blank("en")
        return ("spacy", nlp)
    except Exception:
        try:
            from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
            return ("sklearn", ENGLISH_STOP_WORDS)
        except Exception:
            return (None, None)


def _reconstruct_words_from_tokenizer_pieces(tok_pieces: List[str]) -> List[Tuple[str, List[int]]]:
    words: List[Tuple[str, List[int]]] = []
    cur = ""
    cur_idx: List[int] = []

    def flush():
        nonlocal cur, cur_idx
        if cur_idx:
            words.append((cur, cur_idx))
        cur, cur_idx = "", []

    for i, p in enumerate(tok_pieces):
        is_new = p.startswith("▁") or p.startswith("Ġ") or p.startswith(" ")
        piece = p.lstrip("▁Ġ ")
        if is_new:
            flush()
            cur = piece
            cur_idx = [i]
        else:
            if not cur_idx:
                cur = piece
                cur_idx = [i]
            else:
                cur += piece
                cur_idx.append(i)

    flush()
    return words


def _select_meaningful_answer_token_indices(tokenizer, ans_ids: List[int], answer_text: str) -> List[int]:
    nA = len(ans_ids)
    if nA == 0:
        return []
    if nA <= 3:
        return list(range(nA))

    pieces = tokenizer.convert_ids_to_tokens(ans_ids)
    word_units = _reconstruct_words_from_tokenizer_pieces(pieces)

    backend, nlp_or_stop = _load_semantic_nlp()
    keep_token_indices = set()

    FUNCTION_POS = {"DET", "AUX", "ADP", "PART", "PRON", "CCONJ", "SCONJ"}

    for w_raw, idxs in word_units:
        w = w_raw.replace("▁", " ").replace("Ġ", " ").strip()
        w_clean = re.sub(r"^[^\w]+|[^\w]+$", "", w).strip()
        if w_clean == "":
            continue

        if backend == "spacy":
            nlp = nlp_or_stop
            doc = nlp(w_clean)
            if len(doc) == 0:
                continue
            t = doc[0]

            if getattr(t, "is_space", False) or getattr(t, "is_punct", False):
                continue

            if getattr(t, "pos_", "") == "INTJ":
                for j in idxs:
                    keep_token_indices.add(j)
                continue

            is_stop = bool(getattr(t, "is_stop", False))
            pos = getattr(t, "pos_", "")

            if is_stop and (pos in FUNCTION_POS or pos == ""):
                continue

            for j in idxs:
                keep_token_indices.add(j)

        elif backend == "sklearn":
            stopset = nlp_or_stop
            if w_clean.lower() in stopset:
                continue
            for j in idxs:
                keep_token_indices.add(j)

        else:
            return list(range(nA))

    kept = sorted(keep_token_indices)
    if len(kept) == 0:
        return [nA - 1]
    return kept


# ============================================================
# 4. Per-frame attention scores for given frames (single pass)
# ============================================================

@torch.no_grad()
def compute_frame_attention_scores_for_given_frames(
    internvl: InternVL3538B,
    video_path: str,
    question_with_choices: str,
    duration: float,
    frame_times: List[float],
    frame_indices: List[int],
    target_layers: List[int],
    layers_per_forward: int = 8,
) -> np.ndarray:
    model = internvl.model
    tokenizer = internvl.tokenizer

    lm = model.language_model
    base_model = _get_lm_base_model(lm)
    lm_head = lm.get_output_embeddings()
    head_dtype = lm_head.weight.dtype

    embed_device = lm.get_input_embeddings().weight.device

    pixel_values, num_patches_list = internvl.load_video(
        video_path, frame_indices, input_size=448, max_num=1
    )
    pixel_values = pixel_values.to(DTYPE).to(internvl.device)

    num_frames = len(num_patches_list)

    video_prefix = ''.join([f'Frame{i+1}: <image>\n' for i in range(num_frames)])
    time_hint = (
        f"The clip is {duration:.2f}s long; "
        f"frames were sampled at times: {', '.join(f'{t:.2f}s' for t in frame_times)}.\n"
    )
    base_query = video_prefix + time_hint + question_with_choices

    IMG_START_TOKEN = '<img>'
    IMG_END_TOKEN = '</img>'
    IMG_CONTEXT_TOKEN = '<IMG_CONTEXT>'

    template = get_conv_template(model.template)
    template.system_message = model.system_message
    _ = tokenizer.convert_tokens_to_ids(template.sep.strip())
    template.append_message(template.roles[0], base_query)
    template.append_message(template.roles[1], None)
    base_query = template.get_prompt()

    img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
    model.img_context_token_id = img_context_token_id

    filled_query = base_query
    for num_patches in num_patches_list:
        num_img_tokens_this_frame = model.num_image_token * num_patches
        image_tokens = IMG_START_TOKEN + (IMG_CONTEXT_TOKEN * num_img_tokens_this_frame) + IMG_END_TOKEN
        filled_query = filled_query.replace('<image>', image_tokens, 1)

    model_inputs = tokenizer(filled_query, return_tensors='pt')
    input_ids = model_inputs['input_ids'].to(embed_device)
    attention_mask = model_inputs['attention_mask'].to(embed_device)

    vit_embeds = model.extract_feature(pixel_values).to(embed_device)

    input_embeds = lm.get_input_embeddings()(input_ids)
    B, L, C = input_embeds.shape
    input_embeds_flat = input_embeds.reshape(B * L, C)
    input_ids_flat = input_ids.reshape(B * L)

    selected = (input_ids_flat == img_context_token_id)
    expected_visual_tokens = vit_embeds.shape[0] * vit_embeds.shape[1]
    flat_vis = vit_embeds.reshape(-1, C).to(input_embeds_flat.device)

    if int(selected.sum().item()) != int(expected_visual_tokens):
        limit = min(int(selected.sum().item()), int(expected_visual_tokens))
        selected_idx = torch.nonzero(selected, as_tuple=False).squeeze(-1)[:limit]
        input_embeds_flat[selected_idx] = flat_vis[:limit]
    else:
        input_embeds_flat[selected] = flat_vis

    input_embeds = input_embeds_flat.reshape(B, L, C).to(DTYPE)

    out_prompt = base_model(
        inputs_embeds=input_embeds,
        attention_mask=attention_mask,
        use_cache=True,
        return_dict=True,
    )
    h_prompt, past = _unpack_base_out(out_prompt)

    h_last = h_prompt[:, -1, :]
    next_logits = lm_head(h_last.to(dtype=head_dtype)).to(torch.float32)

    gen_ids, Fa_all = _greedy_decode_with_features(
        tokenizer=tokenizer,
        base_model=base_model,
        lm_head=lm_head,
        past_key_values=past,
        next_logits=next_logits,
        attention_mask=attention_mask,
        max_new_tokens=TAM_MAX_NEW_TOKENS,
        cap_tokens=TAM_MAX_ANSWER_TOKENS_FOR_SALIENCY,
    )

    answer_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    ans_ids: List[int] = []
    Fa_list: List[torch.Tensor] = []
    for tid, feat in zip(gen_ids, Fa_all):
        tid = int(tid)
        if tid in special_ids:
            continue
        ans_ids.append(tid)
        Fa_list.append(feat)
        if len(ans_ids) >= TAM_MAX_ANSWER_TOKENS_FOR_SALIENCY:
            break

    if len(ans_ids) == 0:
        return np.zeros(num_frames, dtype=np.float64)

    Fa = torch.stack(Fa_list, dim=0).to(embed_device)
    nA = len(ans_ids)

    vis_pos = torch.nonzero(input_ids[0] == img_context_token_id, as_tuple=False).squeeze(-1).to(embed_device)
    if vis_pos.numel() == 0:
        return np.zeros(num_frames, dtype=np.float64)

    Fv = h_prompt[0, vis_pos, :].to(torch.float16)

    prompt_pos = _select_prompt_text_token_positions(tokenizer, input_ids, attention_mask, img_context_token_id).to(embed_device)
    prompt_ids_raw = input_ids[0, prompt_pos].detach().cpu().tolist()
    Fp_raw = h_prompt[0, prompt_pos, :].to(torch.float32)

    prompt_ids: List[int] = []
    Fp_list: List[torch.Tensor] = []
    for tid, feat in zip(prompt_ids_raw, Fp_raw):
        tid = int(tid)
        if tid in special_ids:
            continue
        prompt_ids.append(tid)
        Fp_list.append(feat)

    if len(prompt_ids) == 0:
        prompt_ids = [int(prompt_ids_raw[-1])] if len(prompt_ids_raw) > 0 else [int(input_ids[0, -1].item())]
        Fp_list = [Fp_raw[-1]]

    Fp = torch.stack(Fp_list, dim=0).to(embed_device)
    nP = len(prompt_ids)

    frame_slices = []
    off = 0
    for npatch in num_patches_list:
        cnt = int(model.num_image_token) * int(npatch)
        frame_slices.append((off, off + cnt))
        off += cnt
    nv = min(off, int(Fv.shape[0]))

    tokens_per_frame = int(frame_slices[0][1] - frame_slices[0][0]) if len(frame_slices) > 0 else 1
    grid_h, grid_w = _infer_hw_from_num_tokens(tokens_per_frame)

    selected_answer_token_positions: List[int] = _select_meaningful_answer_token_indices(
        tokenizer=tokenizer,
        ans_ids=ans_ids,
        answer_text=answer_text,
    )

    token_ids_all = prompt_ids + ans_ids
    W = lm_head.weight
    w_all = W[torch.tensor(token_ids_all, device=W.device, dtype=torch.long)].to(embed_device).to(torch.float16)
    A_all = torch.relu(Fv[:nv].to(torch.float16) @ w_all.t()).to(torch.float32)

    prompt_strs = tokenizer.convert_ids_to_tokens(prompt_ids)
    answer_strs = tokenizer.convert_ids_to_tokens(ans_ids)
    txt_all = prompt_strs + answer_strs
    txt_feats_all = torch.cat([Fp.to(torch.float32), Fa.to(torch.float32)], dim=0)

    frame_scalar_sum = np.zeros(num_frames, dtype=np.float64)
    used_tokens = 0
    ans_ids_np = np.array(ans_ids, dtype=np.int64)

    for i in selected_answer_token_positions:
        if i < 0 or i >= nA:
            continue

        vis_token_idx = nP + i
        cls_id = int(ans_ids_np[i])

        img_scores = A_all[:, vis_token_idx].detach().cpu().numpy().astype(np.float64)

        if vis_token_idx > 0:
            cur_w = W[cls_id].to(embed_device).to(torch.float32)
            txt_scores_ctx = torch.relu(txt_feats_all[:vis_token_idx, :] @ cur_w).detach().cpu().numpy().astype(np.float64)

            cur_tok_str = txt_all[vis_token_idx] if vis_token_idx < len(txt_all) else ""
            mask = np.ones((vis_token_idx,), dtype=bool)
            for j in range(vis_token_idx):
                if j < len(txt_all) and txt_all[j] == cur_tok_str:
                    mask[j] = False

            w_ctx = txt_scores_ctx[mask]
            if w_ctx.size > 0 and float(w_ctx.sum()) > EPS:
                w_ctx = w_ctx / (float(w_ctx.sum()) + EPS)
                prev_maps = A_all[:, :vis_token_idx].detach().cpu().numpy().astype(np.float64)
                prev_maps = prev_maps[:, mask]
                interf = (prev_maps * w_ctx.reshape(1, -1)).sum(axis=1)

                s = least_squares(img_scores, interf)
                img_scores = np.clip(img_scores - interf * max(float(s), 0.0), a_min=0.0, a_max=None)

        for fi, (a, b) in enumerate(frame_slices):
            a = int(max(0, min(a, nv)))
            b = int(max(0, min(b, nv)))
            if b <= a:
                continue

            vec = img_scores[a:b]
            m2 = _pad_or_trim_to_hw(vec, grid_h, grid_w)

            if TAM_RGF_KERNEL is not None and int(TAM_RGF_KERNEL) >= 3 and (int(TAM_RGF_KERNEL) % 2 == 1):
                m2 = rank_guassian_filter(m2, kernel_size=int(TAM_RGF_KERNEL))

            m2 = np.maximum(m2, 0.0)
            frame_scalar_sum[fi] += float(m2.mean())

        used_tokens += 1

    if used_tokens <= 0:
        return np.zeros(num_frames, dtype=np.float64)

    frame_scores_raw = frame_scalar_sum / float(used_tokens)
    frame_scores = frame_scores_raw.astype(np.float64)

    del pixel_values, vit_embeds, input_embeds, out_prompt, h_prompt, A_all, Fv, Fp, Fa, txt_feats_all, w_all
    torch.cuda.empty_cache()

    return frame_scores


# ============================================================
# 6. ITS WITHOUT duplicates (true unique)
# ============================================================

def inverse_transform_sampling_no_replacement(
    probs: np.ndarray,
    num_samples: int,
    rng: np.random.RandomState,
) -> List[int]:
    probs = np.asarray(probs, dtype=np.float64)
    N = probs.shape[0]
    K = int(num_samples)

    if N == 0 or K <= 0:
        return []

    total = probs.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("ITS: probs must have positive finite sum.")

    p = probs / total
    cdf = np.cumsum(p)

    if K >= N:
        return list(range(N))

    if K == 1:
        us = np.array([0.5], dtype=np.float64)
    else:
        us = np.linspace(0.0, 1.0, K, endpoint=True)

    picks: List[int] = []
    for u in us:
        if u >= 1.0:
            u = np.nextafter(1.0, 0.0)
        idx = int(np.searchsorted(cdf, u, side="left"))
        if idx >= N:
            idx = N - 1
        picks.append(idx)

    selected: List[int] = []
    seen = set()
    for idx in picks:
        if idx not in seen:
            selected.append(idx)
            seen.add(idx)

    if len(selected) < K:
        remaining = [i for i in range(N) if i not in seen]
        remaining.sort(key=lambda i: (-p[i], i))
        need = K - len(selected)
        selected.extend(remaining[:need])

    return selected


# ============================================================
# 7. EM-style frame selection with raw scores + GPR + ITS
# ============================================================

def rbf_kernel_1d(x1: np.ndarray, x2: np.ndarray, length_scale: float) -> np.ndarray:
    x1 = x1.reshape(-1, 1)
    x2 = x2.reshape(1, -1)
    sqdist = (x1 - x2) ** 2
    return np.exp(-0.5 * sqdist / (length_scale ** 2 + 1e-12))


def gp_regression_1d_mll(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
) -> np.ndarray:
    x_train = np.asarray(x_train, dtype=np.float64).reshape(-1)
    y_train = np.asarray(y_train, dtype=np.float64).reshape(-1)
    x_test  = np.asarray(x_test,  dtype=np.float64).reshape(-1)

    n = x_train.shape[0]
    if n == 0:
        return np.zeros_like(x_test)

    y_mean = y_train.mean()
    y_std  = y_train.std()
    if y_std < 1e-6 or n == 1:
        return np.full_like(x_test, y_mean, dtype=np.float64)

    y0 = (y_train - y_mean) / y_std

    length_scales = np.logspace(*CONFIG["gpr_length_scale_logspace"])
    noise_levels  = np.logspace(*CONFIG["gpr_noise_logspace"])

    best_loglik = -np.inf
    best_alpha = None
    best_L = None

    I = np.eye(n, dtype=np.float64)

    for l in length_scales:
        K = rbf_kernel_1d(x_train, x_train, l)
        for sigma_n in noise_levels:
            try:
                K_noisy = K + (sigma_n ** 2) * I + 1e-8 * I
                L = np.linalg.cholesky(K_noisy)
                v = np.linalg.solve(L, y0)
                alpha = np.linalg.solve(L.T, v)

                loglik = (
                    -0.5 * np.dot(y0, alpha)
                    - np.sum(np.log(np.diag(L)))
                    - 0.5 * n * math.log(2.0 * math.pi)
                )

                if loglik > best_loglik:
                    best_loglik = loglik
                    best_alpha = alpha
                    best_L = L
                    l_opt = l
            except np.linalg.LinAlgError:
                continue

    if best_alpha is None or best_L is None:
        return np.full_like(x_test, y_mean, dtype=np.float64)

    K_s = rbf_kernel_1d(x_test, x_train, l_opt)
    mean0 = K_s @ best_alpha
    y_pred = y_mean + y_std * mean0
    return y_pred


def em_select_frames_with_its_gmm(
    internvl: InternVL3538B,
    video_path: str,
    question_with_choices: str,
    num_frames_for_qa: int,
    target_layers: List[int],
    rng: np.random.RandomState,
    max_iters: int = EM_MAX_ITERS,
    kl_tol: float = EM_KL_TOL,
) -> Tuple[List[int], List[int], np.ndarray, np.ndarray, float, List[float]]:

    candidate_indices = get_candidate_frame_indices_2fps(video_path)
    N = len(candidate_indices)
    if N == 0:
        raise ValueError(f"No frames in {video_path}")

    p = np.ones(N, dtype=np.float64) / N

    known_mask = np.zeros(N, dtype=bool)
    known_scores = np.full(N, np.nan, dtype=np.float64)

    last_scores_all = np.zeros(N, dtype=np.float64)

    max_frame_index = max(candidate_indices)
    time_scale = max_frame_index if max_frame_index > 0 else 1.0

    for it in range(max_iters):
        print(f"\n[EM] Iteration {it}, p: min={p.min():.6f}, max={p.max():.6f}")

        sample_positions = inverse_transform_sampling_no_replacement(p, num_frames_for_qa, rng)
        sample_positions = sorted(sample_positions)
        sample_frame_indices = [candidate_indices[j] for j in sample_positions]

        print(f"[EM] Sampled candidate positions: {sample_positions}")
        print(f"[EM] Sampled frame indices:       {sample_frame_indices}")

        duration = internvl.get_video_duration(video_path)
        fps = internvl.get_video_fps(video_path)
        sample_frame_times = [idx / fps for idx in sample_frame_indices]

        frame_scores_sample = compute_frame_attention_scores_for_given_frames(
            internvl,
            video_path,
            question_with_choices,
            duration,
            sample_frame_times,
            sample_frame_indices,
            target_layers,
            layers_per_forward=LAYERS_PER_FORWARD,
        )

        print("[EM] Sampled frame scores (raw):   " + ", ".join(f"{s:.6f}" for s in frame_scores_sample))

        for k, pos in enumerate(sample_positions):
            known_mask[pos] = True
            known_scores[pos] = float(frame_scores_sample[k])

        if known_scores[known_mask].size == 0:
            raise RuntimeError("[EM] No known scores after sampling — unexpected.")

        x_train = (np.array([candidate_indices[i] for i in range(N) if known_mask[i]], dtype=np.float64) / time_scale)
        y_train = known_scores[known_mask].astype(np.float64)

        y_pred_all = np.empty(N, dtype=np.float64)
        unknown_mask = ~known_mask
        if np.any(unknown_mask):
            x_test = (np.array([candidate_indices[i] for i in range(N) if unknown_mask[i]], dtype=np.float64) / time_scale)
            y_pred_unknown = gp_regression_1d_mll(x_train, y_train, x_test)
            y_pred_all[unknown_mask] = y_pred_unknown
            y_pred_all[known_mask] = known_scores[known_mask]
        else:
            y_pred_all[:] = known_scores[:]

        y_density = np.maximum(y_pred_all, 0.0)
        last_scores_all = y_density.copy()

        total_density = float(y_density.sum())
        if not np.isfinite(total_density) or total_density <= 0.0:
            raise RuntimeError("[EM] Scores collapsed to non-positive total density — bug.")
        p_new = y_density / total_density

        if it > 0:
            kl = float(np.sum(p_new * (np.log(p_new + 1e-12) - np.log(p + 1e-12))))
            print(f"[EM] KL(p_new || p_old) = {kl:.6e}")
            if kl < kl_tol:
                print("[EM] Converged by KL tolerance.")
                p = p_new
                break

        p = p_new

    final_probs = p
    final_positions = inverse_transform_sampling_no_replacement(final_probs, num_frames_for_qa, rng)
    final_positions = sorted(final_positions)
    qa_frame_indices = [candidate_indices[j] for j in final_positions]

    duration = internvl.get_video_duration(video_path)
    fps = internvl.get_video_fps(video_path)
    qa_frame_times = [idx / fps for idx in qa_frame_indices]

    print(f"\n[EM] Number of candidate frames: {N}")
    print(f"[EM] Frames used for QA (positions): {final_positions}")
    print(f"[EM] Frames used for QA (indices):   {qa_frame_indices}\n")

    scores_min = float(last_scores_all.min())
    scores_max = float(last_scores_all.max())
    if scores_max > scores_min:
        candidate_scores = (last_scores_all - scores_min) / (scores_max - scores_min)
    else:
        candidate_scores = np.zeros_like(last_scores_all)

    return candidate_indices, qa_frame_indices, candidate_scores, final_probs, duration, qa_frame_times


# ============================================================
# 8. Decode model output into choice index (dynamic #choices)
# ============================================================

def decode_choice(result: str, num_choices: int) -> int:
    if not result or num_choices <= 0:
        return -1

    t = str(result).strip()
    LETTERS_ALL = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    LETTERS = LETTERS_ALL[:min(num_choices, len(LETTERS_ALL))]

    m = re.match(r'^\s*(\d+)\s*$', t)
    if m:
        idx = int(m.group(1))
        return idx if 0 <= idx < num_choices else -1

    def _ok(letter: str) -> int:
        letter = letter.upper()
        return LETTERS.index(letter) if letter in LETTERS else -1

    m = re.match(r'^\s*["\']?\s*([A-Z])\s*[\.\)]\s*', t, flags=re.IGNORECASE)
    if m:
        return _ok(m.group(1))

    m = re.search(
        r'\b(?:answer|final\s*answer|choice|selected|option)\s*[:\-]?\s*["\']?\s*([A-Z])\s*[\.\)]?\b',
        t,
        flags=re.IGNORECASE,
    )
    if m:
        return _ok(m.group(1))

    letters = set(re.findall(r'\b([A-Z])\b', t, flags=re.IGNORECASE))
    letters = {x.upper() for x in letters if x.upper() in LETTERS}
    if len(letters) == 1:
        return LETTERS.index(next(iter(letters)))

    m = re.search(r'\b([A-Z])\s*[\.\)]\b', t, flags=re.IGNORECASE)
    if m:
        return _ok(m.group(1))

    return -1


# ============================================================
# 9. LongVideoBench helpers
# ============================================================

def _resolve_lvb_video_id(video_id_raw: str) -> str:
    vid = str(video_id_raw).strip()
    if '@' in vid:
        # replace pattern @xxxx- with empty string, where xxxx can be any combination of letters, numbers, underscore, or hyphen
        vid = re.sub(r'@[^-]+-', '', vid)
    return vid


def _resolve_lvb_video_path(video_root: str, video_id_raw: str) -> str:
    vid = _resolve_lvb_video_id(video_id_raw)

    direct = os.path.join(video_root, vid)
    if os.path.exists(direct):
        return direct

    if os.path.splitext(vid)[1].lower() in [".mp4", ".mkv", ".webm", ".avi", ".mov", ".m4v"]:
        return os.path.join(video_root, vid)

    return os.path.join(video_root, vid + ".mp4")


def _load_lvb_subtitles(subtitle_root: str, video_id_raw: str, max_chars: int = 60000) -> str:
    vid = _resolve_lvb_video_id(video_id_raw)
    sub_path = os.path.join(subtitle_root, f"{vid}_en.json")
    if not os.path.exists(sub_path):
        return ""

    try:
        with open(sub_path, "r", encoding="utf-8") as f:
            subs = json.load(f)

        subtitles = '\n'.join([
            (f'{item["start"]} - {item["end"]}\t{item["line"]}'
             if isinstance(item, dict) and "line" in item and "start" in item and "end" in item
             else f'{item["timestamp"][0]}s - {item["timestamp"][1]}s\t{item["text"]}'
             if isinstance(item, dict) and "timestamp" in item and "text" in item and isinstance(item["timestamp"], (list, tuple)) and len(item["timestamp"]) >= 2
             else str(item))
            for item in subs
        ])

        subtitles = subtitles.strip()
        if max_chars is not None and int(max_chars) > 0 and len(subtitles) > int(max_chars):
            subtitles = subtitles[:int(max_chars)] + "\n...[TRUNCATED]..."
        return subtitles
    except Exception:
        return ""


def _format_question_for_scoring(base_question: str, candidates: List[str], subtitles: str) -> str:
    q = base_question.strip()
    if subtitles:
        q = f"Subtitles from the video:\n{subtitles}\nAnswer the question: " + q
    else:
        q = "Answer the question: " + q

    q = q.rstrip()
    q += "\nChoices:\n" + "\n".join([str(c).strip() for c in candidates])
    return q


def _format_question_for_inference(base_question: str, candidates: List[str], subtitles: str) -> str:
    q = base_question.strip()
    if subtitles:
        q = f"Subtitles from the video:\n{subtitles}\nAnswer the question: " + q
    else:
        q = "Answer the question: " + q

    LETTERS_ALL = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    n = len(candidates)
    letters = LETTERS_ALL[:min(n, len(LETTERS_ALL))]
    choice_str = ", ".join([f"{letters[i]}. {str(candidates[i]).strip()}" for i in range(n)])

    q = q.rstrip()
    q += "\nChoices: " + choice_str
    # keep your original “single character” constraint (same as your MLVU script behavior)
    q += "\nDirectly give the final answer in a SINGLE character without additional text."
    return q


def _parse_lvb_gt(row: dict, num_choices: int) -> int:
    if "correct_choice" not in row:
        return -1
    v = row["correct_choice"]

    try:
        if isinstance(v, (int, np.integer)):
            idx = int(v)
            return idx if 0 <= idx < num_choices else -1
        if isinstance(v, str) and re.match(r"^\s*\d+\s*$", v):
            idx = int(v.strip())
            return idx if 0 <= idx < num_choices else -1
    except Exception:
        pass

    if isinstance(v, str):
        s = v.strip().upper()
        LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:min(num_choices, 26)]
        if len(s) >= 1 and s[0] in LETTERS:
            return LETTERS.index(s[0])

    return -1


# ============================================================
# !!! OUTPUT FILENAME MUST MATCH YOUR SAMPLE CODE EXACTLY !!!
# ============================================================

def _lvb_sanitize_for_filename(s: str) -> str:
    # EXACTLY as your sample code:
    #   replace(" ","_").replace("/","_slash_")
    return str(s).replace(" ", "_").replace("/", "_slash_")


def _lvb_make_question_for_filename(original_question: str, candidates: List[str], subtitles: str) -> str:
    """
    Build the `question` string EXACTLY like your sample code uses for md5 + filename length:
      - optional subtitles header
      - "Answer the question: " prefix
      - "\nChoices: A. ..., B. ...\nDirectly give me your choice:"
    """
    question = str(original_question).capitalize()
    if subtitles:
        question = f"Subtitles from the video:\n{subtitles}\nAnswer the question: " + question
    else:
        question = "Answer the question: " + question

    question += '\nChoices: ' + ', '.join([f'{chr(65+i)}. {candidates[i]}' for i in range(len(candidates))])
    question += '\nDirectly give me your choice:'
    return question


def _lvb_make_outpath(out_dir: str, original_question: str, question_for_filename: str, video_id_clean: str, md5_question: str) -> str:
    """
    Match your sample code's filename:
      f'{folder}/{original_question_sanitized[:min(len(question_sanitized),150)]}_{video_id}_{md5}.md'
    """
    oq = _lvb_sanitize_for_filename(original_question)
    qn = _lvb_sanitize_for_filename(question_for_filename)

    prefix_len = min(len(qn), 150)
    prefix = oq[:prefix_len]

    fname = f"{prefix}_{video_id_clean}_{md5_question}.md"
    return os.path.join(out_dir, fname)


# ============================================================
# 10. Main: run EM + attention-based ITS+GPR on LongVideoBench
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="InternVL3.5-38B + TAM-style temporal saliency + EM(ITS+GPR) frame selection on LongVideoBench (Multi-choice, with subtitles)"
    )
    parser.add_argument('--json', type=str, default='../vidagent/dataset/LongVideoBench/lvb_val.json')
    parser.add_argument('--video_root', type=str, default='../vidagent/dataset/LongVideoBench/videos')
    parser.add_argument('--subtitle_root', type=str, default='../vidagent/dataset/LongVideoBench/subtitles')
    parser.add_argument('--out_dir', type=str, default='results_lvb_internvl38b')  # match your sample default folder name
    parser.add_argument('--num_frames', type=int, default=DEFAULT_NUM_QA_FRAMES,
                        help='Frames per perception round and final QA call (K)')
    parser.add_argument('--max_samples', type=int, default=-1,
                        help='If >0, only evaluate this many samples')
    parser.add_argument('--seed', type=int, default=CONFIG["seed"])
    parser.add_argument('--subtitle_max_chars', type=int, default=CONFIG["subtitle_max_chars"],
                        help='Truncate subtitles to this many chars (avoid context overflow). Set <=0 to disable truncation.')
    args = parser.parse_args()

    if not os.path.exists(args.out_dir):
        os.makedirs(args.out_dir)

    rng = np.random.RandomState(args.seed)
    internvl = InternVL3538B()

    with open(args.json, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    total = 0
    correct = 0

    for i, row in tqdm(enumerate(dataset), total=len(dataset)):
        if args.max_samples > 0 and total >= args.max_samples:
            break

        # --- read fields (match sample style) ---
        original_question = str(row.get('question', '')).capitalize()
        if not original_question:
            continue

        candidates = row.get('candidates', None)
        if not isinstance(candidates, list) or len(candidates) < 2:
            continue
        num_choices = len(candidates)

        video_id_raw = str(row.get('video_id', '')).strip()
        if not video_id_raw:
            continue

        # match sample: clean video_id for subtitle lookup & video file name
        video_id_clean = _resolve_lvb_video_id(video_id_raw)

        video_path = _resolve_lvb_video_path(args.video_root, video_id_raw)
        if not os.path.exists(video_path):
            print(f"[Warning] Video not found: {video_path}, skipping")
            continue

        # subtitles (ensure always defined, unlike sample's implicit assumption)
        max_chars = int(args.subtitle_max_chars) if args.subtitle_max_chars is not None else 60000
        if max_chars <= 0:
            subtitles = _load_lvb_subtitles(args.subtitle_root, video_id_raw, max_chars=None)
        else:
            subtitles = _load_lvb_subtitles(args.subtitle_root, video_id_raw, max_chars=max_chars)

        # ---- filename + md5 MUST MATCH YOUR SAMPLE CODE ----
        question_for_filename = _lvb_make_question_for_filename(original_question, candidates, subtitles)
        md5_question = hashlib.md5(question_for_filename.encode('utf-8')).hexdigest()
        out_path = _lvb_make_outpath(args.out_dir, original_question, question_for_filename, video_id_clean, md5_question)

        # ---- prompts for our algorithm (keep everything else the same) ----
        question_for_scoring = _format_question_for_scoring(original_question, candidates, subtitles)
        question_for_inference = _format_question_for_inference(original_question, candidates, subtitles)

        # 1) EM + ITS + GPR (caching + TAM saliency inside)
        candidate_indices, qa_frame_indices, candidate_scores, final_probs, duration, qa_frame_times = em_select_frames_with_its_gmm(
            internvl,
            video_path,
            question_for_scoring,
            num_frames_for_qa=args.num_frames,
            target_layers=IMPORTANT_LAYERS,
            rng=rng,
        )

        # 2) Run InternVL QA with selected frames
        answer_text = internvl.get_answer(
            video_path,
            question_for_inference,
            qa_frame_indices,
            duration,
            qa_frame_times
        )
        pred_idx = decode_choice(answer_text, num_choices=num_choices)

        # 3) Ground truth
        gt_idx = _parse_lvb_gt(row, num_choices=num_choices)

        if pred_idx == gt_idx and pred_idx != -1:
            correct += 1
        total += 1

        # ---- write markdown (filename exactly matched) ----
        LETTERS_ALL = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        letters = LETTERS_ALL[:min(num_choices, 26)]

        with open(out_path, "w", encoding="utf-8") as f:
            # match your sample: write the full `question` (the one used for md5)
            f.write(f"Question: {question_for_filename}\n\n")
            f.write(f"Reference Answer: {row.get('correct_choice', '')}\n")
            f.write(f"Reference Answer (index): {gt_idx}\n\n")
            f.write(f"Video ID: {row.get('video_id', '')}\n\n")
            f.write(f"Subtitles: {subtitles}\n\n")

            # extra logs consistent with your algorithm script
            f.write("Choices:\n")
            for ci, c in enumerate(candidates):
                f.write(f"  {letters[ci]}. {str(c)}\n")
            f.write("\n")

            f.write("Candidate frame indices (temporal): " +
                    ", ".join(map(str, candidate_indices)) + "\n")
            f.write("Candidate frame scores (EM+GPR, temporal): " +
                    ", ".join(f"{candidate_scores[j]:.6f}" for j in range(len(candidate_indices))) + "\n")
            f.write("Final EM probs over candidate frames (temporal): " +
                    ", ".join(f"{final_probs[j]:.6f}" for j in range(len(candidate_indices))) + "\n\n")

            f.write("Frames actually used for QA (temporal): " +
                    ", ".join(map(str, qa_frame_indices)) + "\n")
            f.write("QA frame times (s): " +
                    ", ".join(f"{t:.3f}" for t in qa_frame_times) + "\n\n")

            f.write(f"Raw model output:\n{answer_text}\n\n")
            f.write(f"Predicted Answer (index): {pred_idx}\n")

        if total % 20 == 0:
            acc = correct / total if total > 0 else 0.0
            print(f"\n[Progress] {total} samples, accuracy so far: {acc:.4f}\n")

    evaluate_results(args.out_dir)


def score_result(text):
    pred = re.search(r"^Predicted Answer \(index\): (.+)$", text, re.M)
    if not pred:
        return 0 if "Answer:" in text else None
    ref = re.search(r"^Reference Answer \(index\): (.+)$", text, re.M)
    if not ref or "error" in pred[1]:
        return None
    answer = pred[1]
    for i, letter in enumerate("ABCDEF"):
        if letter + "." in answer + ".":
            answer = str(i)
            break
    return int(answer == re.sub(r"\W+", " ", ref[1]))


def evaluate_results(out_dir):
    correct = total = 0
    for path in Path(out_dir).glob("*.md"):
        score = score_result(path.read_text(encoding="utf-8"))
        if score is not None:
            correct += score
            total += 1
    if total:
        print(f"Accuracy {correct}/{total} ({100 * correct / total:.2f}%)")
    else:
        print("No scorable predictions.")
    return correct, total


if __name__ == "__main__":
    main()
