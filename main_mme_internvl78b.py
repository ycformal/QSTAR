import os
import math
from typing import List, Tuple, Dict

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
import json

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
# - Avoid reopening files many times
# - Reuse fps/duration/len
# - Also enables faster batch decode via get_batch in load_video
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

            # Create inside lock for simplicity + safety (single-thread script anyway).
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

# Layers you identified as crucial
IMPORTANT_LAYERS = CONFIG["important_layers"]

# How many layers to hook in a single forward (for memory)
LAYERS_PER_FORWARD = CONFIG["layers_per_forward"]

# EM hyperparameters
EM_MAX_ITERS = CONFIG["max_iterations"]
EM_KL_TOL = CONFIG["tau"]
EPS = CONFIG["eps"]

# Frames per perception round and final QA call (K)
DEFAULT_NUM_QA_FRAMES = CONFIG["frames_per_iteration"]

# --- TAM-related caps (kept small for efficiency) ---
TAM_MAX_NEW_TOKENS = CONFIG["tam_max_new_tokens"]
TAM_MAX_ANSWER_TOKENS_FOR_SALIENCY = CONFIG["tam_max_answer_tokens_for_saliency"]
TAM_RGF_KERNEL = CONFIG["tam_rgf_kernel"]


# ============================================================
# 1. InternVL3-78B wrapper (matching your working style)
# ============================================================

class InternVL378B:
    def __init__(self):
        path = 'OpenGVLab/InternVL3-78B'
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        print(f"Loading InternVL3-78B from {path} onto {self.device} ...")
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
        # cached transform (avoid rebuilding for every call)
        if int(input_size) in self._transform_cache:
            return self._transform_cache[int(input_size)]

        IMAGENET_MEAN = (0.485, 0.456, 0.406)
        IMAGENET_STD = (0.229, 0.224, 0.225)
        MEAN, STD = IMAGENET_MEAN, IMAGENET_STD

        transform = T.Compose([
            T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
            T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=MEAN, std=STD)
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
        # FAST PATH:
        # In this script you always call max_num=1 (and min_num defaults to 1),
        # so the original tiling logic degenerates to a single resized image.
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
        Return:
          pixel_values: (sum_patches, 3, H, W)
          num_patches_list: list[int], patches per frame

        SPEEDUP:
          - reuse VideoReader from VR_CACHE
          - decode in one shot via vr.get_batch(indices) instead of vr[i] loop
        """
        meta = VR_CACHE.get(video_path)
        vr = meta["vr"]
        total = meta["total"]
        if total <= 0:
            return torch.empty((0, 3, input_size, input_size)), []

        idxs = [int(i) for i in frame_indices]
        idxs = [min(max(i, 0), total - 1) for i in idxs]

        # batch decode; preserves order of idxs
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

        pixel_values = torch.cat(pixel_values_list, dim=0) if len(pixel_values_list) > 0 else torch.empty((0, 3, input_size, input_size))
        return pixel_values, num_patches_list

    def get_video_duration(self, video_path: str) -> float:
        meta = VR_CACHE.get(video_path)
        return float(meta["duration"])

    def get_video_fps(self, video_path: str) -> float:
        meta = VR_CACHE.get(video_path)
        return float(meta["fps"])

    # --------------------- multi-frame video QA ---------------------

    def get_answer(self, video_path: str, query: str, frame_indices: List[int], duration: float, frame_times: List[float]) -> str:
        """
        Multi-frame video QA with frames in the order given by frame_indices.
        NO RE-SORTING inside; we assume frame_indices are already temporal.
        """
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
    """
    Sample candidate frames at ~2 FPS.
    Returns a list of frame indices in temporal order.

    SPEEDUP:
      - reuse cached fps/len via VR_CACHE instead of reopening VideoReader
    """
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

    # ensure we always include the last frame as a candidate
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
    next_logits,            # (1, vocab) float32
    attention_mask,         # (1, L)
    max_new_tokens: int,
    cap_tokens: int,
):
    """
    Streaming greedy decode with KV cache.
    Stores per-token hidden state Fa (float32).
    """
    # IMPORTANT: in device_map multi-GPU, attention_mask and lm_head may be on different GPUs.
    attn_device = attention_mask.device          # where we should keep/grow attention_mask
    lm_device = lm_head.weight.device            # where logits head lives
    head_dtype = lm_head.weight.dtype

    gen_ids: List[int] = []
    Fa_list: List[torch.Tensor] = []
    cur_attn = attention_mask.to(attn_device)

    for _ in range(int(max_new_tokens)):
        next_id = int(torch.argmax(next_logits, dim=-1).item())
        if tokenizer.eos_token_id is not None and next_id == int(tokenizer.eos_token_id):
            break

        gen_ids.append(next_id)

        # Put input_ids on the SAME device as attention_mask
        in_ids = torch.tensor([[next_id]], device=attn_device, dtype=torch.long)

        # Grow attention mask on its own device (FIXES cuda:0 vs cuda:1 cat)
        cur_attn = torch.cat(
            [cur_attn, torch.ones((1, 1), device=attn_device, dtype=cur_attn.dtype)],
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

        h_tok = h_new[:, -1, :]  # (1, C)
        Fa_list.append(h_tok.squeeze(0).to(torch.float32))

        # Compute logits on lm_head's device (safe under multi-GPU splits)
        next_logits = lm_head(h_tok.to(device=lm_device, dtype=head_dtype)).to(torch.float32)

        if len(gen_ids) >= int(cap_tokens):
            break

    Fa = torch.stack(Fa_list, dim=0) if len(Fa_list) > 0 else torch.empty(
        (0, lm_head.weight.shape[1]), device=lm_device, dtype=torch.float32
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
    # GitHub TAM RGF style (kept minimal)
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


# Code-1-style least-squares (scipy if available)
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
    """
    Minimal TAM-style selection: text tokens after the last <IMG_CONTEXT> until end of prompt.
    Filters special tokens and angle-bracket tokens.
    """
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
    """
    Try to load a semantic NLP pipeline.
    Priority: spaCy (POS + stopwords) -> spaCy blank (stopwords-only) -> sklearn stopwords -> None
    """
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
    """
    Code-1 logic:
    - No hard-coded stopword strings.
    - Uses spaCy POS+stopwords if available; else sklearn stopwords; else keep all.
    - Prevents dropping short answers like yes/no without hardcoding them (length-based).
    Returns indices into ans_ids.
    """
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
#    MODIFIED: Code-1 token score computation logic (no MCQ letter-only),
#              NO normalization here (raw scores only).
# ============================================================

@torch.no_grad()
def compute_frame_attention_scores_for_given_frames(
    internvl: InternVL378B,
    video_path: str,
    question_with_choices: str,
    duration: float,
    frame_times: List[float],
    frame_indices: List[int],
    target_layers: List[int],          # kept for call-site compatibility; IGNORED by TAM
    layers_per_forward: int = 8,       # kept for call-site compatibility; IGNORED by TAM
) -> np.ndarray:
    """
    Returns:
      frame_scores_raw: np.ndarray of shape (num_frames,), NOT normalized,
                        each frame score is TAM temporal saliency computed from
                        token activation maps over visual tokens.
    """

    model = internvl.model
    tokenizer = internvl.tokenizer

    lm = model.language_model
    base_model = _get_lm_base_model(lm)
    lm_head = lm.get_output_embeddings()
    head_dtype = lm_head.weight.dtype

    # Use embedding device (works with device_map)
    embed_device = lm.get_input_embeddings().weight.device

    # 1) load those frames (now fast: cached VR + get_batch)
    pixel_values, num_patches_list = internvl.load_video(
        video_path, frame_indices, input_size=448, max_num=1
    )
    pixel_values = pixel_values.to(DTYPE).to(internvl.device)

    num_frames = len(num_patches_list)

    # 2) Build video-question prompt (same as your original)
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

    # 3) Tokenize
    model_inputs = tokenizer(filled_query, return_tensors='pt')
    input_ids = model_inputs['input_ids'].to(embed_device)
    attention_mask = model_inputs['attention_mask'].to(embed_device)

    # 4) Visual embeddings -> IMG_CONTEXT positions
    vit_embeds = model.extract_feature(pixel_values)  # (sum_tiles, num_image_token, C) on vision device
    vit_embeds = vit_embeds.to(embed_device)

    input_embeds = lm.get_input_embeddings()(input_ids)  # (1, L, C) on embed_device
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

    # 5) Prompt forward (final-layer hidden)
    out_prompt = base_model(
        inputs_embeds=input_embeds,
        attention_mask=attention_mask,
        use_cache=True,
        return_dict=True,
    )
    h_prompt, past = _unpack_base_out(out_prompt)  # h_prompt: (1, L, C)

    h_last = h_prompt[:, -1, :]
    next_logits = lm_head(h_last.to(dtype=head_dtype)).to(torch.float32)

    # 6) Stream greedy decode to get answer tokens + per-token Fa (final-layer hidden)
    # NOTE: your _greedy_decode_with_features MUST include the multi-GPU device fix you applied.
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

    # Filter answer ids + align Fa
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

    Fa = torch.stack(Fa_list, dim=0).to(embed_device)  # (nA, C) float32
    nA = len(ans_ids)

    # 7) Extract Fv (visual token features) and Fp (prompt text features) from h_prompt
    # ---- FIX: index tensors MUST be on CPU or on h_prompt.device (multi-GPU device_map) ----
    vis_pos = torch.nonzero(
        (input_ids[0].detach().cpu() == img_context_token_id),
        as_tuple=False
    ).squeeze(-1)  # CPU indices

    if vis_pos.numel() == 0:
        return np.zeros(num_frames, dtype=np.float64)

    # index first (on h_prompt's device), then move features to embed_device for TAM math
    Fv = h_prompt[0, vis_pos, :].to(torch.float16).to(embed_device)  # (nv, C)

    prompt_pos = _select_prompt_text_token_positions(
        tokenizer, input_ids, attention_mask, img_context_token_id
    )  # returns CPU tensor

    prompt_ids_raw = input_ids[0, prompt_pos].detach().cpu().tolist()
    Fp_raw = h_prompt[0, prompt_pos, :].to(torch.float32)  # indexed with CPU positions

    prompt_ids: List[int] = []
    Fp_list: List[torch.Tensor] = []
    for tid, feat in zip(prompt_ids_raw, Fp_raw):
        tid = int(tid)
        if tid in special_ids:
            continue
        prompt_ids.append(tid)
        Fp_list.append(feat.to(embed_device))

    if len(prompt_ids) == 0:
        prompt_ids = [int(prompt_ids_raw[-1])] if len(prompt_ids_raw) > 0 else [int(input_ids[0, -1].item())]
        Fp_list = [Fp_raw[-1].to(embed_device)]

    Fp = torch.stack(Fp_list, dim=0).to(embed_device)  # (nP, C)
    nP = len(prompt_ids)

    # 8) Build visual slices per frame
    frame_slices = []
    off = 0
    for npatch in num_patches_list:
        cnt = int(model.num_image_token) * int(npatch)
        frame_slices.append((off, off + cnt))
        off += cnt
    nv = min(off, int(Fv.shape[0]))

    tokens_per_frame = int(frame_slices[0][1] - frame_slices[0][0]) if len(frame_slices) > 0 else 1
    grid_h, grid_w = _infer_hw_from_num_tokens(tokens_per_frame)

    # 9) Code-1 logic: ALWAYS average over meaningful answer tokens (no MCQ letter-only special case)
    selected_answer_token_positions: List[int] = _select_meaningful_answer_token_indices(
        tokenizer=tokenizer,
        ans_ids=ans_ids,
        answer_text=answer_text,
    )

    # 10) TAM activation maps A = ReLU(Fv @ W_token^T) for all (prompt+answer) tokens
    token_ids_all = prompt_ids + ans_ids
    W = lm_head.weight  # (vocab, C) on lm_head device
    w_all = W[torch.tensor(token_ids_all, device=W.device, dtype=torch.long)].to(embed_device).to(torch.float16)  # (nP+nA, C)
    A_all = torch.relu(Fv[:nv].to(torch.float16) @ w_all.t()).to(torch.float32)  # (nv, nP+nA)

    # token strings for repeat filtering (ECI)
    prompt_strs = tokenizer.convert_ids_to_tokens(prompt_ids)
    answer_strs = tokenizer.convert_ids_to_tokens(ans_ids)
    txt_all = prompt_strs + answer_strs

    # text feature bank for ECI weights
    txt_feats_all = torch.cat([Fp.to(torch.float32), Fa.to(torch.float32)], dim=0)  # (nP+nA, C)

    # 11) Accumulate per-frame scalar heat (TAM style) from the selected answer tokens
    frame_scalar_sum = np.zeros(num_frames, dtype=np.float64)
    used_tokens = 0

    ans_ids_np = np.array(ans_ids, dtype=np.int64)

    for i in selected_answer_token_positions:
        if i < 0 or i >= nA:
            continue

        vis_token_idx = nP + i
        cls_id = int(ans_ids_np[i])

        img_scores = A_all[:, vis_token_idx].detach().cpu().numpy().astype(np.float64)  # (nv,)

        # ECI interference removal (GitHub TAM style)
        if vis_token_idx > 0:
            cur_w = W[cls_id].to(embed_device).to(torch.float32)  # (C,)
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

        # per-frame scalar: vec -> (h,w) -> optional RGF -> mean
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

    # 12) NO normalization here
    frame_scores = frame_scores_raw.astype(np.float64)

    # cleanup
    del pixel_values, vit_embeds, input_embeds, out_prompt, h_prompt, A_all, Fv, Fp, Fa, txt_feats_all, w_all
    torch.cuda.empty_cache()

    return frame_scores

# ============================================================
# 6. Inverse transform sampling WITHOUT duplicates (true unique)
#    FIXED: enforce uniqueness and always return exactly K indices (when N>=K).
# ============================================================

def inverse_transform_sampling_no_replacement(
    probs: np.ndarray,
    num_samples: int,
    rng: np.random.RandomState,
) -> List[int]:
    """
    Deterministic inverse-transform-style sampling with fixed u's, plus a minimal
    post-process to ensure UNIQUE indices and exactly K samples (when possible).
    """

    probs = np.asarray(probs, dtype=np.float64)
    N = probs.shape[0]
    K = int(num_samples)

    if N == 0 or K <= 0:
        return []

    total = probs.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("ITS: probs must have positive finite sum.")

    # Normalize
    p = probs / total
    cdf = np.cumsum(p)

    if K >= N:
        return list(range(N))

    if K == 1:
        us = np.array([0.5], dtype=np.float64)
    else:
        us = np.linspace(0.0, 1.0, K, endpoint=True)

    # initial quantile picks
    picks: List[int] = []
    for u in us:
        if u >= 1.0:
            u = np.nextafter(1.0, 0.0)
        idx = int(np.searchsorted(cdf, u, side="left"))
        if idx >= N:
            idx = N - 1
        picks.append(idx)

    # ---- FIX: enforce uniqueness + top-up deterministically by highest-prob unused ----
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
    """
    1D RBF kernel k(x, x') = exp(-0.5 * (x - x')^2 / l^2).
    x1: (n1,), x2: (n2,)
    """
    x1 = x1.reshape(-1, 1)
    x2 = x2.reshape(1, -1)
    sqdist = (x1 - x2) ** 2
    return np.exp(-0.5 * sqdist / (length_scale ** 2 + 1e-12))


def gp_regression_1d_mll(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
) -> np.ndarray:
    """
    1D Gaussian Process regression with RBF kernel.
    - x_train, x_test are assumed already normalized to [0,1].
    - Hyperparameters (length_scale, noise) are chosen by
      grid-search over marginal log-likelihood.

    Returns:
        y_pred: predicted mean at x_test, same shape as x_test.
    """
    x_train = np.asarray(x_train, dtype=np.float64).reshape(-1)
    y_train = np.asarray(y_train, dtype=np.float64).reshape(-1)
    x_test  = np.asarray(x_test,  dtype=np.float64).reshape(-1)

    n = x_train.shape[0]
    if n == 0:
        return np.zeros_like(x_test)

    # If almost constant, just return that constant everywhere
    y_mean = y_train.mean()
    y_std  = y_train.std()
    if y_std < 1e-6 or n == 1:
        return np.full_like(x_test, y_mean, dtype=np.float64)

    # Standardize targets to zero mean, unit variance
    y0 = (y_train - y_mean) / y_std

    length_scales = np.logspace(*CONFIG["gpr_length_scale_logspace"])
    noise_levels  = np.logspace(*CONFIG["gpr_noise_logspace"])

    best_loglik = -np.inf
    best_params: Tuple[float, float] = (0.1, 1e-3)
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
                    best_params = (l, sigma_n)
                    best_alpha = alpha
                    best_L = L
            except np.linalg.LinAlgError:
                continue

    l_opt, sigma_n_opt = best_params
    if best_alpha is None or best_L is None:
        return np.full_like(x_test, y_mean, dtype=np.float64)

    K_s = rbf_kernel_1d(x_test, x_train, l_opt)
    mean0 = K_s @ best_alpha

    y_pred = y_mean + y_std * mean0
    return y_pred


def em_select_frames_with_its_gmm(
    internvl: InternVL378B,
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

    # initial distribution p0: uniform
    p = np.ones(N, dtype=np.float64) / N

    # cache of ever-sampled frames in candidate space
    known_mask = np.zeros(N, dtype=bool)
    known_scores = np.full(N, np.nan, dtype=np.float64)

    last_scores_all = np.zeros(N, dtype=np.float64)

    max_frame_index = max(candidate_indices)
    time_scale = max_frame_index if max_frame_index > 0 else 1.0

    for it in range(max_iters):
        print(f"\n[EM] Iteration {it}, p: min={p.min():.6f}, max={p.max():.6f}")

        # 1) Sample K candidate positions from p via ITS (unique ensured inside)
        sample_positions = inverse_transform_sampling_no_replacement(
            p, num_frames_for_qa, rng
        )
        sample_positions = sorted(sample_positions)
        sample_frame_indices = [candidate_indices[j] for j in sample_positions]

        print(f"[EM] Sampled candidate positions: {sample_positions}")
        print(f"[EM] Sampled frame indices:       {sample_frame_indices}")

        duration = internvl.get_video_duration(video_path)
        fps = internvl.get_video_fps(video_path)
        sample_frame_times = [idx / fps for idx in sample_frame_indices]

        # 2) Compute attention scores ONLY for the frames sampled in this iteration (RAW)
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

        print("[EM] Sampled frame scores (raw):   " +
              ", ".join(f"{s:.6f}" for s in frame_scores_sample))

        # 2.5) Update cache
        for k, pos in enumerate(sample_positions):
            known_mask[pos] = True
            known_scores[pos] = float(frame_scores_sample[k])

        known_vals = known_scores[known_mask]
        if known_vals.size == 0:
            raise RuntimeError("[EM] No known scores after sampling — unexpected.")

        # 3) Train GPR on ALL cached frames; predict ONLY for uncached frames
        x_train = (np.array([candidate_indices[i] for i in range(N) if known_mask[i]],
                            dtype=np.float64) / time_scale)
        y_train = known_scores[known_mask].astype(np.float64)

        y_pred_all = np.empty(N, dtype=np.float64)

        unknown_mask = ~known_mask
        if np.any(unknown_mask):
            x_test = (np.array([candidate_indices[i] for i in range(N) if unknown_mask[i]],
                               dtype=np.float64) / time_scale)
            y_pred_unknown = gp_regression_1d_mll(x_train, y_train, x_test)

            y_pred_all[unknown_mask] = y_pred_unknown
            y_pred_all[known_mask] = known_scores[known_mask]
        else:
            y_pred_all[:] = known_scores[:]

        # 4) Normalize over ALL scores right before ITS
        y_density = np.maximum(y_pred_all, 0.0)
        last_scores_all = y_density.copy()

        total_density = float(y_density.sum())
        if not np.isfinite(total_density) or total_density <= 0.0:
            raise RuntimeError("[EM] Scores collapsed to non-positive total density — bug.")
        p_new = y_density / total_density

        # 5) KL divergence check
        if it > 0:
            kl = float(np.sum(p_new * (np.log(p_new + 1e-12) - np.log(p + 1e-12))))
            print(f"[EM] KL(p_new || p_old) = {kl:.6e}")
            if kl < kl_tol:
                print("[EM] Converged by KL tolerance.")
                p = p_new
                break

        p = p_new

    final_probs = p

    # Final selection for QA
    final_positions = inverse_transform_sampling_no_replacement(
        final_probs, num_frames_for_qa, rng
    )
    final_positions = sorted(final_positions)
    qa_frame_indices = [candidate_indices[j] for j in final_positions]

    duration = internvl.get_video_duration(video_path)
    fps = internvl.get_video_fps(video_path)
    qa_frame_times = [idx / fps for idx in qa_frame_indices]

    print(f"\n[EM] Number of candidate frames: {N}")
    print(f"[EM] Frames used for QA (positions): {final_positions}")
    print(f"[EM] Frames used for QA (indices):   {qa_frame_indices}\n")

    # Normalize candidate_scores for logging to [0,1] (kept behavior)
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

    # accept bare integer index
    m = re.match(r'^\s*(\d+)\s*$', t)
    if m:
        idx = int(m.group(1))
        return idx if 0 <= idx < num_choices else -1

    def _ok(letter: str) -> int:
        letter = str(letter).upper()
        return LETTERS.index(letter) if letter in LETTERS else -1

    # "A." / "B)" at start
    m = re.match(r'^\s*["\']?\s*([A-Z])\s*[\.\)]\s*', t, flags=re.IGNORECASE)
    if m:
        return _ok(m.group(1))

    # "Answer: A" / "Option B" etc
    m = re.search(
        r'\b(?:answer|final\s*answer|choice|selected|option)\s*[:\-]?\s*["\']?\s*([A-Z])\s*[\.\)]?\b',
        t,
        flags=re.IGNORECASE,
    )
    if m:
        return _ok(m.group(1))

    # standalone single letter token
    letters = set(re.findall(r'\b([A-Z])\b', t, flags=re.IGNORECASE))
    letters = {x.upper() for x in letters if x.upper() in LETTERS}
    if len(letters) == 1:
        return LETTERS.index(next(iter(letters)))

    # fallback "A." somewhere
    m = re.search(r'\b([A-Z])\s*[\.\)]\b', t, flags=re.IGNORECASE)
    if m:
        return _ok(m.group(1))

    return -1


# ============================================================
# 9. LongVideoBench (lvbench) helpers
# ============================================================


def _format_question_for_scoring(base_question: str, candidates: List[str], subtitles: str) -> str:
    q = str(base_question).strip()
    if subtitles:
        q = f"Subtitles from the video:\n{subtitles}\nAnswer the question: " + q
    else:
        q = "Answer the question: " + q

    q = q.rstrip()
    # scoring wants NO letter labels, one candidate per line (same as your reference)
    q += "\nChoices:\n" + "\n".join([str(c).strip() for c in candidates])
    return q


def _format_question_for_inference(base_question: str, candidates: List[str], subtitles: str) -> str:
    q = str(base_question).strip()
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
    q += "\nDirectly give the final answer in a SINGLE character without additional text."
    return q

# ============================================================
# 10. Main: run EM + attention-based ITS+GPR on LongVideoBench
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="InternVL3-78B + TAM-style temporal saliency + EM(ITS+GPR) frame selection on VideoMME (Multi-choice)"
    )
    parser.add_argument("--csv", type=str, default="../vidagent/dataset/VideoMME/test.csv")
    parser.add_argument("--video_root", type=str, default="../vidagent/dataset/VideoMME/videos")
    parser.add_argument("--subtitle_root", type=str, default="../vidagent/dataset/VideoMME/subtitle")
    parser.add_argument("--out_dir", type=str, default="results_videomme_internvl78b_wo_sub_64frms")
    parser.add_argument("--num_frames", type=int, default=DEFAULT_NUM_QA_FRAMES,
                        help="Frames per perception round and final QA call (K)")
    parser.add_argument("--max_samples", type=int, default=-1,
                        help="If >0, only evaluate this many samples")
    parser.add_argument("--seed", type=int, default=CONFIG["seed"])

    # Optional subtitles (same “fuse into prompt” style as your reference)
    parser.add_argument("--use_subtitle", action="store_true",
                        help="If set, load subtitles and fuse into prompts.")
    parser.add_argument("--subtitle_max_chars", type=int, default=CONFIG["subtitle_max_chars"],
                        help="Truncate subtitles to this many chars. Set <=0 to disable truncation.")

    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    rng = np.random.RandomState(args.seed)
    internvl = InternVL378B()  # KEEP everything else identical; just switch dataset+main logic

    # ----------------------------
    # Load VideoMME CSV (IDENTICAL)
    # ----------------------------
    df = pd.read_csv(args.csv)
    df.columns = [str(c).strip() for c in df.columns]

    headered = ("videoID" in df.columns) and ("question" in df.columns) and ("options" in df.columns) and ("answer" in df.columns)
    if not headered:
        df = pd.read_csv(args.csv, header=None, engine="python")
        if df.shape[1] < 11:
            raise ValueError(f"[VideoMME] CSV malformed: expected >=11 columns, got {df.shape[1]}")
        df = df.iloc[:, :11]
        df.columns = [
            "set_id",
            "duration_group",
            "type",
            "domain",
            "youtube_url",
            "videoID",
            "question_id",
            "task",
            "question",
            "options",
            "answer",
        ]

    def _parse_videomme_options_field(options_field) -> List[str]:
        """
        Parse VideoMME options into list of option TEXTS in A,B,C,... order.
        Works for:
          ['A. 1.' 'B. 4.' 'C. 2.' 'D. 3.']
          or multi-line / quoted variants.
        Returns texts WITHOUT the leading 'A.' etc.
        """
        s = str(options_field)
        s = s.replace("\r", " ").replace("\n", " ").strip()
        s = s.replace('""', '"')

        # strip outer quotes
        if len(s) >= 2 and ((s[0] == s[-1] == '"') or (s[0] == s[-1] == "'")):
            s = s[1:-1].strip()

        # strip outer brackets
        s2 = s.strip()
        if s2.startswith("[") and s2.endswith("]"):
            s2 = s2[1:-1].strip()

        # find letter markers robustly
        pat = re.compile(r'(?:^|[\s\[\(\{\'\",])([A-Za-z])\.\s*')
        ms = list(pat.finditer(s2))
        if not ms:
            pat2 = re.compile(r'\b([A-Za-z])\.\s*')
            ms = list(pat2.finditer(s2))
        if not ms:
            raise ValueError(f"[VideoMME] Cannot parse options field:\n{s}")

        items = {}
        for i, m in enumerate(ms):
            letter = m.group(1).upper()
            start = m.end()
            if i + 1 < len(ms):
                end = ms[i + 1].start(1)
                end = max(start, end - 1)
            else:
                end = len(s2)

            text = s2[start:end].strip()
            text = re.sub(r"^[\s,\'\"\]]+", "", text)
            text = re.sub(r"[\s,\'\"\]]+$", "", text)
            text = text.strip()
            if letter not in items:
                items[letter] = text

        letters_sorted = sorted(items.keys(), key=lambda c: ord(c))
        return [items[L] for L in letters_sorted]

    # ----------------------------
    # Subtitle loader (IDENTICAL)
    # ----------------------------
    _sub_cache: Dict[str, str] = {}

    def _load_subtitles(video_id: str, max_chars: int) -> str:
        def _hms_to_seconds(hms: str) -> int:
            parts = hms.split(":")
            if len(parts) != 3:
                return 0
            h, m, s = parts
            return int(h) * 3600 + int(m) * 60 + int(s)

        def _parse_srt_to_lines(raw: str) -> str:
            blocks = re.split(r"\n\s*\n", raw.strip(), flags=re.MULTILINE)
            out_lines = []
            for block in blocks:
                lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
                if not lines:
                    continue
                if lines[0].isdigit():
                    lines = lines[1:]
                if not lines:
                    continue
                time_line = lines[0]
                m = re.search(r"(\d{2}:\d{2}:\d{2})[,\.]\d{1,3}\s*-->\s*(\d{2}:\d{2}:\d{2})[,\.]\d{1,3}", time_line)
                if not m:
                    continue
                start_sec = _hms_to_seconds(m.group(1))
                end_sec = _hms_to_seconds(m.group(2))
                text = " ".join(lines[1:]).replace("\xa0", " ")
                text = re.sub(r"<[^>]+>", "", text)
                text = re.sub(r"\s+", " ", text).strip()
                if text:
                    out_lines.append(f"{start_sec}s->{end_sec}s: {text}")
            return "\n".join(out_lines).strip()

        vid = str(video_id).strip()
        if vid in _sub_cache:
            return _sub_cache[vid]

        root = args.subtitle_root
        cand_paths = [
            os.path.join(root, f"{vid}_en.json"),
            os.path.join(root, f"{vid}.json"),
            os.path.join(root, f"{vid}.srt"),
            os.path.join(root, f"{vid}.txt"),
        ]
        sub_path = None
        for p in cand_paths:
            if os.path.exists(p):
                sub_path = p
                break

        if sub_path is None:
            _sub_cache[vid] = ""
            return ""

        ext = os.path.splitext(sub_path)[1].lower()
        subtitles = ""

        if ext == ".json":
            with open(sub_path, "r", encoding="utf-8") as f:
                subs = json.load(f)

            if isinstance(subs, dict):
                for k in ["subtitles", "data", "items"]:
                    if k in subs and isinstance(subs[k], list):
                        subs = subs[k]
                        break

            if isinstance(subs, list):
                lines = []
                for item in subs:
                    if isinstance(item, dict):
                        if "line" in item and "start" in item and "end" in item:
                            lines.append(f'{item["start"]} - {item["end"]}\t{item["line"]}')
                        elif "timestamp" in item and "text" in item and isinstance(item["timestamp"], (list, tuple)) and len(item["timestamp"]) >= 2:
                            lines.append(f'{item["timestamp"][0]}s - {item["timestamp"][1]}s\t{item["text"]}')
                        else:
                            lines.append(str(item))
                    else:
                        lines.append(str(item))
                subtitles = "\n".join(lines).strip()
            else:
                subtitles = str(subs).strip()
        else:
            with open(sub_path, "r", encoding="utf-8", errors="ignore") as f:
                raw = f.read().strip()
            if ext == ".srt":
                subtitles = _parse_srt_to_lines(raw)
            else:
                subtitles = raw

        if max_chars is not None and int(max_chars) > 0 and len(subtitles) > int(max_chars):
            subtitles = subtitles[:int(max_chars)] + "\n...[TRUNCATED]..."

        _sub_cache[vid] = subtitles
        return subtitles

    def _format_question_for_scoring(base_question: str, candidates: List[str], subtitles: str) -> str:
        # scoring prompt: NO A/B labels, NO "Directly give your choice"
        if subtitles:
            return (
                f"Subtitles from the video:\n{subtitles}\n"
                f"Answer the question: {base_question}\n"
                "Choices:\n" + "\n".join([str(c).strip() for c in candidates])
            )
        return (
            f"Answer the question: {base_question}\n"
            "Choices:\n" + "\n".join([str(c).strip() for c in candidates])
        )

    def _format_question_for_inference(base_question: str, candidates: List[str], subtitles: str) -> str:
        # inference prompt: labeled A/B/C/... + single-letter constraint
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        n = len(candidates)
        choice_str = ", ".join([f"{letters[i]}. {str(candidates[i]).strip()}" for i in range(n)])
        if subtitles:
            return (
                f"Subtitles from the video:\n{subtitles}\n"
                f"Answer the question: {base_question}\n"
                f"Choices: {choice_str}\n"
                "Directly give the final answer in a SINGLE character without additional text."
            )
        return (
            f"Answer the question: {base_question}\n"
            f"Choices: {choice_str}\n"
            "Directly give the final answer in a SINGLE character without additional text."
        )

    def _sanitize_for_filename(s: str) -> str:
        return str(s).replace(" ", "_").replace("/", "_slash_")

    total = 0
    correct = 0

    for row_idx, row in tqdm(df.iterrows(), total=len(df)):
        if args.max_samples > 0 and total >= args.max_samples:
            break

        video_id = str(row["videoID"]).strip()
        if not video_id:
            continue

        video_path = os.path.join(args.video_root, f"{video_id}.mp4")
        if not os.path.exists(video_path):
            print(f"[Warning] Video not found: {video_path}, skipping")
            continue

        q_base = str(row["question"]).strip()
        q_base = q_base.rstrip(" ?")
        if len(q_base) > 0:
            q_base = q_base[0].upper() + q_base[1:]
        q_base = q_base + "?"

        candidates = _parse_videomme_options_field(row["options"])
        if len(candidates) < 2:
            print(f"[Warning] Too few choices ({len(candidates)}) for video {video_id}, skipping")
            continue

        subtitles = ""
        if args.use_subtitle:
            max_chars = int(args.subtitle_max_chars) if args.subtitle_max_chars is not None else 60000
            subtitles = _load_subtitles(video_id, max_chars=None if max_chars <= 0 else max_chars)

        question_for_scoring = _format_question_for_scoring(q_base, candidates, subtitles)
        question_for_inference = _format_question_for_inference(q_base, candidates, subtitles)

        candidate_indices, qa_frame_indices, candidate_scores, final_probs, duration, qa_frame_times = em_select_frames_with_its_gmm(
            internvl,
            video_path,
            question_for_scoring,
            num_frames_for_qa=args.num_frames,
            target_layers=IMPORTANT_LAYERS,
            rng=rng,
        )

        answer_text = internvl.get_answer(
            video_path,
            question_for_inference,
            qa_frame_indices,
            duration,
            qa_frame_times
        )

        # use YOUR decode_choice (do NOT change its signature)
        pred_idx = decode_choice(answer_text, num_choices=len(candidates))

        # clamp to the number of real choices WITHOUT modifying decode_choice
        if pred_idx < 0 or pred_idx >= len(candidates):
            pred_idx = -1

        ans_str = str(row["answer"]).strip().upper()
        gt_idx = (ord(ans_str[0]) - ord("A")) if ans_str else -1
        if gt_idx < 0 or gt_idx >= len(candidates):
            gt_idx = -1

        if pred_idx == gt_idx and pred_idx != -1:
            correct += 1
        total += 1

        qid = str(row["question_id"]).strip() if "question_id" in row.index else str(row_idx)

        # filename style (IDENTICAL): sanitized_question[:min(len,150)]_{videoID}_{qid}.md
        oq = _sanitize_for_filename(q_base)
        prefix = oq[:min(len(oq), 150)]
        out_path = os.path.join(args.out_dir, f"{prefix}_{video_id}_{qid}.md")

        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(f"Question: {q_base}\n\n")
            if args.use_subtitle:
                f.write(f"Subtitles: {subtitles}\n\n")

            f.write("Choices:\n")
            for i, c in enumerate(candidates):
                f.write(f"  {letters[i]}. {c}\n")
            f.write("\n")

            f.write(f"Reference Answer: {row['answer']}\n")
            f.write(f"Reference Answer (index): {gt_idx}\n\n")
            f.write(f"Video ID: {video_id}\n")
            f.write(f"Question ID: {qid}\n\n")

            # ONLY NEW FIELD (IDENTICAL)
            if "duration_group" in row.index:
                duration_val = row["duration_group"]
            else:
                duration_val = row["duration"] if "duration" in row.index else ""
            f.write(f"Duration: {duration_val}\n\n")

            f.write("Candidate frame indices (temporal): " + ", ".join(map(str, candidate_indices)) + "\n")
            f.write("Candidate frame scores (EM+GPR, temporal): " +
                    ", ".join(f"{candidate_scores[i]:.6f}" for i in range(len(candidate_indices))) + "\n")
            f.write("Final EM probs over candidate frames (temporal): " +
                    ", ".join(f"{final_probs[i]:.6f}" for i in range(len(candidate_indices))) + "\n\n")

            f.write("Frames actually used for QA (temporal): " + ", ".join(map(str, qa_frame_indices)) + "\n")
            f.write("QA frame times (s): " + ", ".join(f"{t:.3f}" for t in qa_frame_times) + "\n\n")

            f.write("Raw model output:\n")
            f.write(str(answer_text))
            f.write("\n\n")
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
