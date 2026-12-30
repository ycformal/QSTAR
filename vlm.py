import argparse
import ast
import copy
import csv
import gc
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from qstar_config import CONFIG


MODELS = {
    "llava": ("LLaVA-NeXT-Video-7B", "llava-hf/LLaVA-NeXT-Video-7B-hf", "next"),
    "videollama": ("VideoLLaMA3-7B", "DAMO-NLP-SG/VideoLLaMA3-7B", "videollama"),
    "qwen25": ("Qwen2.5-VL-7B", "Qwen/Qwen2.5-VL-7B-Instruct", "qwen25"),
    "internvl": ("InternVL3.5-8B", "OpenGVLab/InternVL3_5-8B", "internvl"),
    "qwen": ("LLaVA-Video-7B-Qwen2", "lmms-lab/LLaVA-Video-7B-Qwen2", "llava_video"),
    "qwen25_32b": ("Qwen2.5-VL-32B", "Qwen/Qwen2.5-VL-32B-Instruct", "qwen25"),
    "llava34b": ("LLaVA-NeXT-Video-34B", "llava-hf/LLaVA-NeXT-Video-34B-hf", "next"),
    "internvl38b": ("InternVL3.5-38B", "OpenGVLab/InternVL3_5-38B", "internvl"),
    "qwen_72b": ("LLaVA-Video-72B-Qwen2", "lmms-lab/LLaVA-Video-72B-Qwen2", "llava_video"),
    "qwen25_72b": ("Qwen2.5-VL-72B", "Qwen/Qwen2.5-VL-72B-Instruct", "qwen25"),
    "internvl78b": ("InternVL3-78B", "OpenGVLab/InternVL3-78B", "internvl"),
}
DATASETS = {
    "nextqa": "NExTVideo",
    "egoschema": "egoschema",
    "lvb": "LongVideoBench",
    "mlvu": "MLVU",
    "videomme": "VideoMME",
}


@dataclass(frozen=True)
class Sample:
    path: Path
    video_id: str
    reference: int
    question: str
    logged_question: str
    stem: str
    subtitles: str = ""
    duration: str = ""
    without_subtitles: str = ""


def model_key(value):
    value = re.sub(r"^qwenvl-2\.5-", "Qwen2.5-VL-", value, flags=re.I)
    for name, (label, repo, _) in MODELS.items():
        if value.lower() in (name, label.lower(), repo.lower(), repo.split("/")[-1].lower()):
            return name
    if value.lower() == "all":
        return "all"
    raise argparse.ArgumentTypeError(f"Unknown model {value}. Choose from {', '.join(MODELS)}.")


def choices_text(choices, separator=", "):
    return separator.join(f"{chr(65+i)}. {text}" for i, text in enumerate(choices))


def subtitle_text(root, video_id, raw):
    path = root / f"{video_id}_en.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if raw:
        return str(data)
    return "\n".join(
        f'{item["start"]} - {item["end"]}\t{item["line"]}' if "line" in item
        else f'{item["timestamp"][0]}s - {item["timestamp"][1]}s\t{item["text"]}'
        for item in data
    )


def mme_subtitles(path):
    if not path.is_file():
        return "No subtitles available"
    pattern = re.compile(r'<font color="white" size=".72c">(.*?)</font>')
    with path.open(encoding="utf-8") as stream:
        return "\n".join(match[1] for line in stream if (match := pattern.search(line)))


def build_sample(dataset, model, row, videos, subtitles):
    title = row["question"].capitalize()
    if dataset == "nextqa":
        vid = str(row["video"])
        title += "?"
        question = title + " Choices: " + choices_text([row[f"a{i}"] for i in range(5)])
        return Sample(videos / f"{vid}.mp4", vid, int(row["answer"]), question, title, title)
    if dataset == "egoschema":
        vid = row["q_uid"]
        if not (model.startswith("internvl") or model == "qwen_72b"):
            title += "?"
        question = title + " Choices: " + choices_text([row[f"option{i}"] for i in range(5)])
        return Sample(videos / f"{vid}.mp4", vid, int(row["answer"]), question, question, question)
    if dataset == "lvb":
        vid = row["video_id"]
        clean = re.sub(r"@[^-]+-", "", vid)
        raw = model.startswith("internvl")
        subs = subtitle_text(subtitles, clean, raw)
        prefix = "" if subs is None else f"Subtitles from the video:\n{subs}\n"
        question = prefix + "Answer the question: " + title
        question += "\nChoices: " + choices_text(row["candidates"])
        if not raw:
            question += "\nDirectly give me your choice:"
        return Sample(videos / f"{clean}.mp4", vid, int(row["correct_choice"]),
                      question, question, title, subs or "")
    title = row["question"].strip().capitalize()
    if dataset == "mlvu":
        vid = row["video_id"]
        question = title + "\nChoices: " + choices_text([row[f"a{i}"] for i in range(6)])
        question += "\nDirectly give me your choice (A-F):"
        return Sample(videos / vid, vid, int(row["answer"]), question, question, title)
    if dataset == "videomme":
        vid = row["videoID"]
        choices = ast.literal_eval(row["options"])
        subs = mme_subtitles(subtitles / f"{vid}.srt")
        plain = title + "\nChoices: " + choices_text(choices, "\n")
        plain += "\nDirectly give me your choice (A, B, C, D, etc.):"
        question = "This video's subtitles are listed below: \n" + subs + "\n" + plain
        return Sample(videos / f"{vid}.mp4", vid, ord(row["answer"]) - 65,
                      question, question, title, subs, row["duration"], plain)
    raise ValueError(dataset)


def samples(dataset, model, data_root, annotations=None, video_root=None, subtitle_root=None):
    root = Path(data_root) / DATASETS[dataset]
    videos = Path(video_root) if video_root else root / "videos"
    subs = Path(subtitle_root) if subtitle_root else root / ("subtitle" if dataset == "videomme" else "subtitles")
    ann = Path(annotations) if annotations else root / ("lvb_val.json" if dataset == "lvb" else "test.csv")
    with ann.open(encoding="utf-8-sig", newline="") as stream:
        rows = json.load(stream) if dataset == "lvb" else csv.DictReader(stream)
        for row in rows:
            yield build_sample(dataset, model, row, videos, subs)


def decode_choice(text, dataset):
    letters = "ABCDE"
    if dataset in ("mlvu", "videomme"):
        letters += "F"
        text += "."
    present = set(letters).intersection(text)
    for index, letter in enumerate(letters):
        if letter + "." in text or present == {letter}:
            return str(index)
    return text


def format_result(sample, dataset, answers):
    fields = [("Question", sample.logged_question), ("Reference Answer", sample.reference),
              ("Video ID", sample.video_id)]
    if dataset == "lvb":
        fields.append(("Subtitles", sample.subtitles))
    if dataset == "videomme":
        fields.extend([("Subtitle", sample.subtitles), ("Duration", sample.duration),
                       ("Answer_subtitle", answers[0]), ("Answer_wo_subtitle", answers[1])])
    else:
        fields.append(("Answer", answers[0]))
    return "".join(f"{key}: {value}\n\n" for key, value in fields)


def result_name(sample, dataset):
    stem = sample.stem.replace(" ", "_").replace("/", "_slash_")[:150]
    vid = re.sub(r"@[^-]+-", "", sample.video_id) if dataset == "lvb" else sample.video_id
    suffix = f"_{vid}"
    if dataset in ("lvb", "mlvu"):
        suffix += "_" + hashlib.md5(sample.question.encode(), usedforsecurity=False).hexdigest()
    suffix = re.sub(r'[\\/\x00-\x1f]', "_", suffix)
    stem = re.sub(r'[\\\x00-\x1f]', "_", stem)
    stem = stem.encode()[:245 - len(suffix.encode())].decode(errors="ignore")
    name = stem + suffix + ".md"
    if os.name == "nt":
        name = re.sub(r'[<>:"|?*]', "_", name)
    return name


class Video:
    def __init__(self, path, sampling):
        import cv2

        self.file_path = path
        self.sampling = sampling
        cap = cv2.VideoCapture(path)
        try:
            if not cap.isOpened():
                raise ValueError(f"Could not open video file: {path}")
            self.fps = cap.get(cv2.CAP_PROP_FPS)
            self.frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            self.duration = self.frame_count / self.fps
        finally:
            cap.release()

    def extract_frame(self, t):
        import cv2

        if t < 0 or t > self.duration:
            raise ValueError("Frame time is outside the clip")
        cap = cv2.VideoCapture(self.file_path)
        try:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, frame = cap.read()
        finally:
            cap.release()
        if not ok:
            raise ValueError(f"Failed to extract frame at {t} seconds")
        return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    def extract_all_frames(self, max_frame_num):
        frames, times = [], []
        if self.duration <= 0:
            return frames, times
        n = min(int(self.duration), max_frame_num) if self.sampling == "duration" else max_frame_num
        for i in range(n):
            t = 0.0 if n == 1 else (i / (n - 1)) * (self.duration - 1e-2)
            try:
                frames.append(self.extract_frame(t))
            except ValueError:
                break
            times.append(t)
        return frames, times


def split_model_internvl(path):
    from transformers import AutoConfig

    count = torch.cuda.device_count()
    layers = AutoConfig.from_pretrained(path, trust_remote_code=True).llm_config.num_hidden_layers
    per_gpu = math.ceil(layers / (count - 0.5))
    devices = {}
    current = 0
    for gpu in range(count):
        for _ in range(math.ceil(per_gpu * 0.5) if gpu == 0 else per_gpu):
            devices[f"language_model.model.layers.{current}"] = gpu
            current += 1
    for key in ("vision_model", "mlp1", "language_model.model.tok_embeddings",
                "language_model.model.embed_tokens", "language_model.output",
                "language_model.model.norm", "language_model.model.rotary_emb",
                "language_model.lm_head", f"language_model.model.layers.{layers-1}"):
        devices[key] = 0
    return devices


class VLMInterpreter:
    def __init__(self, name, spec, max_frames, sampling):
        if not torch.cuda.is_available():
            raise RuntimeError("vidagent inference requires CUDA.")
        self.name = name
        self.device = "cuda"
        self.max_frames = max_frames
        self.sampling = sampling
        label, path, self.family = spec
        print(f"Loading {label} from {path}", flush=True)
        if self.family == "llava_video":
            from llava.model.builder import load_pretrained_model

            kwargs = {"torch_dtype": "bfloat16", "device_map": "auto"} if name == "qwen_72b" else {}
            self.tokenizer, self.model, self.image_processor, _ = load_pretrained_model(
                path, None, "llava_qwen", **kwargs
            )
            if name == "qwen":
                self.model.to(self.device)
        elif self.family == "next":
            from transformers import LlavaNextVideoForConditionalGeneration, LlavaNextVideoProcessor

            self.processor = LlavaNextVideoProcessor.from_pretrained(path)
            self.model = LlavaNextVideoForConditionalGeneration.from_pretrained(
                path, torch_dtype=torch.float16, low_cpu_mem_usage=True
            ).to(self.device)
        elif self.family == "videollama":
            from transformers import AutoModelForCausalLM, AutoProcessor

            self.model = AutoModelForCausalLM.from_pretrained(
                path, trust_remote_code=True, device_map="auto", torch_dtype=torch.bfloat16,
                attn_implementation="flash_attention_2"
            ).to(self.device)
            self.processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)
        elif self.family == "internvl":
            from transformers import AutoModel, AutoTokenizer
            import torchvision.transforms as T
            from torchvision.transforms.functional import InterpolationMode

            devices = split_model_internvl(path) if name == "internvl78b" else "auto"
            self.model = AutoModel.from_pretrained(
                path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, use_flash_attn=True,
                trust_remote_code=True, device_map=devices
            )
            if name == "internvl":
                self.model.to(self.device)
            self.tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, use_fast=False)
            self.transform = T.Compose([
                T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
                T.Resize((448, 448), interpolation=InterpolationMode.BICUBIC),
                T.ToTensor(),
                T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
            ])
        elif self.family == "qwen25":
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                path, torch_dtype="auto", device_map="auto"
            )
            if name != "qwen25_72b":
                self.model.to(self.device)
            self.processor = AutoProcessor.from_pretrained(path)
        else:
            raise ValueError(name)
        self.model.eval()

    def answer(self, path, question):
        video = Video(path, self.sampling)
        try:
            with torch.no_grad():
                return getattr(self, "predict_" + self.family)(video, question)
        finally:
            torch.cuda.empty_cache()
            gc.collect()

    def predict_internvl(self, video, question):
        frames, times = video.extract_all_frames(self.max_frames)
        if not frames:
            return "Sorry, I couldn't extract frames from the provided video clip."
        pixels = torch.stack([self.transform(img.resize((448, 448))) for img in frames])
        pixels = pixels.to(torch.bfloat16).to(self.device)
        prefix = "".join(f"Frame{i+1}: <image>\n" for i in range(len(frames)))
        hint = (f"The clip is {video.duration:.2f}s long; "
                f"frames were sampled at times: {', '.join(f'{t:.2f}s' for t in times)}.\n")
        return self.model.chat(
            self.tokenizer, pixels, prefix + hint + question,
            dict(max_new_tokens=32, do_sample=True), num_patches_list=[1] * len(frames)
        )

    def predict_llava_video(self, video, question):
        from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
        from llava.conversation import conv_templates
        from llava.mm_utils import tokenizer_image_token

        frames, times = video.extract_all_frames(self.max_frames)
        frames_np = np.stack([np.array(img) for img in frames])
        timestamp = ",".join(f"{t:.2f}s" for t in times)
        pixels = self.image_processor.preprocess(frames_np, return_tensors="pt")["pixel_values"].to(self.device)
        pixels = pixels.cuda().bfloat16() if self.name == "qwen_72b" else pixels.half()
        hint = (f"The video lasts for {video.duration:.2f} seconds, "
                f"and {pixels.shape[1]} frames are uniformly sampled at {timestamp}. ")
        text = DEFAULT_IMAGE_TOKEN + "\n" + hint + "\n" + question
        conv = copy.deepcopy(conv_templates["qwen_1_5"])
        conv.append_message(conv.roles[0], text)
        conv.append_message(conv.roles[1], None)
        ids = tokenizer_image_token(conv.get_prompt(), self.tokenizer, IMAGE_TOKEN_INDEX,
                                    return_tensors="pt").unsqueeze(0).to(self.device)
        outputs = self.model.generate(ids, images=[pixels], modalities=["video"],
                                      do_sample=False, temperature=0.0, max_new_tokens=512)
        return self.tokenizer.batch_decode(outputs, skip_special_tokens=True)[0].strip()

    def predict_next(self, video, question):
        frames, _ = video.extract_all_frames(self.max_frames)
        frames_np = np.stack([np.array(img) for img in frames])
        conversation = [{"role": "user", "content": [
            {"type": "text", "text": question}, {"type": "video"}
        ]}]
        prompt = self.processor.apply_chat_template(conversation, add_generation_prompt=True)
        inputs = self.processor(text=prompt, videos=frames_np, padding=True,
                                return_tensors="pt").to(self.device)
        outputs = self.model.generate(**inputs, max_new_tokens=32, do_sample=False)
        answer = self.processor.decode(outputs[0], skip_special_tokens=True).strip()
        if "ASSISTANT:" in answer:
            answer = answer.split("ASSISTANT:")[1].strip()
        elif "assistant" in answer:
            answer = answer.split("assistant")[1].strip()
        return answer

    def predict_videollama(self, video, question):
        conversation = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": [
                {"type": "video", "video": {"video_path": video.file_path, "fps": 1,
                                             "max_frames": self.max_frames}},
                {"type": "text", "text": question}
            ]}
        ]
        inputs = self.processor(conversation=conversation, return_tensors="pt")
        inputs = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
        ids = self.model.generate(**inputs, max_new_tokens=32)
        return self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip()

    def predict_qwen25(self, video, question):
        from qwen_vl_utils import process_vision_info

        messages = [{"role": "user", "content": [
            {"type": "video", "video": video.file_path, "max_frames": self.max_frames},
            {"type": "text", "text": question}
        ]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos, options = process_vision_info(messages, return_video_kwargs=True)
        inputs = self.processor(text=[text], images=images, videos=videos, padding=True,
                                return_tensors="pt", **options).to(self.device)
        ids = self.model.generate(**inputs, max_new_tokens=32, do_sample=False)
        answer = self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        return answer.split("assistant")[-1].strip()


def infer(model, sample, dataset):
    prompts = [sample.question]
    if dataset == "videomme":
        prompts.append(sample.without_subtitles)
    return [decode_choice(model.answer(str(sample.path), prompt), dataset) for prompt in prompts]


def run(args):
    inputs = samples(args.dataset, args.model, args.data_root, args.annotations,
                     args.video_root, args.subtitle_root)
    stop = args.start + args.max_samples if args.max_samples > 0 else None
    out = args.out_dir or Path(f"results_{args.model}_{args.dataset}_{args.num_frames}frms")
    predictor = None
    count = 0
    for index, sample in enumerate(islice(inputs, args.start, stop), args.start):
        count += 1
        path = out / result_name(sample, args.dataset)
        if not sample.path.is_file():
            raise FileNotFoundError(sample.path)
        if path.exists():
            if args.resume:
                print(f"[{index}] Already saved {path.name}", flush=True)
                continue
            raise FileExistsError(f"{path} already exists. Choose a fresh --out_dir or use --resume.")
        if predictor is None:
            random.seed(args.seed)
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            predictor = VLMInterpreter(args.model, MODELS[args.model], args.num_frames, args.sampling)
            out.mkdir(exist_ok=True, parents=True)
        answers = infer(predictor, sample, args.dataset)
        temp = path.with_suffix(".tmp")
        temp.write_text(format_result(sample, args.dataset, answers), encoding="utf-8")
        temp.replace(path)
        print(f"[{index}] {sample.video_id}  {' / '.join(answers)}", flush=True)
    if not count:
        raise ValueError("No rows in the requested range")
    evaluate_results(out, args.dataset)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Direct video question answering with the vidagent backends.")
    parser.add_argument("--model", type=model_key, required=True, help="Model key, display name, checkpoint ID or all")
    parser.add_argument("--dataset", choices=DATASETS, default="nextqa")
    parser.add_argument("--data-root", type=Path, default=Path("../vidagent/dataset"))
    parser.add_argument("--annotations", "--csv", "--json", type=Path)
    parser.add_argument("--video_root", "--video-root", type=Path)
    parser.add_argument("--subtitle_root", "--subtitle-root", type=Path)
    parser.add_argument("--out_dir", "--out-dir", type=Path)
    parser.add_argument("--num_frames", "--num-frames", type=int, default=CONFIG["frames_per_iteration"])
    parser.add_argument("--sampling", choices=("fixed", "duration"), default="fixed")
    parser.add_argument("--seed", type=int, default=CONFIG["seed"])
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--max_samples", "--max-samples", type=int, default=-1)
    parser.add_argument("--resume", action="store_true")
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    if args.num_frames < 1 or args.start < 0 or not 0 <= args.seed < 2**32:
        parser.error("Invalid frame count, start or seed")
    if args.model == "all":
        for name in MODELS:
            cmd = [sys.executable, str(Path(__file__).resolve()), *argv, "--model", name]
            if args.out_dir:
                cmd.extend(["--out-dir", str(args.out_dir / name)])
            subprocess.run(cmd, check=True)
    else:
        run(args)


def score_result(text, dataset):
    ref = re.search(r"^Reference Answer: (.+)$", text, re.M)
    if not ref:
        return None
    reference = re.sub(r"\W+", " ", ref[1])
    if dataset == "videomme":
        duration = re.search(r"^Duration: (.+)$", text, re.M)
        plain = re.search(r"^Answer_wo_subtitle: (.*)$", text, re.M)
        sub = re.search(r"^Answer_subtitle: (.*)$", text, re.M)
        if not (duration and plain and sub):
            return None
        group, predictions = duration[1], (plain[1], sub[1])
    else:
        pred = re.search(r"^Answer: (.*)$", text, re.M)
        group, predictions = "", (pred[1] if pred else "",)
    scores = []
    for answer in predictions:
        if "error" in answer:
            return None
        for i, letter in enumerate("ABCDEF"):
            if letter + "." in answer + ".":
                answer = str(i)
                break
        scores.append(int(answer == reference))
    return group, scores


def evaluate_results(out_dir, dataset):
    totals = Counter()
    correct = Counter()
    for path in Path(out_dir).glob("*.md"):
        result = score_result(path.read_text(encoding="utf-8"), dataset)
        if result is None:
            continue
        duration, scores = result
        for group in (("all", duration) if duration else ("all",)):
            totals[group] += 1
            for i, score in enumerate(scores):
                correct[group, i] += score
    if not totals:
        print("No scorable predictions.")
    if dataset == "videomme":
        print("Video-MME accuracy without subtitles / with subtitles")
    for group in ("short", "medium", "long", "all"):
        n = totals[group]
        if n:
            values = [correct[group, i] for i in range(2 if dataset == "videomme" else 1)]
            label = group if dataset == "videomme" else "Accuracy"
            print(f"{label} " + " / ".join(f"{k}/{n} ({100 * k / n:.2f}%)" for k in values))
    return correct, totals


if __name__ == "__main__":
    main()
