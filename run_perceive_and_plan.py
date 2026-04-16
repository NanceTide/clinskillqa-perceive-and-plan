#!/usr/bin/env python3
"""
Perceive-and-Plan (Open-source release)
- Stage I: saliency-guided visual description
- Stage II: temporal ordering with fresh conversation
"""

import base64
import json
import os
import re
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from openai import OpenAI
from PIL import Image


BLS_RULES_LIBRARY = """
R1 Fine actions: Do not conflate similar poses - tap-shoulder / responsiveness check != head-tilt-chin-lift; ear-to-mouth listening != positive-pressure ventilation; locating the compression point != performing compressions. Use hand shape and contact site: fingers together at neck side -> pulse check; stacked hands on mid-sternum -> compressions or landmarking.
R2 Object/clothing state: Track zipper (closed / half-open / full-open), fabric coverage, BVM mask on face vs hovering, bag squeeze vs idle, packaging/gauze appearing. AED pads: count is monotone non-decreasing (0->1->2); never infer time from one frame alone - compare states across images.
R3 Space & posture: Prefer distance-to-contact cues - mask floating vs sealed; standing back vs kneeling/bent-over performing. When visuals support it, follow "approach -> contact -> deliver care."
R4 Clinical direction: In BLS simulation, exposure (unzip/open) usually precedes late modesty (re-zip/cover). End-of-scene cues: examiner crouched/writing, supplies stowed; early cues: no patient contact, setup not finished.
R5 Guideline variants: C-A-B vs special contexts may differ; still keep assessment (responsiveness, breathing, pulse as shown) before compressions/ventilation unless images clearly depict a mandated variant.
R6 Dependencies: Honor visible prerequisites - airway maneuver before rescue breaths when both appear; peel backing before pad adhesion; pads placed before analyze/shock as applicable.
R7 Priorities: Do not rank prolonged hygiene or full equipment assembly before patient assessment in emergency BLS unless images explicitly show that order.
R8 All people: Note examiner/assistant posture (standing vs crouched, documenting) as weak time anchors, not only the main operator.
R9 Metadata: If sample ID or scenario text is provided, use it as a soft prior - never override clear visual state.
R10 Evidence vs theory: If strong visual state progression conflicts with generic textbook defaults, prefer the visible timeline (pads, zipper, coverage).
R11 Continuity: Across the true timeline, adhered pads do not decrease; irreversible steps (tear package, peel backing) do not reverse; during exposure, coverage should not increase until recovery/modesty unless images show interruption.
""".strip()

CLINICAL_STATE_CHECKLIST = """
Check the following state transitions before you lock the chronological order:
1. EXPOSURE: If one frame shows closed or partially fastened clothing/zipper and another shows an open chest, the less-exposed frame MUST precede the more exposed one.
2. AED PADS: If any frame shows pad(s) adhered to the chest, every later frame in the true timeline MUST still show those pads adhered (count never decreases).
3. AIRWAY THEN BVM: Rescue breathing with BVM mask sealed on the face MUST be preceded by a visible airway maneuver when both appear across sequence.
""".strip()

IMAGE_DESCRIPTION_PROMPT = (
    "### KEY CLINICAL RULES (STRICT) ###\n"
    "- Assessment steps always come before intervention steps.\n"
    "- Chest: covered -> partially exposed -> fully exposed; re-covering (zipping up) is near the end.\n"
    "- AED: package -> peel -> apply -> connect/analyze; adhered pads never decrease.\n"
    "- BVM: prepare -> mask sealed on face -> squeeze bag; if mask not on face, it is not ventilation.\n"
    "- CPR: pulse check before compressions; compressions only after full chest exposure.\n"
    "\n"
    "### EXTENDED VISUAL & LOGIC RULES (STRICT) ###\n"
    + BLS_RULES_LIBRARY
    + "\n\n"
    "Role and Task\n"
    "You are an experienced emergency medical training examiner. Analyze each image and provide objective detailed description.\n"
    "Dimension 1: Operator Position and Posture\n"
    "Dimension 2: Core Hand Movements\n"
    "Dimension 3: Medical Equipment Status\n"
    "Dimension 4: Manikin Surface Features\n"
    "Output one block per image as 'Image X:'; keep concise and evidence-grounded."
)

BLS_SALIENCY_PROMPT_SUPPLEMENT = (
    "\n\n### SALIENCY INSETS (STRICT) ###\n"
    "Each image is a single composite from one moment: full scene + two insets.\n"
    "Top-right red border inset = head/neck zoom. Bottom-right blue border inset = chest/hands/AED/BVM zoom.\n"
    "Integrate global context with both inset details; do not treat insets as unrelated scenes.\n"
)

SORT_PROMPT_TEMPLATE = (
    "You are an expert in emergency medical procedures (e.g. BLS). "
    "Below you are given {num} images of a clinical procedure (labeled in order as {ids_str}). "
    "The images are NOT in chronological order.\n\n"
    "### EXTENDED VISUAL & LOGIC RULES (STRICT) ###\n"
    + BLS_RULES_LIBRARY
    + "\n\n### CLINICAL STATE TRANSITION CHECKLIST (STRICT) ###\n"
    + CLINICAL_STATE_CHECKLIST
    + "\n\n"
    "Before outputting SORTED_ORDER, provide concise evidence-based rationale.\n"
    "Then output exactly one line:\n"
    "SORTED_ORDER: [\"X\", \"Y\", \"Z\", ...]\n\n"
    "Descriptions:\n{descriptions_block}"
)


def build_multi_image_prompt(image_ids: List[str], roi_mode: str = "none") -> str:
    sorted_ids = sorted(image_ids)
    ids_str = ", ".join(sorted_ids)
    n_logical = len(sorted_ids)
    per_label = f"The images are labeled in order as: {ids_str}."
    roi_extra = ""
    if (roi_mode or "none").strip().lower() == "saliency_pip":
        per_label = (
            f"There are {n_logical} images, labeled in order: {ids_str}. "
            "Each image is a single composite with full-frame background plus two insets "
            "(top-right red=head, bottom-right blue=chest), same timestamp."
        )
        roi_extra = BLS_SALIENCY_PROMPT_SUPPLEMENT
    return (
        f"You are given visual input for {n_logical} scene(s). {per_label}\n"
        "For each logical image, output one description block with heading 'Image X:'.\n\n"
        f"{IMAGE_DESCRIPTION_PROMPT}{roi_extra}"
    )


@dataclass
class Settings:
    api_key: str
    base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    model_id: str = "qwen3.6-plus"
    data_dir: str = "/root/autodl-tmp/clinskill"
    input_json: str = "/root/autodl-tmp/clinskill/BLS_input.json"
    output_json: str = "./outputs/predictions_perceive_and_plan.json"
    request_timeout: int = 300
    max_retries: int = 5
    delay_seconds: int = 2
    roi_enhance_mode: str = "saliency_pip"
    start_index: int = 0
    end_index: Optional[int] = None


def load_settings() -> Settings:
    api_key = os.getenv("BAILIAN_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Missing BAILIAN_API_KEY. Set it in environment variables.")
    return Settings(
        api_key=api_key,
        base_url=os.getenv("BAILIAN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        model_id=os.getenv("MODEL_ID", "qwen3.6-plus"),
        data_dir=os.getenv("DATA_DIR", "/root/autodl-tmp/clinskill"),
        input_json=os.getenv("INPUT_JSON", "/root/autodl-tmp/clinskill/BLS_input.json"),
        output_json=os.getenv("OUTPUT_JSON", "./outputs/predictions_perceive_and_plan.json"),
        request_timeout=int(os.getenv("REQUEST_TIMEOUT", "300")),
        max_retries=int(os.getenv("MAX_RETRIES", "5")),
        delay_seconds=int(os.getenv("DELAY_SECONDS", "2")),
        roi_enhance_mode=os.getenv("ROI_ENHANCE_MODE", "saliency_pip"),
        start_index=int(os.getenv("START_INDEX", "0")),
        end_index=int(os.getenv("END_INDEX")) if os.getenv("END_INDEX") else None,
    )


def image_to_data_url(path: str) -> str:
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


def build_saliency_composite(image_path: str, out_path: str) -> str:
    with Image.open(image_path) as im:
        base = im.convert("RGB")
        w, h = base.size
        head = base.crop((int(0.05 * w), int(0.05 * h), int(0.45 * w), int(0.55 * h)))
        chest = base.crop((int(0.25 * w), int(0.40 * h), int(0.75 * w), int(0.85 * h)))
        head = head.resize((int(0.3 * w), int(0.3 * w * head.height / max(1, head.width))))
        chest = chest.resize((int(0.3 * w), int(0.3 * w * chest.height / max(1, chest.width))))

        # Red border for head inset
        head_box = Image.new("RGB", (head.width + 6, head.height + 6), (255, 60, 60))
        head_box.paste(head, (3, 3))
        # Blue border for chest inset
        chest_box = Image.new("RGB", (chest.width + 6, chest.height + 6), (40, 120, 255))
        chest_box.paste(chest, (3, 3))

        canvas = base.copy()
        margin = 8
        canvas.paste(head_box, (w - head_box.width - margin, margin))
        canvas.paste(chest_box, (w - chest_box.width - margin, h - chest_box.height - margin))
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        canvas.save(out_path, quality=95, optimize=True)
    return out_path


def parse_sorted_order(text: str) -> Optional[List[str]]:
    m = re.search(r"SORTED_ORDER\s*:\s*(\[[^\]]+\])", text, re.IGNORECASE | re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError:
        return None


class PerceiveAndPlanRunner:
    def __init__(self, settings: Settings):
        self.s = settings
        self.client = OpenAI(
            api_key=self.s.api_key,
            base_url=self.s.base_url,
            timeout=self.s.request_timeout,
        )

    def _chat(self, messages: List[dict], temperature: float, max_tokens: int) -> str:
        last_err = None
        for i in range(self.s.max_retries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.s.model_id,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=False,
                )
                return (resp.choices[0].message.content or "").strip()
            except Exception as e:
                last_err = e
                if i < self.s.max_retries - 1:
                    time.sleep((i + 1) * 2)
        raise RuntimeError(f"API call failed after retries: {last_err}")

    def describe_group(self, sample_id: str, image_paths: Dict[str, str]) -> str:
        prompt = build_multi_image_prompt(sorted(image_paths.keys()), roi_mode=self.s.roi_enhance_mode)
        content = [{"type": "text", "text": prompt}]
        for img_id in sorted(image_paths.keys()):
            path = image_paths[img_id]
            if self.s.roi_enhance_mode == "saliency_pip":
                path = build_saliency_composite(
                    path, os.path.join("outputs", "roi_temp", f"{sample_id}_{img_id}_pip.jpg")
                )
            content.append({"type": "text", "text": f"Image {img_id}"})
            content.append({"type": "image_url", "image_url": {"url": image_to_data_url(path)}})
        messages = [{"role": "user", "content": content}]
        return self._chat(messages, temperature=0.6, max_tokens=4096)

    def sort_group(self, image_paths: Dict[str, str], descriptions: str) -> Tuple[str, Optional[List[str]]]:
        ids = sorted(image_paths.keys())
        prompt = SORT_PROMPT_TEMPLATE.format(
            num=len(ids),
            ids_str=", ".join(ids),
            descriptions_block=descriptions,
        )
        content = [{"type": "text", "text": prompt}]
        for img_id in ids:
            content.append({"type": "image_url", "image_url": {"url": image_to_data_url(image_paths[img_id])}})
        messages = [{"role": "user", "content": content}]
        output = self._chat(messages, temperature=0.2, max_tokens=2048)
        return output, parse_sorted_order(output)

    def run(self) -> None:
        with open(self.s.input_json, "r", encoding="utf-8") as f:
            data = json.load(f)

        os.makedirs(os.path.dirname(self.s.output_json) or ".", exist_ok=True)
        results = []
        if os.path.isfile(self.s.output_json):
            with open(self.s.output_json, "r", encoding="utf-8") as f:
                results = json.load(f)

        end_index = self.s.end_index if self.s.end_index is not None else len(data)
        end_index = min(end_index, len(data))

        for i in range(self.s.start_index, end_index):
            item = data[i]
            sample_id = item["sample_id"]
            image_paths = {
                img["image_id"]: os.path.join(self.s.data_dir, "BLS", sample_id, f"{img['image_id']}.jpg")
                for img in item["input_images"]
            }
            print(f"[{i+1}/{end_index}] {sample_id}: describe -> sort")
            descriptions = self.describe_group(sample_id, image_paths)
            rationale, sorted_order = self.sort_group(image_paths, descriptions)
            rec = {
                "sample_id": sample_id,
                "descriptions": descriptions,
                "explanation": rationale,
                "sorted_order": sorted_order,
                "error": None,
            }
            if i < len(results):
                results[i] = rec
            else:
                results.append(rec)
            with open(self.s.output_json, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            time.sleep(self.s.delay_seconds)


if __name__ == "__main__":
    settings = load_settings()
    runner = PerceiveAndPlanRunner(settings)
    runner.run()
