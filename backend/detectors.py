import io
import json
import math
import os
import re
import tempfile
from typing import Any, Dict, List, Optional

import cv2
import librosa
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

# --- Optional Cryptographic & Provenance Libraries ---
try:
    import c2pa
    HAS_C2PA = True
except ImportError:
    HAS_C2PA = False

try:
    from google import genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

try:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

try:
    from audioseal import AudioSeal
    HAS_AUDIOSEAL = True
except ImportError:
    HAS_AUDIOSEAL = False

try:
    from imwatermark import WatermarkDecoder
    HAS_IMWATERMARK = True
except ImportError:
    HAS_IMWATERMARK = False

# --- Optional Local PyTorch Deepfake Models ---
try:
    from models import (
        AudioDeepfakeDetector,
        ImageDeepfakeDetector,
        VideoDeepfakeDetector,
    )
    HAS_LOCAL_MODELS = True
except ImportError:
    HAS_LOCAL_MODELS = False


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Singleton caches so models load once at startup/first request
_TEXT_MODEL_CACHE: Dict[str, Any] = {"loaded": False, "tokenizer": None, "model": None, "name": ""}
_VISION_AUDIO_CACHE: Dict[str, Any] = {"loaded": False, "img": None, "vid": None, "aud": None}

IMG_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def _get_genai_client():
    api_key = os.getenv("GEMINI_API_KEY")
    if HAS_GENAI and api_key and api_key != "your_gemini_api_key_here":
        return genai.Client(api_key=api_key)
    return None


def _get_nlp_text_detector():
    """Lazy-loads and caches the Hugging Face NLP transformer for AI text detection."""
    if _TEXT_MODEL_CACHE["loaded"]:
        return _TEXT_MODEL_CACHE["tokenizer"], _TEXT_MODEL_CACHE["model"], _TEXT_MODEL_CACHE["name"]

    _TEXT_MODEL_CACHE["loaded"] = True
    if not HAS_TRANSFORMERS:
        return None, None, ""

    # Default: roberta-base-openai-detector (or override with e.g. desklib/ai-text-detector-v1.01)
    model_name = os.getenv("TEXT_DETECTOR_MODEL", "roberta-base-openai-detector")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name).to(DEVICE).eval()
        _TEXT_MODEL_CACHE["tokenizer"] = tokenizer
        _TEXT_MODEL_CACHE["model"] = model
        _TEXT_MODEL_CACHE["name"] = model_name
        return tokenizer, model, model_name
    except Exception as exc:
        print(f"[WARN] Could not load NLP text detector '{model_name}': {exc}")
        return None, None, ""


def _get_vision_audio_models():
    """Lazy-loads your PyTorch ConvNeXt, EfficientNet+BiLSTM, and Wav2Vec2 models."""
    if _VISION_AUDIO_CACHE["loaded"]:
        return _VISION_AUDIO_CACHE["img"], _VISION_AUDIO_CACHE["vid"], _VISION_AUDIO_CACHE["aud"]

    _VISION_AUDIO_CACHE["loaded"] = True
    if not HAS_LOCAL_MODELS:
        return None, None, None

    base_dir = os.path.dirname(os.path.abspath(__file__))
    try:
        img_w = os.path.join(base_dir, "weights", "image_detector.pth")
        vid_w = os.path.join(base_dir, "weights", "video_detector.pth")
        aud_w = os.path.join(base_dir, "weights", "audio_detector.pth")

        _VISION_AUDIO_CACHE["img"] = ImageDeepfakeDetector(weights_path=img_w).to(DEVICE).eval()
        _VISION_AUDIO_CACHE["vid"] = VideoDeepfakeDetector(weights_path=vid_w).to(DEVICE).eval()
        _VISION_AUDIO_CACHE["aud"] = AudioDeepfakeDetector(weights_path=aud_w).to(DEVICE).eval()
    except Exception as exc:
        print(f"[WARN] Local PyTorch deepfake models unavailable: {exc}")

    return _VISION_AUDIO_CACHE["img"], _VISION_AUDIO_CACHE["vid"], _VISION_AUDIO_CACHE["aud"]


# ==============================================================================
# 1. ENHANCED C2PA PROVENANCE PARSER (Images, Video, Audio)
# ==============================================================================

AI_DIGITAL_SOURCE_MARKERS = (
    "trainedalgorithmicmedia",
    "compositewithtrainedalgorithmicmedia",
    "algorithmicmedia",
    "ai_generated",
    "c2pa.ai",
)


def check_c2pa_manifest(file_path: str) -> Dict[str, Any]:
    """
    Performs structured C2PA Content Credentials verification:
    - Reads active manifest & ingredient chain
    - Checks cryptographic signature validation status
    - Inspects c2pa.actions digitalSourceType URIs (IPTC standard)
    - Identifies the signing AI generator (e.g., OpenAI, Adobe Firefly, Google, Midjourney)
    """
    if not HAS_C2PA:
        return {
            "checked": False,
            "found": False,
            "signature_valid": None,
            "ai_provenance_detected": False,
            "generator": "",
            "digital_source_types": [],
            "details": "c2pa-python not installed",
        }

    try:
        reader = c2pa.Reader(file_path)
        manifest_store = json.loads(reader.json())

        active_id = manifest_store.get("active_manifest")
        manifests = manifest_store.get("manifests", {})
        active_manifest = manifests.get(active_id, {}) if active_id else {}

        # Cryptographic signature validation status
        validation_status = manifest_store.get("validation_status", [])
        has_validation_errors = any(
            "error" in str(v.get("code", "")).lower() or "invalid" in str(v.get("code", "")).lower()
            for v in validation_status
            if isinstance(v, dict)
        )
        signature_valid = not has_validation_errors

        claim_generator = (
            active_manifest.get("claim_generator_info", [{}])[0].get("name")
            if isinstance(active_manifest.get("claim_generator_info"), list)
            and active_manifest.get("claim_generator_info")
            else active_manifest.get("claim_generator", "")
        )

        # Extract IPTC digitalSourceType URIs from c2pa.actions assertions
        source_types: List[str] = []
        for assertion in active_manifest.get("assertions", []):
            if "c2pa.actions" in str(assertion.get("label", "")):
                actions = assertion.get("data", {}).get("actions", [])
                for act in actions:
                    dst = act.get("digitalSourceType", "")
                    if dst:
                        source_types.append(dst)

        raw_str = json.dumps(manifest_store).lower()
        ai_flagged = any(marker in raw_str for marker in AI_DIGITAL_SOURCE_MARKERS)

        status_note = "valid signature" if signature_valid else "signature validation warning"
        if ai_flagged:
            details = f"C2PA AI provenance verified ({claim_generator or 'Unknown Generator'}, {status_note})"
        else:
            details = f"C2PA manifest present ({claim_generator or 'Camera/Editor'}, {status_note}, no AI claim)"

        return {
            "checked": True,
            "found": True,
            "signature_valid": signature_valid,
            "ai_provenance_detected": ai_flagged,
            "generator": str(claim_generator or ""),
            "digital_source_types": source_types,
            "details": details,
        }
    except Exception:
        return {
            "checked": True,
            "found": False,
            "signature_valid": None,
            "ai_provenance_detected": False,
            "generator": "",
            "digital_source_types": [],
            "details": "No C2PA manifest present (stripped or absent)",
        }


# ==============================================================================
# 2. NLP TEXT DETECTOR (Transformer + Stylometrics + Zero-Width Watermarks)
# ==============================================================================

ZERO_WIDTH_CHARS = {"\u200b", "\u200c", "\u200d", "\u2060", "\ufeff"}


def _detect_zero_width_watermark(text: str) -> Dict[str, Any]:
    found = [ch for ch in text if ch in ZERO_WIDTH_CHARS]
    ratio = len(found) / max(1, len(text))
    detected = len(found) >= 6 and ratio > 0.005
    return {
        "detected": detected,
        "count": len(found),
        "ratio": round(ratio, 5),
    }


def _compute_stylometric_signals(text: str) -> Dict[str, Any]:
    """Computes burstiness (sentence length variance) and lexical uniformity."""
    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if len(s.strip().split()) >= 2]
    words = re.findall(r"\b\w+\b", text.lower())

    if len(sentences) < 2 or len(words) < 15:
        return {"heuristic_ai_prob": 0.5, "burstiness": 0.5, "ttr": 0.5}

    sent_lengths = np.array([len(s.split()) for s in sentences], dtype=np.float32)
    mean_len = float(np.mean(sent_lengths))
    std_len = float(np.std(sent_lengths))
    burstiness = std_len / max(mean_len, 1e-6)
    type_token_ratio = len(set(words)) / max(1, len(words))

    score = 0.50
    if burstiness < 0.32:
        score += 0.16
    elif burstiness > 0.65:
        score -= 0.14

    if 0.42 <= type_token_ratio <= 0.62 and len(words) > 80:
        score += 0.08

    return {
        "heuristic_ai_prob": round(max(0.05, min(0.95, score)), 4),
        "burstiness": round(burstiness, 4),
        "ttr": round(type_token_ratio, 4),
    }


def _predict_nlp_transformer(text: str) -> Optional[Dict[str, Any]]:
    """
    Runs sliding-window chunk inference with the attached Hugging Face NLP model.
    Handles documents longer than 512 tokens without truncating tail paragraphs.
    """
    tokenizer, model, model_name = _get_nlp_text_detector()
    if tokenizer is None or model is None:
        return None

    tokens = tokenizer.encode(text, add_special_tokens=False)
    if not tokens:
        return None

    max_len = 510
    stride = 256
    chunks = [tokens[i : i + max_len] for i in range(0, len(tokens), stride)]
    if not chunks:
        chunks = [tokens[:max_len]]

    ai_probs: List[float] = []
    id2label = {int(k): str(v).lower() for k, v in getattr(model.config, "id2label", {}).items()}

    ai_idx = 0
    for idx, label in id2label.items():
        if any(tag in label for tag in ("fake", "ai", "generated", "machine", "gpt")):
            ai_idx = idx
            break
    else:
        ai_idx = 1 if len(id2label) == 2 and "human" in id2label.get(0, "") else 0

    with torch.no_grad():
        for chunk in chunks[:8]:
            input_ids = torch.tensor(
                [[tokenizer.cls_token_id or 0] + chunk + [tokenizer.sep_token_id or 2]],
                device=DEVICE,
            )
            outputs = model(input_ids=input_ids)
            probs = torch.softmax(outputs.logits, dim=-1)[0]
            ai_probs.append(float(probs[ai_idx].item()))

    mean_prob = float(np.mean(ai_probs))
    max_prob = float(np.max(ai_probs))
    blended_nlp = 0.75 * mean_prob + 0.25 * max_prob

    return {
        "model_name": model_name,
        "nlp_ai_prob": round(blended_nlp, 4),
        "chunk_count": len(ai_probs),
        "max_chunk_ai_prob": round(max_prob, 4),
    }


def analyze_text(text: str) -> Dict[str, Any]:
    """
    Combines:
    1. Steganographic zero-width watermark detection
    2. Attached NLP Transformer classifier (RoBERTa / custom HF detector)
    3. Stylometric burstiness & lexical uniformity analysis
    """
    clean_text = text.strip()
    zw_res = _detect_zero_width_watermark(clean_text)
    style_res = _compute_stylometric_signals(clean_text)
    nlp_res = _predict_nlp_transformer(clean_text)

    if zw_res["detected"]:
        ai_score = 99.0
        mode_used = "steganographic_text_watermark"
        generator = "Zero-Width Unicode Watermark"
    elif nlp_res is not None:
        fused = 0.85 * nlp_res["nlp_ai_prob"] + 0.15 * style_res["heuristic_ai_prob"]
        ai_score = round(fused * 100.0, 1)
        mode_used = f"nlp_transformer_hybrid ({nlp_res['model_name']})"
        generator = "LLM / Transformer Detected" if ai_score >= 65.0 else ""
    else:
        ai_score = round(style_res["heuristic_ai_prob"] * 100.0, 1)
        mode_used = "stylometric_heuristic_fallback"
        generator = ""

    ai_score = max(0.0, min(100.0, ai_score))
    human_score = round(100.0 - ai_score, 1)

    if zw_res["detected"]:
        verdict = "AI-Generated (Steganographic Watermark Verified)"
    elif ai_score >= 65.0:
        verdict = "Likely AI-Generated (NLP Model)"
    elif ai_score >= 42.0:
        verdict = "Uncertain / Mixed Human-AI Edits"
    else:
        verdict = "Likely Human-Written"

    signals = [
        f"Detection Mode: {mode_used}",
        f"Zero-Width Watermark: {'Detected' if zw_res['detected'] else 'None'} ({zw_res['count']} hidden chars)",
        f"Stylometrics — Sentence Burstiness: {style_res['burstiness']}, Type-Token Ratio: {style_res['ttr']}",
    ]
    if nlp_res:
        signals.insert(
            1,
            f"NLP Classifier ({nlp_res['model_name']}): {round(nlp_res['nlp_ai_prob'] * 100, 1)}% AI "
            f"(peak chunk: {round(nlp_res['max_chunk_ai_prob'] * 100, 1)}% across {nlp_res['chunk_count']} chunk(s))",
        )

    return {
        "modality": "text",
        "filename": "Submitted Text",
        "verdict": verdict,
        "ai_probability": ai_score,
        "human_probability": human_score,
        "confidence": round(ai_score if ai_score >= 50.0 else human_score, 1),
        "watermark_detected": zw_res["detected"],
        "watermark_type": "Zero-Width Unicode" if zw_res["detected"] else "None",
        "ai_generator": generator,
        "nlp_details": nlp_res,
        "stylometrics": style_res,
        "signals": signals,
    }


# ==============================================================================
# 3. DOCUMENT SCANNING (Scan Text Here — High-Accuracy Vision OCR)
# ==============================================================================

def extract_text_from_document_image(file_bytes: bytes, mime_type: str = "image/png") -> Dict[str, Any]:
    """Extracts high-accuracy printed/handwritten text from scanned documents."""
    client = _get_genai_client()
    if client:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
            img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
            w, h = img.size
            if max(w, h) < 1600:
                scale = 1600 / max(1, max(w, h))
                img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
            img.save(tmp.name, format="PNG")
            tmp_path = tmp.name

        uploaded = None
        try:
            uploaded = client.files.upload(file=tmp_path, config={"mime_type": "image/png"})
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[
                    uploaded,
                    "Transcribe ALL visible text from this document/image verbatim, preserving paragraph breaks. "
                    "Do not summarize, translate, or add commentary. Output ONLY the extracted text.",
                ],
            )
            extracted = (response.text or "").strip()
            if extracted:
                return {"text": extracted, "engine": "Gemini Vision OCR"}
        finally:
            if uploaded is not None:
                try:
                    client.files.delete(name=uploaded.name)
                except Exception:
                    pass
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    return {"text": "", "engine": "fallback_client_tesseract"}


# ==============================================================================
# 4. IMAGE, VIDEO & AUDIO FORENSICS + C2PA + PYTORCH NEURAL DETECTORS
# ==============================================================================

def check_synthid_via_gemini(file_path: str, mime_type: str) -> Dict[str, Any]:
    client = _get_genai_client()
    if not client:
        return {
            "checked": False,
            "synthid_detected": None,
            "ai_likelihood": None,
            "generator": "",
            "details": "GEMINI_API_KEY not configured",
        }

    uploaded = None
    try:
        uploaded = client.files.upload(file=file_path, config={"mime_type": mime_type})
        prompt = (
            "Inspect this media for a Google SynthID watermark or generative AI provenance/artifacts. "
            "Return ONLY valid JSON with keys: "
            '{"synthid_detected": true/false/null, "ai_likelihood": 0-100, "generator": "string or empty", "reason": "short explanation"}'
        )
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[uploaded, prompt],
        )
        raw = (response.text or "").strip()
        if raw.startswith("```"):
            raw = raw.strip("`")
            if raw.lower().startswith("json"):
                raw = raw[4:].strip()
        parsed = json.loads(raw)
        return {
            "checked": True,
            "synthid_detected": parsed.get("synthid_detected"),
            "ai_likelihood": float(parsed.get("ai_likelihood", 50)),
            "generator": str(parsed.get("generator") or ""),
            "details": str(parsed.get("reason") or "Inspected via Gemini API"),
        }
    except Exception as exc:
        return {
            "checked": False,
            "synthid_detected": None,
            "ai_likelihood": None,
            "generator": "",
            "details": f"Gemini provenance check skipped ({exc})",
        }
    finally:
        if uploaded is not None:
            try:
                client.files.delete(name=uploaded.name)
            except Exception:
                pass


def _check_dwt_dct_watermark(bgr_img: np.ndarray) -> bool:
    if not HAS_IMWATERMARK:
        return False
    try:
        decoder = WatermarkDecoder("bytes", 32)
        wm = decoder.decode(bgr_img, "dwtDct")
        decoded_str = wm.decode("utf-8", errors="ignore").strip("\x00")
        return len(decoded_str) >= 3 and decoded_str.isprintable()
    except Exception:
        return False


def extract_pixel_frequency_texture_features(img: Image.Image) -> Dict[str, Any]:
    rgb = img.convert("RGB")
    max_side = 512
    w, h = rgb.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        rgb = rgb.resize((max(32, int(w * scale)), max(32, int(h * scale))), Image.Resampling.BILINEAR)

    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    residual_std = float(np.std(lap))
    rg_diff_std = float(np.std(arr[:, :, 0] - arr[:, :, 1]))
    gb_diff_std = float(np.std(arr[:, :, 1] - arr[:, :, 2]))
    chroma_coupling = (rg_diff_std + gb_diff_std) * 0.5

    gh, gw = gray.shape
    windowed = (gray - np.mean(gray)) * (np.hanning(gh)[:, None] * np.hanning(gw)[None, :])
    magnitude = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(windowed))))

    cy, cx = gh // 2, gw // 2
    yy, xx = np.ogrid[:gh, :gw]
    norm_r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) / max(1.0, math.sqrt(cy ** 2 + cx ** 2))

    low_energy = float(np.mean(magnitude[norm_r < 0.18]))
    mid_energy = float(np.mean(magnitude[(norm_r >= 0.18) & (norm_r < 0.55)]))
    high_energy = float(np.mean(magnitude[norm_r >= 0.55]))

    hf_to_lf_ratio = high_energy / max(low_energy, 1e-6)
    mf_to_lf_ratio = mid_energy / max(low_energy, 1e-6)
    hf_vals = magnitude[norm_r >= 0.55]
    hf_peakiness = float((np.max(hf_vals) - np.mean(hf_vals)) / (np.std(hf_vals) + 1e-6)) if hf_vals.size else 0.0

    gx = np.diff(gray, axis=1, prepend=gray[:, :1])
    gy = np.diff(gray, axis=0, prepend=gray[:1, :])
    grad_mag = np.sqrt(gx ** 2 + gy ** 2)
    grad_mean = float(np.mean(grad_mag))

    patch_stds = [
        float(np.std(gray[y : y + 8, x : x + 8]))
        for y in range(0, gh - 7, 8)
        for x in range(0, gw - 7, 8)
    ]
    patch_std_arr = np.array(patch_stds, dtype=np.float32) if patch_stds else np.array([0.05])
    smooth_patch_ratio = float(np.mean(patch_std_arr < 0.015))

    score = 45.0
    if hf_to_lf_ratio < 0.52:
        score += 14.0
    elif hf_to_lf_ratio > 0.78:
        score -= 8.0
    if hf_peakiness > 6.5:
        score += 12.0
    if smooth_patch_ratio > 0.35:
        score += 12.0
    elif smooth_patch_ratio < 0.12 and residual_std > 0.045:
        score -= 10.0
    if residual_std < 0.025 and grad_mean < 0.06:
        score += 10.0
    elif residual_std > 0.065 and chroma_coupling > 0.03:
        score -= 8.0

    return {
        "classifier_ai_probability": round(max(5.0, min(95.0, score)), 1),
        "pixel_stats": {
            "laplacian_residual_std": round(residual_std, 4),
            "chroma_coupling": round(chroma_coupling, 4),
        },
        "frequency_stats": {
            "hf_to_lf_ratio": round(hf_to_lf_ratio, 4),
            "mf_to_lf_ratio": round(mf_to_lf_ratio, 4),
            "hf_spectral_peakiness": round(hf_peakiness, 2),
        },
        "texture_stats": {
            "gradient_mean": round(grad_mean, 4),
            "smooth_patch_ratio": round(smooth_patch_ratio, 3),
        },
    }


def analyze_image(file_bytes: bytes, filename: str, mime_type: str) -> Dict[str, Any]:
    ext = os.path.splitext(filename or "")[1] or ".png"
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

        c2pa_res = check_c2pa_manifest(tmp_path)
        dwt_found = _check_dwt_dct_watermark(bgr)
        synthid_res = check_synthid_via_gemini(tmp_path, mime_type)
        forensics = extract_pixel_frequency_texture_features(img)

        img_model, _, _ = _get_vision_audio_models()
        neural_prob: Optional[float] = None
        if img_model is not None:
            with torch.no_grad():
                tensor = IMG_TRANSFORM(img).unsqueeze(0).to(DEVICE)
                neural_prob = round(float(torch.sigmoid(img_model(tensor)).item()) * 100.0, 1)

        provenance_found = bool(
            c2pa_res.get("ai_provenance_detected")
            or dwt_found
            or synthid_res.get("synthid_detected") is True
        )

        if c2pa_res.get("ai_provenance_detected"):
            ai_score = 99.0
            mode_used = "provenance_c2pa_verified"
            generator = c2pa_res.get("generator") or "C2PA Verified AI Generator"
        elif synthid_res.get("synthid_detected") is True:
            ai_score = 99.0
            mode_used = "provenance_synthid_verified"
            generator = synthid_res.get("generator") or "Google SynthID"
        elif dwt_found:
            ai_score = 98.0
            mode_used = "invisible_watermark_dwtdct"
            generator = "DWT-DCT Watermarked Generator"
        else:
            weighted_scores: List[tuple[float, float]] = [
                (forensics["classifier_ai_probability"], 0.30)
            ]
            if neural_prob is not None:
                weighted_scores.append((neural_prob, 0.45))
            if synthid_res.get("checked") and synthid_res.get("ai_likelihood") is not None:
                weighted_scores.append((float(synthid_res["ai_likelihood"]), 0.25))

            total_w = sum(w for _, w in weighted_scores)
            ai_score = round(sum(s * w for s, w in weighted_scores) / total_w, 1)
            mode_used = "hybrid_c2pa_neural_frequency_ensemble"
            generator = synthid_res.get("generator") or ""

        ai_score = max(0.0, min(100.0, ai_score))
        human_score = round(100.0 - ai_score, 1)

        if provenance_found:
            verdict = f"AI-Generated (Provenance Verified: {generator or 'C2PA/Watermark'})"
        elif ai_score >= 65.0:
            verdict = "Likely AI-Generated (Neural & Frequency Forensics)"
        elif ai_score >= 42.0:
            verdict = "Uncertain / Mixed Signals"
        else:
            verdict = "Likely Authentic / Camera Original"

        signals = [
            f"Detection Mode: {mode_used}",
            f"C2PA Provenance: {c2pa_res['details']}",
            f"DWT-DCT Watermark: {'Detected' if dwt_found else 'None'} | SynthID: {synthid_res['details']}",
            f"PyTorch ConvNeXt Score: {f'{neural_prob}%' if neural_prob is not None else 'Not loaded'} | "
            f"FFT/Pixel Forensics: {forensics['classifier_ai_probability']}%",
        ]

        return {
            "modality": "image",
            "filename": filename,
            "verdict": verdict,
            "ai_probability": ai_score,
            "human_probability": human_score,
            "confidence": round(ai_score if ai_score >= 50.0 else human_score, 1),
            "watermark_detected": provenance_found,
            "watermark_type": "C2PA / SynthID / DWT-DCT" if provenance_found else "None",
            "ai_generator": generator,
            "provenance": {"c2pa": c2pa_res, "synthid": synthid_res},
            "forensics": forensics,
            "signals": signals,
        }
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def analyze_media(file_bytes: bytes, filename: str, mime_type: str, modality: str) -> Dict[str, Any]:
    """Handles Video and Audio with C2PA provenance + Watermarks + PyTorch Deepfake Models."""
    default_ext = ".mp4" if modality == "video" else ".wav"
    ext = os.path.splitext(filename or "")[1] or default_ext
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        c2pa_res = check_c2pa_manifest(tmp_path)
        _, vid_model, aud_model = _get_vision_audio_models()
        neural_prob: Optional[float] = None
        wm_extra_detected = False
        wm_extra_label = ""

        if modality == "video":
            cap = cv2.VideoCapture(tmp_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames <= 0:
                cap.release()
                raise ValueError("Unreadable or empty video stream.")

            indices = np.linspace(0, total_frames - 1, 16, dtype=int)
            frames = []
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if ret:
                    if not wm_extra_detected and _check_dwt_dct_watermark(frame):
                        wm_extra_detected = True
                        wm_extra_label = "Frame DWT-DCT Watermark"
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append(IMG_TRANSFORM(Image.fromarray(rgb)))
            cap.release()

            if frames and vid_model is not None:
                with torch.no_grad():
                    vid_tensor = torch.stack(frames).unsqueeze(0).to(DEVICE)
                    neural_prob = round(float(torch.sigmoid(vid_model(vid_tensor)).item()) * 100.0, 1)

        elif modality == "audio":
            waveform, _ = librosa.load(tmp_path, sr=16000, duration=5.0)
            target_len = 16000 * 5
            if len(waveform) < target_len:
                waveform = np.pad(waveform, (0, target_len - len(waveform)))
            else:
                waveform = waveform[:target_len]

            if HAS_AUDIOSEAL:
                try:
                    detector = AudioSeal.load_detector("audioseal_detector_16bits").to(DEVICE)
                    wav_t = torch.tensor(waveform, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)
                    result, _ = detector.detect_watermark(wav_t, sample_rate=16000)
                    if float(result.item()) > 0.5:
                        wm_extra_detected = True
                        wm_extra_label = "Meta AudioSeal Watermark"
                except Exception:
                    pass

            if aud_model is not None:
                with torch.no_grad():
                    aud_tensor = torch.tensor(waveform, dtype=torch.float32).unsqueeze(0).to(DEVICE)
                    neural_prob = round(float(torch.sigmoid(aud_model(aud_tensor)).item()) * 100.0, 1)

        provenance_found = bool(c2pa_res.get("ai_provenance_detected") or wm_extra_detected)

        if c2pa_res.get("ai_provenance_detected"):
            ai_score = 99.0
            mode_used = "provenance_c2pa_verified"
            generator = c2pa_res.get("generator") or "C2PA Verified AI Generator"
        elif wm_extra_detected:
            ai_score = 98.0
            mode_used = f"watermark_{wm_extra_label.lower().replace(' ', '_')}"
            generator = wm_extra_label
        elif neural_prob is not None:
            ai_score = neural_prob
            mode_used = f"pytorch_{modality}_deepfake_model"
            generator = ""
        else:
            ai_score = 50.0
            mode_used = "provenance_only_no_weights_loaded"
            generator = ""

        ai_score = max(0.0, min(100.0, round(ai_score, 1)))
        human_score = round(100.0 - ai_score, 1)

        if provenance_found:
            verdict = f"AI-Generated (Provenance Verified: {generator})"
        elif ai_score >= 65.0:
            verdict = f"Likely AI-Generated ({modality.capitalize()} Deepfake Model)"
        elif ai_score >= 42.0:
            verdict = "Uncertain / Mixed Signals"
        else:
            verdict = f"Likely Authentic {modality.capitalize()}"

        signals = [
            f"Detection Mode: {mode_used}",
            f"C2PA Provenance: {c2pa_res['details']}",
            f"Embedded Watermark: {wm_extra_label if wm_extra_detected else 'None detected'}",
            f"Neural Detector Probability: {f'{neural_prob}%' if neural_prob is not None else 'Weights not loaded'}",
        ]

        return {
            "modality": modality,
            "filename": filename,
            "verdict": verdict,
            "ai_probability": ai_score,
            "human_probability": human_score,
            "confidence": round(ai_score if ai_score >= 50.0 else human_score, 1),
            "watermark_detected": provenance_found,
            "watermark_type": generator if provenance_found else "None",
            "ai_generator": generator,
            "provenance": {"c2pa": c2pa_res},
            "signals": signals,
        }
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)