#!/usr/bin/env python3
"""
LLM Audio Classification -- Multimodal laughter authenticity prediction.

Sends each laughter audio clip to a large language model and asks it to
classify the clip as **authentic** (genuine) or **not_authentic**.
The model receives the MP3 bytes together with a structured JSON prompt.
The study requested temperature 0.0. Repeated API calls can yield different labels.

Supported providers and models (as used in the paper):

    OpenAI  -- gpt-4o-audio-preview, gpt-audio, gpt-audio-mini
    Gemini  -- gemini-2.5-pro, gemini-3-flash-preview, gemini-3-pro-preview

Input
-----
outputs/classify_input/    MP3 files labeled A/ and B/ by ``bayesian_labels.py``.

Output
------
outputs/classification/<model>.csv   One row per file with the predicted category.
"""

import os
import sys
import argparse
from pathlib import Path
from typing import List, Tuple
import pandas as pd
from dotenv import load_dotenv
import json
from datetime import datetime
import base64

load_dotenv()

DEFAULT_PROVIDER = "openai"
DEFAULT_TEMPERATURE = 0.0
DEFAULT_SAMPLE = False
DEFAULT_SEED = 67


class LaughterClassifier:
    """Multimodal LLM classifier for laughter authenticity.

    Wraps the OpenAI and Google Gemini APIs behind a unified interface.
    Each audio file is sent to the model with a structured JSON prompt;
    the expected response is ``{"file": "...", "category": "authentic" | "not_authentic"}``.
    """

    def __init__(
        self,
        provider: str,
        model: str,
        temperature: float = 0.0,
        sample: bool = DEFAULT_SAMPLE,
        seed: int = DEFAULT_SEED,
        api_key: str | None = None,
    ):
        """Initialise the classifier for a specific provider and model.

        Parameters
        ----------
        provider : str
            ``"openai"`` or ``"gemini"``.
        model : str
            Provider-specific model identifier (e.g. ``"gpt-4o-audio-preview"``).
        temperature : float
            Sampling temperature (paper default: 0.0).
        sample : bool
            Whether to enable stochastic sampling. Use ``False`` for the study
            decoding (paper default).
        seed : int
            Fixed generation seed used where supported by the provider.
        api_key : str or None
            API key.  Falls back to the corresponding environment variable
            (``OPENAI_API_KEY`` / ``GEMINI_API_KEY``) if not provided.
        """
        self.provider = provider.strip().lower()
        self.model = model
        self.temperature = float(temperature)
        self.sample = bool(sample)
        self.seed = int(seed)

        if self.provider == "openai":
            from openai import OpenAI
            self.api_key = api_key or os.getenv("OPENAI_API_KEY")
            if not self.api_key:
                raise ValueError(
                    "No OpenAI API key found. Set OPENAI_API_KEY in .env or pass api_key."
                )
            self.client = OpenAI(api_key=self.api_key)
        elif self.provider == "gemini":
            self.api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if not self.api_key:
                raise ValueError(
                    "No Gemini API key found. Set GEMINI_API_KEY (or GOOGLE_API_KEY) in .env or pass api_key."
                )
            try:
                from google import genai  # type: ignore
            except Exception as e:
                raise ImportError(
                    "Gemini provider requires the google-genai package. "
                    "Install with: pip install google-genai"
                ) from e
            self.client = genai.Client(api_key=self.api_key)
        else:
            raise ValueError(f"Unsupported provider: {provider}. Use 'openai' or 'gemini'.")

        self.categories = ["authentic", "not_authentic"]

    # ── Classification ────────────────────────────────────────────────

    def classify_laughter(self, audio_path: Path, file_id: str) -> Tuple[str, str]:
        """Classify a single audio file as authentic or not_authentic.

        Returns
        -------
        tuple[str, str]
            ``(file_id, category)`` where category is one of
            ``"authentic"``, ``"not_authentic"``, ``"unknown"``, or ``"error"``.
        """
        print(f"Analysing: {audio_path.name}")

        with open(audio_path, "rb") as f:
            audio_data = f.read()

        # Structured JSON prompt -- the model is asked to return a single
        # JSON object with fields "file" and "category".
        prompt = f"""Please listen to the following laughter sample and rate it as authentic (genuine) or not authentic.

File: {file_id}

Please answer in the following json format:
{{
  "file": "{file_id}",
  "category": "authentic" | "not_authentic"
}}

IMPORTANT: Reply with a single valid JSON object only. No extra text, no markdown.
"""

        try:
            response_text = self._call_model(prompt=prompt, audio_bytes=audio_data)

            # Parse the JSON response (with fallback for markdown fences)
            try:
                if "```json" in response_text:
                    response_text = response_text.split("```json")[1].split("```")[0].strip()
                elif "```" in response_text:
                    response_text = response_text.split("```")[1].split("```")[0].strip()

                if not response_text.strip().startswith("{"):
                    start = response_text.find("{")
                    end = response_text.rfind("}")
                    if start != -1 and end != -1 and end > start:
                        response_text = response_text[start:end + 1]

                result = json.loads(response_text)
                returned_file = str(result.get("file", "")).strip()
                category = str(result.get("category",
                               result.get("kategorie", "unknown"))).strip()

            except (json.JSONDecodeError, ValueError) as e:
                print(f"  Warning: could not parse JSON: {e}")
                print(f"  Raw response: {response_text}")

                # Fallback: keyword-based extraction from raw text
                txt = response_text.lower()
                if "not authentic" in txt or "not_authentic" in txt:
                    category = "not_authentic"
                elif "authentic" in txt:
                    category = "authentic"
                else:
                    category = "unknown"
                returned_file = file_id

            if returned_file and returned_file != file_id:
                print(f"  Warning: model echoed different file id: "
                      f"expected={file_id} got={returned_file}")

            print(f"  -> classification: file={returned_file or file_id} "
                  f"category={category}")
            return (returned_file or file_id, category)

        except Exception as e:
            print(f"  Error during API request: {e}")
            return file_id, "error"

    def _call_model(self, prompt: str, audio_bytes: bytes) -> str:
        """Dispatch the prompt + audio to the configured provider and return raw text."""
        if self.provider == "openai":
            audio_b64 = base64.b64encode(audio_bytes).decode("ascii")
            request_kwargs = dict(
                model=self.model,
                temperature=self.temperature,
                seed=self.seed,
                top_p=1.0,
                messages=[
                    {
                        "role": "system",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "You are a precise audio rater. Reply with exactly "
                                    "one valid JSON object and nothing else."
                                ),
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "input_audio",
                             "input_audio": {"data": audio_b64, "format": "mp3"}},
                        ],
                    },
                ],
            )
            # This endpoint takes temperature, seed and top_p as decoding controls.
            response = self.client.chat.completions.create(**request_kwargs)
            return response.choices[0].message.content

        if self.provider == "gemini":
            from google.genai import types  # type: ignore

            parts = [
                types.Part.from_text(text=prompt),
                types.Part.from_bytes(data=audio_bytes, mime_type="audio/mpeg"),
            ]
            cfg_kwargs = {
                "temperature": self.temperature,
                "seed": self.seed,
                "top_k": 1,
                "top_p": 1.0,
            }
            if not self.sample:
                # For non-sampling mode, request exactly one candidate.
                cfg_kwargs["candidate_count"] = 1
            cfg = types.GenerateContentConfig(**cfg_kwargs)
            resp = self.client.models.generate_content(
                model=self.model, contents=parts, config=cfg,
            )
            return getattr(resp, "text", "") or ""

        raise RuntimeError(f"Unsupported provider: {self.provider}")

    # ── Batch processing ─────────────────────────────────────────────

    def process_batch(
        self,
        input_dir: Path,
        output_dir: Path,
        csv_output: Path,
        max_files: int | None = None,
    ) -> pd.DataFrame:
        """Classify all MP3 files in *input_dir* and write a results CSV.

        Each MP3 file is sent directly to the model and the prediction is
        appended to a DataFrame that is saved to *csv_output* upon completion.
        """
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        audio_files: List[Path] = sorted(
            input_dir.rglob("*.mp3"), key=lambda p: p.as_posix(),
        )
        if max_files is not None:
            audio_files = audio_files[:int(max_files)]

        if not audio_files:
            print(f"No MP3 files found in {input_dir}.")
            return pd.DataFrame()

        print(f"\n{'=' * 60}")
        print(f"Found {len(audio_files)} file(s)")
        print(f"{'=' * 60}\n")

        results = []

        for i, audio_path in enumerate(audio_files, 1):
            print(f"\n[{i}/{len(audio_files)}] Processing: {audio_path.name}")
            print("-" * 60)

            try:
                expected_file_id = audio_path.name
                returned_file_id, category = self.classify_laughter(
                    audio_path, file_id=expected_file_id,
                )

                results.append({
                    "filename": audio_path.name,
                    "id": audio_path.stem,
                    "file_prompt": expected_file_id,
                    "file_returned": returned_file_id,
                    "category": category,
                    "provider": self.provider,
                    "model": self.model,
                    "temperature": self.temperature,
                    "sample": self.sample,
                    "seed": self.seed,
                    "processed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                })
                print("Done.")

            except Exception as e:
                print(f"Error processing {audio_path.name}: {e}")
                results.append({
                    "filename": audio_path.name,
                    "id": audio_path.stem,
                    "file_prompt": audio_path.name,
                    "file_returned": audio_path.name,
                    "category": "error",
                    "provider": self.provider,
                    "model": self.model,
                    "temperature": self.temperature,
                    "sample": self.sample,
                    "seed": self.seed,
                    "processed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                })

        df = pd.DataFrame(results)
        df.to_csv(csv_output, index=False, encoding="utf-8-sig")

        print(f"\n{'=' * 60}")
        print(f"Processing complete!")
        print(f"Results saved to: {csv_output}")
        print(f"{'=' * 60}\n")

        # Print per-category counts
        print("Classification summary:")
        print("-" * 40)
        for cat in self.categories + ["unknown", "error"]:
            count = len(df[df["category"] == cat])
            if count > 0:
                print(f"  {cat}: {count}")

        return df


# ── CLI entry point ─────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Classify laughter authenticity using a multimodal LLM.",
    )
    parser.add_argument("--input-dir", type=Path,
                        default=Path("outputs/classify_input"),
                        help="Directory containing MP3 files to classify")
    parser.add_argument("--limit", type=int, default=None,
                        help="Process only the first N files (for testing)")
    parser.add_argument("--provider", type=str, default=DEFAULT_PROVIDER,
                        choices=["openai", "gemini"],
                        help="LLM provider (openai or gemini)")
    parser.add_argument("--model", type=str, default=None,
                        help="Model identifier (e.g. gpt-4o-audio-preview)")
    parser.add_argument("--temperature", type=float,
                        default=DEFAULT_TEMPERATURE,
                        help="Sampling temperature (paper default: 0.0)")
    parser.add_argument("--sample", action="store_true",
                        default=DEFAULT_SAMPLE,
                        help="Enable stochastic sampling (study setting: disabled)")
    parser.add_argument("--seed", type=int,
                        default=DEFAULT_SEED,
                        help="Generation seed used where provider supports it (default: %(default)s)")
    parser.add_argument("--output-csv", type=Path, default=None,
                        help="Output CSV path (default: outputs/classification/<timestamp>.csv)")
    args = parser.parse_args()

    BASE_DIR = Path(__file__).resolve().parents[2]  # repo root
    INPUT_DIR = BASE_DIR / args.input_dir
    OUTPUT_DIR = BASE_DIR / "outputs" / "classification"
    CSV_OUTPUT = args.output_csv if args.output_csv else OUTPUT_DIR / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

    if args.provider == "openai" and not os.getenv("OPENAI_API_KEY"):
        print("Missing OPENAI_API_KEY. Set it in .env or as env var.")
        sys.exit(1)
    if args.provider == "gemini" and not (
        os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    ):
        print("Missing GEMINI_API_KEY (or GOOGLE_API_KEY). Set it in .env or as env var.")
        sys.exit(1)

    try:
        if args.provider == "openai":
            model = args.model or "gpt-4o-audio-preview"
        else:
            model = args.model or "gemini-2.5-pro"

        classifier = LaughterClassifier(
            provider=args.provider, model=model,
            temperature=args.temperature,
            sample=args.sample,
            seed=args.seed,
        )

        results = classifier.process_batch(
            input_dir=INPUT_DIR,
            output_dir=OUTPUT_DIR,
            csv_output=CSV_OUTPUT,
            max_files=args.limit,
        )

        if len(results) > 0:
            print("\nFirst results:")
            print(results.head().to_string())

    except Exception as e:
        print(f"\nError: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
