#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Open-source release runner for full way2 pipeline.

This file keeps the full logic of `clinskill/way2/way2.py` and only replaces
API-sensitive parts with environment-driven BaiLian configuration.
"""

import os
import sys
from pathlib import Path
from openai import OpenAI


def _load_upstream_way2():
    repo_root = Path(__file__).resolve().parents[1]
    upstream_file = repo_root / "way2" / "way2.py"
    if not upstream_file.exists():
        raise FileNotFoundError(f"Cannot find upstream way2 at: {upstream_file}")

    import importlib.util

    spec = importlib.util.spec_from_file_location("way2_upstream", str(upstream_file))
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _env_list(name: str):
    raw = os.getenv(name, "").strip()
    if not raw:
        return []
    return [x.strip() for x in raw.split(",") if x.strip()]


def _patch_api_related_config(m):
    # API keys via env (single or comma-separated)
    keys = _env_list("BAILIAN_API_KEYS")
    if not keys:
        one = os.getenv("BAILIAN_API_KEY", "").strip()
        if one:
            keys = [one]
    if not keys:
        raise ValueError("Please set BAILIAN_API_KEY or BAILIAN_API_KEYS in environment.")

    m.API_KEYS = keys
    m.MODEL_ID = os.getenv("MODEL_ID", "qwen3.6-plus")
    m.REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", str(m.REQUEST_TIMEOUT)))
    m.MAX_RETRIES = int(os.getenv("MAX_RETRIES", str(m.MAX_RETRIES)))
    m.DELAY_SECONDS = int(os.getenv("DELAY_SECONDS", str(m.DELAY_SECONDS)))

    # Optional dataset overrides
    if os.getenv("DATA_DIR"):
        m.DATA_DIR = os.getenv("DATA_DIR")
    if os.getenv("INPUT_JSON"):
        m.INPUT_JSON = os.getenv("INPUT_JSON")
    if os.getenv("OUTPUT_JSON"):
        m.OUTPUT_JSON = os.getenv("OUTPUT_JSON")

    if os.getenv("START_INDEX"):
        m.START_FROM_INDEX = int(os.getenv("START_INDEX"))
    if os.getenv("END_INDEX"):
        m.END_AT_INDEX = int(os.getenv("END_INDEX"))

    # Force BaiLian OpenAI-compatible endpoint
    base_url = os.getenv("BAILIAN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")

    def _recreate_client(self):
        key = self._api_keys[self._key_index]
        self.client = OpenAI(
            base_url=base_url,
            api_key=key,
            timeout=self._request_timeout,
        )

    m.ImageDescriptionClient._recreate_client = _recreate_client


def main():
    way2 = _load_upstream_way2()
    _patch_api_related_config(way2)
    client = way2.ImageDescriptionClient(
        way2.API_KEYS,
        max_retries=way2.MAX_RETRIES,
        request_timeout=way2.REQUEST_TIMEOUT,
    )
    client.run_on_dataset()


if __name__ == "__main__":
    main()

