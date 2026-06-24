import base64
from io import BytesIO
import traceback
import os
from PIL import Image
import json
import time
from openai import OpenAI
import dashscope
from dashscope import MultiModalConversation
import asyncio


def encode_image(image_files):

    base_img = []
    for file in image_files:
        encoded_string = base64.b64encode(file).decode("utf-8")
        base_img.append(encoded_string)
    return base_img


def _parse_caption_json(raw, expected_count):
    captions = json.loads(raw)
    if len(captions) != expected_count:
        raise ValueError(
            f"For batch of {expected_count} images, expected {expected_count} captions but got {len(captions)}:\n{captions}"
        )
    return captions


def _generate_caption_compatible(api_key, base_url, model, system_prompt, user_content, expected_count):
    client = OpenAI(api_key=api_key, base_url=base_url)
    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": item["image"]},
                }
                for item in user_content
            ],
        },
    ]
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0,
    )
    raw = response.choices[0].message.content.strip()
    return _parse_caption_json(raw, expected_count)


def _response_value(response, key):
    value = None
    try:
        value = getattr(response, key, None)
    except Exception:
        value = None
    if value is None and hasattr(response, "get"):
        try:
            value = response.get(key)
        except Exception:
            value = None
    return value


def _dashscope_error_summary(response):
    parts = []
    for key in ("status_code", "code", "message", "request_id"):
        value = _response_value(response, key)
        if value is not None:
            parts.append(f"{key}={value}")
    return "; ".join(parts) or repr(response)


def _generate_caption_dashscope(api_key, model, system_prompt, user_content, expected_count, base_url=None):
    old_base_http_api_url = getattr(dashscope, "base_http_api_url", None)
    if base_url:
        dashscope.base_http_api_url = base_url
    try:
        response = MultiModalConversation.call(
            api_key=api_key,
            model=model,
            messages=[{"role": "system",
                       "content": [system_prompt]},
                      {'role': 'user', 'content': user_content}]
        )
    finally:
        if base_url:
            dashscope.base_http_api_url = old_base_http_api_url

    if not response or "output" not in response or response["output"] is None:
        raise RuntimeError("DashScope API response missing output: {}".format(_dashscope_error_summary(response)))

    raw = response["output"]["choices"][0]["message"].content[0]["text"].strip()
    return _parse_caption_json(raw, expected_count)


def generate_caption(image_file, temperature=0.7):
    n = len(image_file)
    system_prompt = f"""
            You are an image understanding assistant. Your task is to generate one concise and detailed description per image that focuses on:

            1. **Key objects and their core attributes**  
            - List every object with simple nouns **and** one or two attributes (e.g., “yellow slide, medium-sized, plastic”; “Springer Spaniel dog, tricolor coat”; “gas station building, metal canopy”).  
            
            2. **Object quantities and groupings**  
            - Specify number if more than one or if it’s a cluster (e.g., “three children”, “a row of parked cars”).  
            
            3. **Precise spatial relationships**  
            - Describe relative positions, distances or directions (e.g., “the dog sits immediately to the right of the slide”, “the building stands in the distant background, slightly left of center”).  
            
            4. **Object states or actions**  
            - Note any visible activity or condition (e.g., “children sliding down”, “pump nozzles hanging idle”, “car doors open”).  
                
            5. **Avoid opinions or irrelevancies**  
            - Use plain factual language. Do not include judgments, emotional tone words, or fine-grained internal part details.  
        
            User will supply {n} images; you must return exactly one well-structured description string for every image(no quotation marks).
            For each image, return exactly only one description item. 
            You are not allowed to return a blank caption string or more than {n} caption for {n} images.
            Return your answer **only** as a JSON array of caption strings (no prose outside the array), like:
            Example output exactly:
            [
                "yellow slide, medium-sized, plastic; slide is in the foreground; children sliding down",
                "......",
                "gas station building, metal canopy; two fuel pumps; pump nozzles hanging idle; canopy in the background"
            ]
            Do not write anything else.
            IMPORTANT INSTRUCTIONS:
            - You must respond **only in valid JSON format**.
            - Do **not** include any extra explanation, commentary, markdown formatting, or newlines.
            - The response must be a **single-line JSON object**, not a stringified object or list.
    """
    
    
    captions = []
    user_content = []
    for img_b64 in image_file:
            user_content.append({'image': 'data:image/png;base64,' + img_b64})
    messages = [{"role": "system",
                "content": [system_prompt]},
                {'role':'user','content': user_content}]
    
    api_key = os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("DASH_SCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("DASHSCOPE_API_KEY or DASH_SCOPE_API_KEY is not set")

    model = os.environ.get("DASHSCOPE_MODEL", "qwen-vl-max")
    compatible_base_url = os.environ.get("DASHSCOPE_COMPATIBLE_BASE_URL") or os.environ.get("DASH_SCOPE_COMPATIBLE_BASE_URL")
    native_base_url = os.environ.get("DASHSCOPE_BASE_URL") or os.environ.get("DASH_SCOPE_BASE_URL")

    try:
        if compatible_base_url:
            return _generate_caption_compatible(
                api_key=api_key,
                base_url=compatible_base_url,
                model=model,
                system_prompt=system_prompt,
                user_content=user_content,
                expected_count=len(image_file),
            )
        return _generate_caption_dashscope(
            api_key=api_key,
            model=model,
            system_prompt=system_prompt,
            user_content=user_content,
            expected_count=len(image_file),
            base_url=native_base_url,
        )
    except Exception:
        print("[generate_caption] Failed to get or parse caption; halting evaluation to preserve correctness.")
        traceback.print_exc()
        if os.environ.get("UAVON_ALLOW_CAPTION_FALLBACK", "").lower() in ("1", "true", "yes"):
            return ["Description time out. [ServerError]"] * len(image_file)
        raise
