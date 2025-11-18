import json, requests, os, re
OLLAMA = "http://localhost:11434"
MODEL  = "qwen3-coder:30b"

def _json_only(text:str):
    # First, try to extract JSON from markdown code blocks (```json ... ```)
    markdown_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if markdown_match:
        try:
            return json.loads(markdown_match.group(1))
        except json.JSONDecodeError:
            pass
    
    # Then try to find JSON at the end of the text
    end_match = re.search(r"(\{.*\})\s*$", text, re.S)
    if end_match:
        try:    
            return json.loads(end_match.group(1))
        except json.JSONDecodeError:
            pass
    
    # Try to find any JSON object in the text
    any_match = re.search(r"(\{.*\})", text, re.S)
    if any_match:
        try:
            return json.loads(any_match.group(1))
        except json.JSONDecodeError:
            pass
    
    # Fallback to ambiguous response
    return {"class":"ambiguous","confidence":0.5,"signals":[],"risk_flags":[],"policy":{"needs_review":True}}

def classify(features, mode="FEATURES-ONLY", lang="pyspark", entrypoint="main", snippets=None, full_code=None, fewshot_path="prompts/fewshot.jsonl", debug=False):
    system = open("prompts/system.txt").read()
    user = open("prompts/user_template.txt").read()\
        .replace("${MODE}", mode)\
        .replace("${LANG}", lang)\
        .replace("${ENTRYPOINT}", entrypoint)\
        .replace("${FEATURES_JSON}", json.dumps(features))\
        .replace("${SNIPPETS}", snippets or "")\
        .replace("${FULL_CODE}", full_code or "")
    msgs = [{"role":"system","content":system}]

    # lightweight few-shot (append 2–4 examples as guidance, not training)
    if os.path.exists(fewshot_path):
        with open(fewshot_path) as f:
            lines = [json.loads(l) for l in f if l.strip()]
        if lines:
            examples = [{"role":"user","content":"EXAMPLES:\n" + json.dumps(lines[:4])}]
            msgs += examples

    msgs.append({"role":"user","content":user})
    
    if debug:
        print(f"  [DEBUG] Sending request to {OLLAMA}/api/chat")
        print(f"  [DEBUG] Model: {MODEL}")
        print(f"  [DEBUG] Messages count: {len(msgs)}")
    
    r = requests.post(f"{OLLAMA}/api/chat", json={"model": MODEL, "messages": msgs, "stream": False}, timeout=90)
    r.raise_for_status()
    
    response_data = r.json()
    raw_content = response_data["message"]["content"]
    
    if debug:
        print(f"  [DEBUG] Raw LLM response (first 500 chars):")
        print(f"  {raw_content[:500]}...")
        print(f"  [DEBUG] Full response length: {len(raw_content)} characters")
    
    result = _json_only(raw_content)
    
    if debug:
        print(f"  [DEBUG] Extracted JSON: {json.dumps(result, indent=2)}")
        # Check if fallback was used
        if result.get("class") == "ambiguous" and result.get("confidence") == 0.5 and not result.get("signals"):
            print(f"  [DEBUG] ⚠ WARNING: Fallback response detected! LLM may not have returned valid JSON.")
            print(f"  [DEBUG] Attempting to find JSON in response...")
            json_match = re.search(r"\{.*\}", raw_content, re.S)
            if json_match:
                print(f"  [DEBUG] Found JSON-like content: {json_match.group(0)[:200]}...")
    
    return result