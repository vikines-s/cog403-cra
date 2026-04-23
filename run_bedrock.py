import pandas as pd
import numpy as np
import json
import argparse
import time
import sys
import os
import re
import boto3
from botocore.exceptions import ClientError

MODELS = {
    "llama31_8b": ("us.meta.llama3-1-8b-instruct-v1:0", "Llama 3.1 8B"),
    "mistral_sm": ("mistral.mistral-small-2402-v1:0", "Mistral Small"),
    "nova_micro": ("amazon.nova-micro-v1:0", "Nova Micro"),
    "llama4_mav": ("us.meta.llama4-maverick-17b-instruct-v1:0", "Llama 4 Maverick"),
    "llama33_70b": ("us.meta.llama3-3-70b-instruct-v1:0", "Llama 3.3 70B"),
    "mistral_lg": ("mistral.mistral-large-2402-v1:0", "Mistral Large"),
    "deepseek_v3": ("deepseek.v3.2", "DeepSeek V3.2"),
    "deepseek_r1": ("us.deepseek.r1-v1:0", "DeepSeek R1"),
}

PROMPTS = {
    "zero_shot": (
        "What single word can combine with all three of these words to form "
        "compound words or common phrases?\n\n{cue1}, {cue2}, {cue3}\n\n"
        "Reply with ONLY the single word, nothing else."
    ),
    "cot": (
        "What single word can combine with all three of these words to form "
        "compound words or common phrases?\n\n{cue1}, {cue2}, {cue3}\n\n"
        "Think step-by-step, then on the very last line write ONLY the answer "
        "word by itself with no other text."
    ),
}


def call_model(client, model_key, prompt, temperature=0.7, max_tokens=30):
    model_id = MODELS[model_key][0]
    try:
        response = client.converse(
            modelId=model_id,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"maxTokens": max_tokens, "temperature": temperature},
        )
        parts = []
        for c in response["output"]["message"]["content"]:
            if "text" in c:
                parts.append(c["text"])
        return " ".join(parts).strip()
    except ClientError as e:
        code = e.response["Error"]["Code"]
        if code in ("ThrottlingException", "ModelTimeoutException", "ServiceUnavailableException"):
            return "__THROTTLED__"
        return ""
    except Exception:
        return ""


def extract_answer(text):
    text = text.strip()
    if not text:
        return ""
    for pattern in [
        r"(?i)\bANSWER:\s*[\"']?(\w+)[\"']?",
        r"(?i)\bfinal answer[:\s]+[\"']?(\w+)[\"']?",
        r"(?i)\bthe (?:answer|word) is[:\s]+[\"']?(\w+)[\"']?",
        r"(?i)\bthe common word is[:\s]+[\"']?(\w+)[\"']?",
        r"(?i)\bthe connecting word is[:\s]+[\"']?(\w+)[\"']?",
    ]:
        m = re.search(pattern, text)
        if m:
            return m.group(1).lower()
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    if lines:
        last = re.sub(r'[*"\'`]', '', lines[-1]).strip()
        last_clean = re.sub(r'[^a-zA-Z]', '', last)
        if last_clean and len(last.split()) <= 2:
            return last_clean.lower()
    words = text.split()
    if len(words) <= 3:
        clean = re.sub(r'[^a-zA-Z]', '', words[-1])
        return clean.lower() if clean else ""
    quoted = re.findall(r'["\*\'](\w+)["\*\']', text)
    if quoted:
        return quoted[-1].lower()
    if lines:
        last_words = re.findall(r'\b([a-zA-Z]{2,})\b', lines[-1].lower())
        stops = {"the", "a", "an", "is", "it", "so", "and", "or", "of", "to", "in",
                 "for", "that", "this", "with", "all", "three", "word", "answer",
                 "common", "would", "be", "can"}
        content = [w for w in last_words if w not in stops]
        if content:
            return content[-1]
    return ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/bjb_norms.csv")
    parser.add_argument("--models", nargs="+", default=list(MODELS.keys()), choices=list(MODELS.keys()))
    parser.add_argument("--n_trials", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--output", default="data/bedrock_results.csv")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--region", default="us-east-1")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    print(f"loaded {len(df)} items")

    client = boto3.client("bedrock-runtime", region_name=args.region)

    done = set()
    if args.resume and os.path.exists(args.output):
        prev = pd.read_csv(args.output)
        for _, row in prev.iterrows():
            done.add((row["model"], row["prompt"], int(row["bjb_rank"])))
        print(f"resuming, {len(done)} already done")

    total_calls = len(args.models) * len(PROMPTS) * len(df) * args.n_trials
    results = []
    call_count = 0
    t0 = time.time()

    for model_key in args.models:
        label = MODELS[model_key][1]
        print(f"\n--- {label} ---")

        for prompt_name, prompt_template in PROMPTS.items():
            print(f"  {prompt_name}")

            for idx, row in df.iterrows():
                key = (model_key, prompt_name, int(row["bjb_rank"]))
                if key in done:
                    continue

                prompt = prompt_template.format(cue1=row["cue1"], cue2=row["cue2"], cue3=row["cue3"])
                max_tok = 15 if prompt_name == "zero_shot" else 200
                if model_key == "deepseek_r1":
                    max_tok = max(max_tok, 1000)

                trial_scores = []
                trial_answers = []
                for t in range(args.n_trials):
                    call_count += 1
                    raw = ""
                    for attempt in range(5):
                        raw = call_model(client, model_key, prompt, args.temperature, max_tok)
                        if raw == "__THROTTLED__":
                            time.sleep(2 ** attempt + np.random.uniform(0, 1))
                        else:
                            break
                    ans = extract_answer(raw)
                    trial_scores.append(int(ans.lower() == row["answer"].lower()))
                    trial_answers.append(ans)
                    if t == 0 and args.debug:
                        print(f"    raw: {repr(raw[:200])}")
                        print(f"    got '{ans}' want '{row['answer']}'")

                n_correct = sum(trial_scores)
                accuracy = n_correct / args.n_trials
                top_ans = max(set(trial_answers), key=trial_answers.count) if trial_answers else ""
                elapsed = time.time() - t0
                rate = call_count / elapsed if elapsed > 0 else 0

                print(f"    [{call_count}] {row['cue1']}/{row['cue2']}/{row['cue3']} "
                      f"-> {n_correct}/{args.n_trials} ('{top_ans}' vs '{row['answer']}') "
                      f"[{rate:.1f}/s]")

                results.append({
                    "bjb_rank": row["bjb_rank"], "cue1": row["cue1"], "cue2": row["cue2"],
                    "cue3": row["cue3"], "answer": row["answer"], "model": model_key,
                    "prompt": prompt_name, "n_correct": n_correct, "n_trials": args.n_trials,
                    "accuracy": accuracy,
                })

                if len(results) % 10 == 0:
                    new_df = pd.DataFrame(results)
                    if args.resume and os.path.exists(args.output):
                        old = pd.read_csv(args.output)
                        combined = pd.concat([old, new_df], ignore_index=True)
                        combined.drop_duplicates(subset=["bjb_rank", "model", "prompt"], keep="last", inplace=True)
                        combined.to_csv(args.output, index=False)
                    else:
                        new_df.to_csv(args.output, index=False)

    new_df = pd.DataFrame(results)
    if args.resume and os.path.exists(args.output):
        old = pd.read_csv(args.output)
        combined = pd.concat([old, new_df], ignore_index=True)
        combined.drop_duplicates(subset=["bjb_rank", "model", "prompt"], keep="last", inplace=True)
        combined.to_csv(args.output, index=False)
    else:
        new_df.to_csv(args.output, index=False)

    print(f"\ndone, {call_count} calls in {(time.time()-t0)/60:.1f} min")
    print(f"saved to {args.output}")

    out = pd.read_csv(args.output)
    print("\n" + out.groupby(["model", "prompt"])["accuracy"].agg(["mean", "count"]).to_string())


if __name__ == "__main__":
    main()
