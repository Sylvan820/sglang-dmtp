"""Exercise repeated and appended prefixes without flushing a shared server."""

import argparse
import json
import os
import time
import urllib.request


def generate(base_url, prompt, output_tokens, timeout):
    payload = {
        "text": prompt,
        "stream": True,
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": output_tokens,
            "ignore_eos": True,
        },
    }
    headers = {"Content-Type": "application/json"}
    if os.environ.get("SGLANG_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["SGLANG_API_KEY"]
    request = urllib.request.Request(
        base_url.rstrip("/") + "/generate",
        data=json.dumps(payload).encode(),
        headers=headers,
    )
    start = time.perf_counter()
    first_token = None
    last = None
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(str(event["error"]))
            if first_token is None and (
                event.get("text")
                or event.get("meta_info", {}).get("completion_tokens", 0) > 0
            ):
                first_token = time.perf_counter()
            last = event
    end = time.perf_counter()
    if last is None or first_token is None:
        raise RuntimeError("No generated token received")
    meta = last.get("meta_info", {})
    return {
        "ttft_ms": round((first_token - start) * 1000, 2),
        "e2e_ms": round((end - start) * 1000, 2),
        "prompt_tokens": meta.get("prompt_tokens"),
        "cached_tokens": meta.get("cached_tokens"),
        "completion_tokens": meta.get("completion_tokens"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:39532")
    parser.add_argument("--repeats", type=int, default=2000)
    parser.add_argument("--output-tokens", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument(
        "--allow-no-cache",
        action="store_true",
        help="Report the same requests against a no-Radix baseline without requiring hits",
    )
    args = parser.parse_args()
    if args.repeats < 1 or args.output_tokens < 1:
        parser.error("repeats and output-tokens must be positive")
    prefix = (
        "The archive contains records of experiments and their outcomes.\n"
        * args.repeats
    )
    prompt = prefix + "Summarize the archive and propose the next experiment.\n"
    for name, text in (
        ("initial", prompt),
        ("repeat", prompt),
        ("append", prompt + "Also explain how to validate the result.\n"),
    ):
        result = generate(args.base_url, text, args.output_tokens, args.timeout)
        print(json.dumps({"case": name, **result}), flush=True)
        if (
            not args.allow_no_cache
            and name != "initial"
            and not result.get("cached_tokens")
        ):
            raise RuntimeError(
                "No prefix cache hit reported; check the server configuration"
            )


if __name__ == "__main__":
    main()
