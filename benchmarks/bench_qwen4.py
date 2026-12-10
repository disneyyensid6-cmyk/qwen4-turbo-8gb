import json
import os
import subprocess
import sys
import time
import urllib.request
import urllib.error

HOST = "127.0.0.1"
PORT = int(os.environ.get("BENCH_PORT", "8086"))
BASE = f"http://{HOST}:{PORT}"

def wait_ready(timeout_s=180):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"{BASE}/health", timeout=2) as r:
                if r.status == 200:
                    data = json.loads(r.read().decode("utf-8"))
                    if data.get("status") == "ok":
                        return time.perf_counter() - t0
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"Server did not become ready within {timeout_s}s")

def query_vram():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        used, free = [int(x.strip()) for x in out.split(",")]
        return used, free
    except Exception:
        return -1, -1

def run_chat(prompt, max_tokens=200, temperature=0.0, seed=42, cache_prompt=False, extra_body=None):
    payload = {
        "model": "qwen4",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "cache_prompt": cache_prompt,
    }
    if extra_body:
        payload.update(extra_body)
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as r:
        res = json.loads(r.read().decode("utf-8"))
    wall = time.perf_counter() - t0
    timings = res.get("timings", {})
    msg = res["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    return {
        "wall_s": round(wall, 3),
        "prompt_n": timings.get("prompt_n", 0),
        "prompt_ms": round(timings.get("prompt_ms", 0.0), 1),
        "prompt_tps": round(timings.get("prompt_per_second", 0.0), 2),
        "predicted_n": timings.get("predicted_n", 0),
        "predicted_ms": round(timings.get("predicted_ms", 0.0), 1),
        "predicted_tps": round(timings.get("predicted_per_second", 0.0), 2),
        "draft_n": timings.get("draft_n", 0),
        "draft_n_accepted": timings.get("draft_n_accepted", 0),
        "content_preview": content[:220].replace("\n", " "),
        "reasoning_len": len(reasoning),
        "full_content": content,
        "full_reasoning": reasoning,
    }

def make_haystack(target_words, needle_pos_frac=0.65):
    filler = (
        "Инженерный журнал тестирования вычислительных систем, подсистем памяти, "
        "конвейеров передачи данных по шине PCIe и иерархических кэшей накопителей. "
        "Мониторинг пропускной способности GDDR6, DDR4 и SATA NCQ выполняется в цикле "
        "с фиксацией телеметрии задержек и коэффициентов попадания в кэш экспертов. "
    )
    filler_words = filler.split()
    blocks_needed = max(1, target_words // len(filler_words))
    needle_idx = int(blocks_needed * needle_pos_frac)
    parts = []
    for i in range(blocks_needed):
        if i == needle_idx:
            parts.append(
                "\n[Отчёт смены #742]: Код испытательного стенда — «Кварц-Альфа-91», "
                "расчётное давление составляет 418.5 кПа, ведущий инженер — Д. В. Соколов.\n"
            )
        parts.append(f"[Блок {i+1:04d}] " + filler)
    return "\n".join(parts)

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "standard"
    out_json = sys.argv[2] if len(sys.argv) > 2 else None

    vram_used, vram_free = query_vram()
    results = {"mode": mode, "vram_used_mib": vram_used, "vram_free_mib": vram_free, "tests": {}}

    # 1. Cold-start Russian + tech prompt (first query after launch -> exposes Engram cold I/O!)
    print("[1/5] Cold-start Russian prompt...", flush=True)
    r1 = run_chat(
        "Объясни коротко и чётко по пунктам, как работает иерархический кэш MoE-экспертов между VRAM и RAM, и приведи мини-пример на Python.",
        max_tokens=180,
        temperature=0.0,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    results["tests"]["cold_ru"] = {k: v for k, v in r1.items() if not k.startswith("full_")}
    print(f"  cold_ru: pp={r1['prompt_tps']} t/s ({r1['prompt_n']} tok), tg={r1['predicted_tps']} t/s ({r1['predicted_n']} tok), wall={r1['wall_s']}s", flush=True)

    # 2. Warm decode (different topic -> tests real warm Engram + MoE cache, NOT same-prompt cheating)
    print("[2/5] Warm decode (new topic, no-think)...", flush=True)
    r2 = run_chat(
        "Напиши на C++ компактный ring-buffer без блокировок для одного производителя и одного потребителя с краткими комментариями по memory_order.",
        max_tokens=220,
        temperature=0.0,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    results["tests"]["warm_code"] = {k: v for k, v in r2.items() if not k.startswith("full_")}
    print(f"  warm_code: pp={r2['prompt_tps']} t/s ({r2['prompt_n']} tok), tg={r2['predicted_tps']} t/s ({r2['predicted_n']} tok), wall={r2['wall_s']}s", flush=True)

    # 3. Reasoning quality check (<think> enabled, non-trivial math/logic)
    print("[3/5] Reasoning math/logic test (<think>)...", flush=True)
    r3 = run_chat(
        "Два сервера начали обработку очереди в 14:15. Первый обрабатывает 18 задач в минуту, второй — 12 задач в минуту. "
        "Через 20 минут второй сервер отключился на профилактику, а первый продолжил работать один и завершил оставшиеся из 960 задач. "
        "В какое точное время очередь была полностью обработана? Дай короткий точный ответ.",
        max_tokens=450,
        temperature=0.0,
    )
    # Exact math: 20 min * (18+12) = 600 tasks done (at 14:35). Remaining 360 tasks / 18 = 20 min -> 14:55!
    answer_ok = ("14:55" in r3["full_content"]) or ("14:55" in r3["full_reasoning"])
    results["tests"]["think_math"] = {k: v for k, v in r3.items() if not k.startswith("full_")}
    results["tests"]["think_math"]["exact_14_55_ok"] = answer_ok
    print(f"  think_math: pp={r3['prompt_tps']} t/s, tg={r3['predicted_tps']} t/s ({r3['predicted_n']} tok), ok={answer_ok}", flush=True)

    # 4. Prefill 2K tokens
    print("[4/5] Prefill ~2K tokens + needle...", flush=True)
    hay2k = make_haystack(700, 0.6)
    r4 = run_chat(
        hay2k + "\n\nИз текста выше назови ТОЧНО: код испытательного стенда, расчётное давление и ведущего инженера.",
        max_tokens=96,
        temperature=0.0,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    needle2k_ok = ("Кварц-Альфа-91" in r4["full_content"]) and ("418.5" in r4["full_content"] or "418,5" in r4["full_content"]) and ("Соколов" in r4["full_content"])
    results["tests"]["prefill_2k"] = {k: v for k, v in r4.items() if not k.startswith("full_")}
    results["tests"]["prefill_2k"]["needle_ok"] = needle2k_ok
    print(f"  prefill_2k: pp={r4['prompt_tps']} t/s ({r4['prompt_n']} tok), tg={r4['predicted_tps']} t/s ({r4['predicted_n']} tok), needle_ok={needle2k_ok}", flush=True)

    if mode in ("standard", "deep"):
        # 5. Prefill ~8K tokens (or ~24K in deep mode) + needle
        target_w = 2700 if mode == "standard" else 8000
        label = "prefill_8k" if mode == "standard" else "deep_24k"
        print(f"[5/5] {label} + needle...", flush=True)
        hay_big = make_haystack(target_w, 0.55)
        r5 = run_chat(
            hay_big + "\n\nИз текста выше назови ТОЧНО: код испытательного стенда, расчётное давление и ведущего инженера.",
            max_tokens=120,
            temperature=0.0,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        needle_big_ok = ("Кварц-Альфа-91" in r5["full_content"]) and ("418.5" in r5["full_content"] or "418,5" in r5["full_content"]) and ("Соколов" in r5["full_content"])
        results["tests"][label] = {k: v for k, v in r5.items() if not k.startswith("full_")}
        results["tests"][label]["needle_ok"] = needle_big_ok
        print(f"  {label}: pp={r5['prompt_tps']} t/s ({r5['prompt_n']} tok), tg={r5['predicted_tps']} t/s ({r5['predicted_n']} tok), needle_ok={needle_big_ok}", flush=True)

    vram_used2, vram_free2 = query_vram()
    results["vram_end_used_mib"] = vram_used2
    results["vram_end_free_mib"] = vram_free2

    if out_json:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"Saved JSON to {out_json}", flush=True)

if __name__ == "__main__":
    main()
