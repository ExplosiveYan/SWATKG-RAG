"""Connectivity / response-format check for the group LLM gateway (no secrets printed)."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swat_qa.group_client import NO_THINKING_FLAGS, GroupChatClient
from swat_qa.config import LLM_ONLY_SYSTEM_PROMPT
from swat_qa.text import parse_llm_json

models = sys.argv[1].split(",") if len(sys.argv) > 1 else ["deepseek-v4-flash"]
c = GroupChatClient(max_retries=2)
msgs = [{"role": "system", "content": LLM_ONLY_SYSTEM_PROMPT},
        {"role": "user", "content": "用户问题：帮我查一下每个子流域的泥沙产出量是多少？\n\n请不要使用任何外部候选实体或知识库，只基于你对 SWAT 的知识输出一个合法 JSON 对象。"}]
for m in models:
    for rep in range(2):
        t = time.time()
        try:
            r = c.chat.completions.create(model=m, messages=msgs, temperature=0.0, extra_body=NO_THINKING_FLAGS)
            content = r.choices[0].message.content
            ok = True
            try:
                n = len(parse_llm_json(content).get("predicted_paths", []))
            except Exception as e:
                ok, n = False, repr(e)[:80]
            print(f"{m} #{rep}: {time.time()-t:.1f}s json_ok={ok} n_paths={n} usage={r.usage} reasoning={'yes' if r.choices[0].message.reasoning else 'no'} head={content[:70]!r}", flush=True)
        except Exception as e:
            print(f"{m} #{rep}: FAILED {str(e)[:300]}", flush=True)
