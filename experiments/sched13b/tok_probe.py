import time, json, sys
import vllm_iluvatar
import vllm_iluvatar.tokenizers  # registers tokenizer_mode rwkv
from vllm.tokenizers.registry import get_tokenizer
MODEL="/hikscale/models/XiaoKe/Xiaoke-5-13B-2608"
t0=time.time()
tok = get_tokenizer(MODEL, tokenizer_mode="rwkv")
print("loaded", type(tok).__name__, "in", round(time.time()-t0,3))
print("fast_backend", getattr(tok, "_fast_backend", None) is not None)
DEFAULT=("你是一个严谨的中文助手。请阅读下面的材料并回答问题。\n"
"材料：小可模型是一套面向中文场景的大语言模型，采用 RWKV7 纯循环架构，"
"不使用传统注意力 KV cache，而是维护每层的循环状态和 token shift 状态。"
"推理引擎需要为每个请求单独维护这些状态，并支持批量调度与多轮对话。\n"
"问题：请用三句话总结上述材料。")
CHUNK=("材料：小可模型采用 RWKV7 架构，状态在层间逐 token 递推，"
"推理时每个请求维护自己的循环状态，不依赖常见注意力 KV cache。")
def msgs(c): return [{"role":"user","content":c}]
# prompt-only token counts
print("encode default", len(tok.encode(DEFAULT)))
for chars in [1000,1200,1270,1500,2000,3100,5000,8000,10000,12000,16000,20000,32000,64000]:
    reps=max(1,(chars+len(CHUNK)-1)//len(CHUNK)); c=CHUNK*reps
    n=len(tok.encode(c))
    print("chars", chars, "content_tokens", n)
# chat template
for chars in [0, 1200, 3100, 5000, 10000]:
    content = DEFAULT if chars==0 else CHUNK*max(1,(chars+len(CHUNK)-1)//len(CHUNK))
    for label, kw in [("embedded", {}), ("jinja", {"chat_template": open(MODEL+"/chat_template.jinja").read()})]:
        try:
            out = tok.apply_chat_template(msgs(content), tokenize=True, add_generation_prompt=True, **kw)
            ids = out["input_ids"] if hasattr(out, "keys") else out
            print("template", label, "chars", chars, "tokens", len(ids))
        except Exception as e:
            print("template", label, "chars", chars, "ERR", type(e).__name__, str(e)[:120])
# timing: 200-token prompt
content = DEFAULT
for i in range(3):
    t=time.perf_counter()
    for _ in range(20):
        tok.encode(content)
    print("encode_193_us", round((time.perf_counter()-t)/20*1e6,1))
    t=time.perf_counter()
    for _ in range(20):
        tok.apply_chat_template(msgs(content), tokenize=True, add_generation_prompt=True)
    print("template_193_us", round((time.perf_counter()-t)/20*1e6,1))
content = CHUNK*60  # ~3.3k tokens
t=time.perf_counter()
for _ in range(5): tok.encode(content)
print("encode_3k_ms", round((time.perf_counter()-t)/5*1e3,2))
t=time.perf_counter()
for _ in range(5): tok.apply_chat_template(msgs(content), tokenize=True, add_generation_prompt=True)
print("template_3k_ms", round((time.perf_counter()-t)/5*1e3,2))
