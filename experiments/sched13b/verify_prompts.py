import vllm_iluvatar, vllm_iluvatar.tokenizers
from vllm.tokenizers.registry import get_tokenizer
tok=get_tokenizer("/hikscale/models/XiaoKe/Xiaoke-5-13B-2608", tokenizer_mode="rwkv")
def ct(c): return len(tok.apply_chat_template([{"role":"user","content":c}], tokenize=True, add_generation_prompt=True))
for T in [194,1024,2520,4096,8192,16384,24576]:
    b=open(f"/mnt/data/Codes/experiments/sched13b/prompts/bench_{T}.txt").read()
    p=open(f"/mnt/data/Codes/experiments/sched13b/prompts/prefix_{T}.txt").read()
    w=open(f"/mnt/data/Codes/experiments/sched13b/prompts/prefix_warm_{T}.txt").read()
    m=open(f"/mnt/data/Codes/experiments/sched13b/prompts/prefix_miss_{T}.txt").read()
    print(T, "bench_tagged", ct("[123456t0100]\n"+b), "prefix", ct(p), "warm", ct(w), "miss", ct(m))
