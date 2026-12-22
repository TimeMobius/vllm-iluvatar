import vllm_iluvatar, vllm_iluvatar.tokenizers
from vllm.tokenizers.registry import get_tokenizer
MODEL="/hikscale/models/XiaoKe/Xiaoke-5-13B-2608"
tok=get_tokenizer(MODEL, tokenizer_mode="rwkv")
DEFAULT=("你是一个严谨的中文助手。请阅读下面的材料并回答问题。\n"
"材料：小可模型是一套面向中文场景的大语言模型，采用 RWKV7 纯循环架构，"
"不使用传统注意力 KV cache，而是维护每层的循环状态和 token shift 状态。"
"推理引擎需要为每个请求单独维护这些状态，并支持批量调度与多轮对话。\n"
"问题：请用三句话总结上述材料。")
CHUNK=("材料：小可模型采用 RWKV7 架构，状态在层间逐 token 递推，"
"推理时每个请求维护自己的循环状态，不依赖常见注意力 KV cache。")
def count(c):
    return len(tok.apply_chat_template([{"role":"user","content":c}], tokenize=True, add_generation_prompt=True))
tag="[123456t10]"
print("tag_tokens_plain", len(tok.encode(tag)), "tag_tokens_ctx", count(tag+"\n")-count(""))
print("empty_prompt", count(""), "default", count(DEFAULT), "default_shorttag", count(tag+"\n"+DEFAULT))
for target in [1024,2520,4096,8192]:
    # find chars for content so that count(tag+"\n"+chunk)=target
    lo,hi=100,40000
    best=None
    for _ in range(30):
        mid=(lo+hi)//2
        reps=max(1,(mid+len(CHUNK)-1)//len(CHUNK)); c=CHUNK*reps
        n=count(tag+"\n"+c)
        if n<target: lo=mid+1
        elif n>target: hi=mid-1
        else: lo=hi=mid
    reps=max(1,(lo+len(CHUNK)-1)//len(CHUNK)); c=CHUNK*reps
    print("target",target,"chars",lo,"actual",count(tag+"\n"+c), "content_tokens", len(tok.encode(c)))
