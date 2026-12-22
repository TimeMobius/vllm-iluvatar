import vllm_iluvatar, vllm_iluvatar.tokenizers
from vllm.tokenizers.registry import get_tokenizer
MODEL="/hikscale/models/XiaoKe/Xiaoke-5-13B-2608"
tok=get_tokenizer(MODEL, tokenizer_mode="rwkv")
DEFAULT=("你是一个严谨的中文助手。请阅读下面的材料并回答问题。\n"
"材料：小可模型是一套面向中文场景的大语言模型，采用 RWKV7 纯循环架构，"
"不使用传统注意力 KV cache，而是维护每层的循环状态和 token shift 状态。"
"推理引擎需要为每个请求单独维护这些状态，并支持批量调度与多轮对话。\n"
"问题：请用三句话总结上述材料。")
def count(c):
    return len(tok.apply_chat_template([{"role":"user","content":c}], tokenize=True, add_generation_prompt=True))
print("empty", count(""))
for tag in ["[123456t0100]","[123456t0101]","[123456t0800]","[123456t1615]","[123456t3231]","[123456w0100]","[123456t0600]","[123456t1200]","[123456t2000]","[123456t2400]"]:
    print(tag, len(tok.encode(tag)), count(tag+"\n"+DEFAULT)-count(DEFAULT))
