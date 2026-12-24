import vllm_iluvatar, vllm_iluvatar.tokenizers
from vllm.tokenizers.registry import get_tokenizer
tok=get_tokenizer("/hikscale/models/XiaoKe/Xiaoke-5-13B-2608", tokenizer_mode="rwkv")
for n in ["123456","234567","345678","456789","567890","678901","789012","890123","901234","111111","222222","333333","987654","000000","102030","112233"]:
    tags=[f"[{n}t{c:02d}{i:02d}]" for c in (1,8,16,32) for i in (0,1,31)]
    counts={len(tok.encode(t)) for t in tags}
    print(n, sorted(counts))
