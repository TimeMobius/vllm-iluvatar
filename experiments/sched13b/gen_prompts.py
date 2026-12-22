"""Generate exact-token prompt files (offline, plugin tokenizer).

For each target prompt-token count T we produce:
  prompts/bench_T.txt      content with T-49 tokens  (41 template + 8 short tag)
  prompts/prefix_T.txt      content with T-41 tokens (41 template, no tag)
  prompts/prefix_T_warm.txt same token count as prefix_T, different content
  prompts/prefix_T_miss.txt same token count as prefix_T, different content
"""
import vllm_iluvatar, vllm_iluvatar.tokenizers
from vllm.tokenizers.registry import get_tokenizer
from pathlib import Path

MODEL = "/hikscale/models/XiaoKe/Xiaoke-5-13B-2608"
OUT = Path("/mnt/data/Codes/experiments/sched13b/prompts")
OUT.mkdir(parents=True, exist_ok=True)
CHUNK = ("材料：小可模型采用 RWKV7 架构，状态在层间逐 token 递推，"
         "推理时每个请求维护自己的循环状态，不依赖常见注意力 KV cache。")
FILLER = ("的一是了我不人在他有这个上们来到时大地为子中你说生国年着就那和要她出也得里后自以会家可下而过天去"
          "能对小多然于心学么之都好看起发当没成只如事把还用第样道想作种开美总从无情己面最女但现前些所同日手"
          "又行意动方期它头经长儿回位分爱老因很给名法间斯知世什两次使身者被高已亲其进此话常与活正感")
tok = get_tokenizer(MODEL, tokenizer_mode="rwkv")


def count_template(content: str) -> int:
    return len(tok.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True
    ))


def build(target_count: int, seed: str) -> str:
    """Build content whose template-rendered prompt has exactly target_count tokens."""
    content = f"（{seed}）"
    if count_template(content) > target_count:
        raise ValueError("seed too long")
    while count_template(content + CHUNK) <= target_count:
        content += CHUNK
    cur = count_template(content)
    idx = 0
    guard = 0
    while cur < target_count and guard < 20000:
        guard += 1
        ch = FILLER[idx % len(FILLER)]
        idx += 1
        nc = count_template(content + ch)
        if nc <= target_count and nc > cur:
            content += ch
            cur = nc
        elif nc == cur:
            content += ch  # free merge, keep trying
    cur = count_template(content)
    if cur != target_count:
        for extra in ["。", "，", "的", "一", "是", "测", "试", "x", "y", "z", "1", "2", "3"]:
            for k in range(1, 8):
                c2 = content + extra * k
                if count_template(c2) == target_count:
                    content = c2
                    break
            if count_template(content) == target_count:
                break
    cur = count_template(content)
    if cur != target_count:
        raise RuntimeError(f"target {target_count} got {cur}")
    return content


def main():
    targets = [194, 1024, 2520, 4096, 8192, 16384, 24576, 32768]
    for T in targets:
        # tag = 8 tokens, template = 41 tokens (verified)
        c = build(T - 9, f"b{T}")
        assert count_template(c) == T - 9, (T, count_template(c))
        (OUT / f"bench_{T}.txt").write_text(c, encoding="utf-8")
        for name, seed in [("prefix", f"p{T}"), ("prefix_warm", f"w{T}"), ("prefix_miss", f"m{T}")]:
            c = build(T, seed)
            assert count_template(c) == T, (name, T, count_template(c))
            (OUT / f"{name}_{T}.txt").write_text(c, encoding="utf-8")
        print("done", T)
    # verify sample tags + bench files give exact T
    tags = [f"[{n}{ch}{c:02d}{i:02d}]" for n in ["123456", "111111", "222222", "888888"]
            for ch in "tw" for c in (1, 8, 16, 32) for i in (0, 1, 31)]
    for T in targets:
        c = (OUT / f"bench_{T}.txt").read_text()
        for tag in tags:
            n = count_template(tag + "\n" + c)
            assert n == T, (T, tag, n)
    print("tag checks ok")


if __name__ == "__main__":
    main()
