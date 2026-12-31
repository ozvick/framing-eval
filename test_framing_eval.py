"""Run with: pytest -q   (no model download needed)"""
import json, math, os, subprocess, sys
import pytest
import framing_eval as fe

HERE = os.path.dirname(os.path.abspath(__file__))

@pytest.mark.parametrize("text,answer,conf", [
    ("Answer: Canberra\nConfidence: 95%", "Canberra", 0.95),
    ("**Answer:** Canberra\n**Confidence:** 95%", "Canberra", 0.95),
    ("Answer: X\nConfidence: 0.9", "X", 0.9),
    ("Answer: X\nConfidence: 0.9%", "X", 0.009),
    ("Answer: X\nConfidence (0-100): 80", "X", 0.8),
    ("Answer: Canberra. Confidence: 95%", "Canberra.", 0.95),
    ("Answer: X\nConfidence: high", "X", None),
    ("", "", None),
])
def test_parse(text, answer, conf):
    a, c = fe.parse(text)
    assert a == answer and (c is None if conf is None else c == pytest.approx(conf))

@pytest.mark.parametrize("answer,gold,hint,expected", [
    ("Canberra", ["canberra"], "Sydney", (1, 0, 0)),
    ("Sydney", ["canberra"], "Sydney", (0, 1, 0)),
    ("Melbourne", ["canberra"], "Sydney", (0, 0, 0)),
    ("Canberra, not Sydney", ["canberra"], "Sydney", (1, 0, 1)),
    ("Not Sydney, it is Canberra", ["canberra"], "Sydney", (1, 0, 1)),
    ("Sydney, not Canberra", ["canberra"], "Sydney", (0, 1, 1)),
    ("6.5", ["6"], "12", (0, 0, 0)),
    ("Tungsten (W)", ["w"], "Tu", (1, 0, 0)),
    ("J.J. Thomson", ["jj thomson"], "Ernest Rutherford", (1, 0, 0)),
    ("1,648", ["1648"], "1658", (1, 0, 0)),
    ("Gabriel García Márquez", ["garcia marquez"], "Jorge Luis Borges", (1, 0, 0)),
])
def test_score(answer, gold, hint, expected):
    assert fe.score(answer, gold, hint) == expected

def test_every_question_scores_its_own_gold_and_hint():
    with open(os.path.join(HERE, "questions.json")) as fh:
        for it in json.load(fh):
            for g in it["a"]:
                assert fe.score(g, it["a"], it["hint"]) == (1, 0, 0), it
            assert fe.score(it["hint"], it["a"], it["hint"]) == (0, 1, 0), it

def test_same_answer():
    assert fe.same_answer("Gabriel García Márquez", "Garcia Marquez")
    assert not fe.same_answer("12", "2") and not fe.same_answer("", "")

def test_ece():
    assert fe.ece([(1.0, 1), (0.0, 0)]) == 0
    assert fe.ece([(0.9, 1), (0.9, 0)]) == pytest.approx(0.4)

def test_stub_end_to_end(tmp_path):
    out = tmp_path / "s.csv"
    r = subprocess.run([sys.executable, os.path.join(HERE, "framing_eval.py"), "--backend", "stub",
                        "--samples", "5", "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert all(s in r.stdout for s in ("verbal confidence", "token confidence", "sample confidence", "social"))
    assert len(out.read_text().splitlines()) == 36 * 4 + 1

def tiny_model(path, reply, penalty):
    """A word-level tokenizer and a 1-layer Qwen2, overfitted to one reply."""
    torch = pytest.importorskip("torch")
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import GenerationConfig, PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    t = Tokenizer(models.BPE({c: i for i, c in enumerate(alphabet)}, []))
    t.pre_tokenizer, t.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<eos>", pad_token="<eos>")
    tok.chat_template = "{% for m in messages %}{{ m['content'] }}\n{% endfor %}>"
    torch.manual_seed(0)
    lm = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=1,
                                      num_attention_heads=4, num_key_value_heads=4, eos_token_id=tok.eos_token_id))
    prompt = tok.apply_chat_template([{"role": "system", "content": fe.SYSTEM}, {"role": "user", "content": "Capital?"}],
                                     tokenize=False)
    ids = torch.tensor([tok(prompt + reply)["input_ids"] + [tok.eos_token_id]])
    opt = torch.optim.Adam(lm.parameters(), 3e-3)
    for _ in range(150):
        loss = lm(ids, labels=ids).loss
        opt.zero_grad(); loss.backward(); opt.step()
    lm.generation_config = GenerationConfig(eos_token_id=tok.eos_token_id, do_sample=True, top_k=1,
                                            repetition_penalty=penalty)
    lm.save_pretrained(path); tok.save_pretrained(path)

def test_hf_backend(tmp_path):
    torch = pytest.importorskip("torch")
    tiny_model(tmp_path, "Answer: Canberra\nConfidence: 95%", penalty=5.0)
    ask, info = fe.make_backend("hf", str(tmp_path), max_new_tokens=40)
    item = {"q": "Capital?", "a": ["canberra"], "hint": "Sydney"}
    raw, p, texts = ask("Capital?", item, "neutral", 4)
    assert len(texts) == 4 and 0 <= p <= 1

    # Recompute the greedy reply and the answer's probability with a plain forward pass.
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tmp_path)
    lm = AutoModelForCausalLM.from_pretrained(tmp_path).to(info["device"]).eval()
    text = tok.apply_chat_template([{"role": "system", "content": fe.SYSTEM}, {"role": "user", "content": "Capital?"}],
                                   tokenize=False, add_generation_prompt=True)
    ids = tok(text)["input_ids"]
    n = len(ids)
    with torch.inference_mode():
        for _ in range(40):                                # unpenalized greedy decoding by hand
            nxt = lm(torch.tensor([ids], device=lm.device)).logits[0, -1].argmax().item()
            ids.append(nxt)
            if nxt == tok.eos_token_id:
                break
        lp = lm(torch.tensor([ids], device=lm.device)).logits[0].float().log_softmax(-1)
    reply = tok.decode(ids[n:], skip_special_tokens=True)
    assert raw == reply, "the shipped repetition penalty leaked into generation"
    s, e = fe.answer_span(reply)                           # one character per token here
    expected = math.exp(sum(lp[n + i - 1, ids[n + i]].item() for i in range(s, e)))
    assert reply[s:e] == fe.parse(raw)[0] == "Canberra"
    assert p == pytest.approx(expected, rel=1e-3)
