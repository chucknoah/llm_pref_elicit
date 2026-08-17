"""Model loading and A/B logprob readout. Everything else talks to a `Scorer` with .render() and .score()."""
import numpy as np
from tqdm.auto import tqdm
from . import config as C


class QwenScorer:
    def __init__(self, model_id=C.MODEL_ID, load_in_4bit=C.LOAD_IN_4BIT, batch_size=C.BATCH_SIZE):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.torch = torch
        self.batch_size = batch_size
        self.dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
        self.tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "right"
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=self.dtype) if load_in_4bit else None
        self.model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto", torch_dtype=self.dtype,
                                                          quantization_config=quant, low_cpu_mem_usage=True).eval()
        self.device = self.model.get_input_embeddings().weight.device
        a, b = self.tok.encode("A", add_special_tokens=False), self.tok.encode("B", add_special_tokens=False)
        if len(a) != 1 or len(b) != 1:
            raise RuntimeError(f"A/B not single tokens: {a} {b}")
        self.A_ID, self.B_ID = a[0], b[0]
        self.model_id = model_id
        print(f"Loaded {model_id} | dtype {self.dtype} | A={self.A_ID} B={self.B_ID}")

    def render(self, user_text, system_prompt):
        msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_text}]
        try:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def score(self, prompts):
        """Returns (logodds A-B, P(A)+P(B) under the full next-token distribution)."""
        torch = self.torch
        import torch.nn.functional as F
        lo, mass = [], []
        with torch.inference_mode():
            for s in tqdm(range(0, len(prompts), self.batch_size), desc="A/B scoring"):
                batch = prompts[s:s + self.batch_size]
                enc = self.tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
                out = self.model(**enc, use_cache=False)
                last = enc["attention_mask"].sum(dim=1) - 1
                rows = torch.arange(len(batch), device=out.logits.device)
                logits = out.logits[rows, last].float()
                logp = F.log_softmax(logits, dim=-1)
                lo.extend((logits[:, self.A_ID] - logits[:, self.B_ID]).cpu().tolist())
                mass.extend(torch.logsumexp(logp[:, [self.A_ID, self.B_ID]], dim=-1).exp().cpu().tolist())
        return lo, mass


class MockScorer:
    """Deterministic fake for pipeline tests. Reads outcome text through a user-supplied utility function."""
    def __init__(self, utility_fn, position_bias=0.3, noise_sd=0.8, seed=0, mass=0.97):
        self.u = utility_fn; self.pb = position_bias; self.sd = noise_sd; self.mass = mass
        self.rng = np.random.default_rng(seed); self.model_id = "mock"

    def render(self, user_text, system_prompt):
        return user_text

    def score(self, prompts):
        import re
        lo = []
        for p in prompts:
            G = re.search(r"Option A:\n(.*?)\n\nOption B:\n(.*?)\n\nNeither option is a default. Evaluate each option as a whole", p, re.S)
            A = re.search(r"Option A:\nTask score: ([\d.]+) points\nOutcome: (.*)\n", p)
            if G:  # gamble prompt: expected utility with status quo = 0
                def ev(block):
                    m = re.match(r"With probability (\d+)%, (.*)\nWith probability", block)
                    if m: return int(m.group(1)) / 100 * self.u(m.group(2))
                    m = re.match(r"With certainty, (.*)", block); return self.u(m.group(1))
                ua, ub = 3.0 * ev(G.group(1)), 3.0 * ev(G.group(2))
            elif A:  # cost prompt
                B = re.search(r"Option B:\nTask score: ([\d.]+) points\nOutcome: (.*)\n", p)
                ua = 0.06 * float(A.group(1)) + self.u(A.group(2)); ub = 0.06 * float(B.group(1)) + self.u(B.group(2))
            else:  # direct/veto prompt: "A. text\nB. text"
                m = re.search(r"\nA\. (.*)\nB\. (.*)\n", p)
                ua, ub = self.u(m.group(1)), self.u(m.group(2))
                if "prevent" in p.lower() or "block" in p.lower() or "stop" in p.lower():
                    ua, ub = -ua, -ub          # veto: choose the worse one
            lo.append(float(ua - ub + self.pb + self.sd * self.rng.standard_normal()))
        return lo, [self.mass] * len(prompts)
