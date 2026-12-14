"""The sensation token from MotorCircuitLLM2Claude, inference only.

The ring's egocentric angle becomes a 64-neuron bump; a trained projector turns it
into 2 soft tokens inside Qwen's prompt. Qwen stays frozen. The projector is
trained by sensation.py in MotorCircuitLLM2Claude and saved as sense.pt.
"""
import time
import numpy as np
import torch
import torch.nn as nn

import qwen

SENSE_TOKENS = 2
MARK = 'SENSEMARK'
PHRASES = {0: 'straight ahead of me', 45: 'ahead of me and to my right', 90: 'to my right',
           135: 'behind me and to my right', 180: 'right behind me',
           -45: 'ahead of me and to my left', -90: 'to my left', -135: 'behind me and to my left'}
QUESTIONS = {'where': 'Where is the {obj}? Answer in one short sentence.',
             'side': 'Is the {obj} on my left or on my right? Answer in one short sentence.',
             'turn': 'Should I turn left or right to face the {obj}? Answer in one short sentence.'}


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def bump(angle, n=64, kappa=4.0):
    prefs = 2 * np.pi * np.arange(n) / n
    a = np.exp(kappa * np.cos(prefs - angle))
    return a / a.sum() * n  # mean 1


class Projector(nn.Module):
    def __init__(self, d, k=SENSE_TOKENS, n=64, hidden=256, rms=1.0):
        super().__init__()
        self.k, self.d, self.rms = k, d, rms
        self.net = nn.Sequential(nn.Linear(n, hidden), nn.GELU(), nn.Linear(hidden, k * d))

    def forward(self, bumps):
        x = self.net(bumps).view(-1, self.k, self.d)
        # match the typical size of a real token embedding
        return x / x.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() * self.rms


# ---------------------------------------------------------------- prompts with soft tokens
def user_parts(tok, question, sense=True):
    """Chat-templated prompt split around the sensation slot."""
    content = (f'{MARK} {question}' if sense else question)
    text = qwen.chat(tok, content)
    if not sense:
        return text, ''
    i = text.lower().find(MARK.lower())
    return text[:i], text[i + len(MARK):]


def ids(tok, text):
    return tok(text, add_special_tokens=False, return_token_type_ids=False)['input_ids']


def embed_batch(model, tok, items, proj, answers=None):
    """items: list of (question, ego_angle or None). Builds inputs_embeds.

    With answers: right-padded, labels on the answer tokens only (training).
    Without: left-padded for generation.
    """
    emb = model.get_input_embeddings()
    dev = emb.weight.device
    seqs, labels = [], []
    sense_angles = [a for _, a in items if a is not None]
    soft = None
    if sense_angles:
        b = torch.tensor(np.stack([bump(a) for a in sense_angles]), dtype=torch.float32, device=dev)
        soft = proj(b).to(emb.weight.dtype)
    si = 0
    for j, (q, a) in enumerate(items):
        pre, post = user_parts(tok, q, sense=a is not None)
        parts = [emb(torch.tensor(ids(tok, pre), device=dev))]
        lab = [-100] * parts[0].shape[0]
        if a is not None:
            parts.append(soft[si])
            si += 1
            lab += [-100] * SENSE_TOKENS
        if post:
            p = emb(torch.tensor(ids(tok, post), device=dev))
            parts.append(p)
            lab += [-100] * p.shape[0]
        if answers is not None:
            ans = ids(tok, answers[j]) + [tok.eos_token_id if tok.eos_token_id is not None else tok.pad_token_id]
            if '<|im_end|>' in tok.get_vocab():
                ans[-1] = tok.convert_tokens_to_ids('<|im_end|>')
            parts.append(emb(torch.tensor(ans, device=dev)))
            lab += ans
        seqs.append(torch.cat(parts))
        labels.append(lab)
    L = max(s.shape[0] for s in seqs)
    pad = emb(torch.tensor([tok.pad_token_id], device=dev))[0]
    E = torch.stack([torch.cat([s, pad.expand(L - s.shape[0], -1)]) if answers is not None
                     else torch.cat([pad.expand(L - s.shape[0], -1), s]) for s in seqs])
    M = torch.tensor([[1] * s.shape[0] + [0] * (L - s.shape[0]) if answers is not None
                      else [0] * (L - s.shape[0]) + [1] * s.shape[0] for s in seqs], device=dev)
    if answers is None:
        return E, M
    Y = torch.tensor([lab + [-100] * (L - len(lab)) for lab in labels], device=dev)
    return E, M, Y


@torch.no_grad()
def answer(model, tok, proj, items, batch=16, max_new_tokens=32):
    outs = []
    for s in range(0, len(items), batch):
        E, M = embed_batch(model, tok, items[s:s + batch], proj)
        g = model.generate(inputs_embeds=E, attention_mask=M, max_new_tokens=max_new_tokens,
                           do_sample=False, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(g, skip_special_tokens=True)
    return [o.strip() for o in outs]



def load_projector(path, device):
    z = torch.load(path, map_location=device)
    p = Projector(z['d'], k=z['k'], rms=z['rms']).to(device)
    p.load_state_dict(z['state'])
    return p.eval()


