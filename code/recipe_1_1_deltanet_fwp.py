"""
Recipe 1.1: DeltaNet-Style Fast Weight Programmer
Complete, runnable implementation with gradient checkpointing support.

Requirements: torch >= 2.0, einops

Update rule (delta_rule=True, the default):
    W_t = W_{t-1} + sigma(beta_t) * (v_t - W_{t-1} phi(k_t)) (x) phi(k_t)
    y_t = W_t phi(q_t)

With delta_rule=False the error-correction term is dropped and the update is the
plain cumulative outer product of Theorem 1.1 (v_bar_t = 0, sigma(beta_t) = 1 when
beta is saturated), i.e. an unnormalised linear Transformer.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint  # explicit: `import torch` alone does not guarantee this submodule
from einops import einsum
from typing import Optional, Tuple


class DeltaNetFWP(nn.Module):
    """DeltaNet-style Fast Weight Programmer."""

    def __init__(
        self,
        d_model: int,
        d_key: Optional[int] = None,
        d_value: Optional[int] = None,
        feature_map: str = 'elu',
        use_checkpoint: bool = False,
        delta_rule: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_key = d_key or d_model // 4
        self.d_value = d_value or d_model
        self.use_checkpoint = use_checkpoint
        self.delta_rule = delta_rule

        self.q_proj = nn.Linear(d_model, self.d_key, bias=False)
        self.k_proj = nn.Linear(d_model, self.d_key, bias=False)
        self.v_proj = nn.Linear(d_model, self.d_value, bias=False)
        self.beta_proj = nn.Linear(d_model, 1, bias=True)
        self.out_proj = nn.Linear(self.d_value, d_model, bias=False)

        if feature_map == 'identity':
            self.phi = lambda x: x
        elif feature_map == 'elu':
            self.phi = lambda x: F.elu(x) + 1.0
        elif feature_map == 'relu':
            self.phi = lambda x: F.relu(x)
        else:
            raise ValueError(f"Unknown feature_map: {feature_map}")
        self.phi_dim = self.d_key

        nn.init.constant_(self.beta_proj.bias, 0.0)

    # ------------------------------------------------------------------ core
    def _write(self, W: torch.Tensor, phi_k: torch.Tensor, v: torch.Tensor,
               write_strength: torch.Tensor) -> torch.Tensor:
        """One fast-weight write. Shapes: W (b,dv,dk); phi_k (b,dk); v (b,dv); strength (b,1)."""
        if self.delta_rule:
            error = v - einsum(W, phi_k, 'b v d, b d -> b v')
        else:
            error = v
        return W + einsum(write_strength * error, phi_k, 'b v, b d -> b v d')

    def forward(
        self,
        x: torch.Tensor,
        return_state: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        batch, seq_len, _ = x.shape

        if self.use_checkpoint and self.training:
            outputs = []
            W = torch.zeros(batch, self.d_value, self.phi_dim, device=x.device, dtype=x.dtype)
            for t in range(seq_len):
                out_t, W = torch.utils.checkpoint.checkpoint(
                    self._step, x[:, t:t + 1, :], W, use_reentrant=False
                )
                outputs.append(out_t)
            output = torch.cat(outputs, dim=1)
        else:
            output, W = self._forward_sequential(x)

        return (output, W) if return_state else (output, None)

    def _step(self, x_t: torch.Tensor, W: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        q = self.q_proj(x_t).squeeze(1)
        k = self.k_proj(x_t).squeeze(1)
        v = self.v_proj(x_t).squeeze(1)
        strength = torch.sigmoid(self.beta_proj(x_t).squeeze(1))  # (b,1)

        phi_k, phi_q = self.phi(k), self.phi(q)
        W_new = self._write(W, phi_k, v, strength)
        y = einsum(W_new, phi_q, 'b v d, b d -> b v')
        return self.out_proj(y).unsqueeze(1), W_new

    def _forward_sequential(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch, seq_len, _ = x.shape
        Phi_K = self.phi(self.k_proj(x))
        Phi_Q = self.phi(self.q_proj(x))
        V = self.v_proj(x)
        B = torch.sigmoid(self.beta_proj(x))  # (b,T,1)

        W = torch.zeros(batch, self.d_value, self.phi_dim, device=x.device, dtype=x.dtype)
        outputs = []
        for t in range(seq_len):
            W = self._write(W, Phi_K[:, t, :], V[:, t, :], B[:, t, :])
            outputs.append(einsum(W, Phi_Q[:, t, :], 'b v d, b d -> b v'))
        return self.out_proj(torch.stack(outputs, dim=1)), W


def reference_linear_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """Unnormalised causal linear attention: y_t = sum_{s<=t} (q_t . k_s) v_s."""
    scores = torch.einsum('btd,bsd->bts', Q, K)
    causal = torch.tril(torch.ones(scores.shape[-2:], device=Q.device, dtype=Q.dtype))
    return torch.einsum('bts,bsv->btv', scores * causal, V)


def test_linear_attention_equivalence(atol: float = 1e-4) -> None:
    """Theorem 1.1 check: with delta_rule=False and unit write strength the FWP
    output equals reference causal linear attention (before the output projection)."""
    torch.manual_seed(42)
    batch, seq_len, d_model, d_key = 2, 16, 64, 16
    m = DeltaNetFWP(d_model, d_key, feature_map='identity', delta_rule=False)
    # sigmoid(beta) -> 1 (saturated), so every write is the full outer product
    nn.init.constant_(m.beta_proj.bias, 40.0)
    nn.init.zeros_(m.beta_proj.weight)

    x = torch.randn(batch, seq_len, d_model)
    with torch.no_grad():
        fwp_out, W = m(x, return_state=True)
        ref = m.out_proj(reference_linear_attention(m.q_proj(x), m.k_proj(x), m.v_proj(x)))
    err = (fwp_out - ref).abs().max().item()
    assert err < atol, f"FWP / linear-attention mismatch: max abs err {err:.3e}"
    print(f"[ok] FWP == linear attention (max abs err {err:.2e}); state shape {tuple(W.shape)}")


def test_delta_rule_differs() -> None:
    """The error-correction term must actually change the output."""
    torch.manual_seed(0)
    x = torch.randn(1, 12, 32)
    a = DeltaNetFWP(32, 8, feature_map='identity', delta_rule=True)
    b = DeltaNetFWP(32, 8, feature_map='identity', delta_rule=False)
    b.load_state_dict(a.state_dict())
    with torch.no_grad():
        diff = (a(x)[0] - b(x)[0]).abs().max().item()
    assert diff > 1e-6, "delta rule had no effect"
    print(f"[ok] delta rule changes output (max diff {diff:.3e})")


def test_checkpoint_matches_sequential() -> None:
    torch.manual_seed(1)
    x = torch.randn(2, 10, 32)
    m = DeltaNetFWP(32, 8, use_checkpoint=True)
    m.train()
    y_ckpt, _ = m(x)
    m.use_checkpoint = False
    y_seq, _ = m(x)
    assert torch.allclose(y_ckpt, y_seq, atol=1e-5), "checkpoint path diverges from sequential path"
    print("[ok] checkpointed path matches sequential path")


if __name__ == "__main__":
    import time

    test_linear_attention_equivalence()
    test_delta_rule_differs()
    test_checkpoint_matches_sequential()

    model = DeltaNetFWP(d_model=512, d_key=128, feature_map='elu')
    x = torch.randn(4, 1024, 512)
    with torch.no_grad():
        _ = model(x)  # warm-up
        start = time.time()
        out, W = model(x, return_state=True)
    print(f"Forward pass: {(time.time() - start) * 1000:.2f} ms  output {tuple(out.shape)}  state {tuple(W.shape)}")
    print(f"Associative capacity (orthogonal keys): <= d_key = {W.shape[-1]} patterns")
