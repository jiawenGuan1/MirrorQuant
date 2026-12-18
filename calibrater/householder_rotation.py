import torch
import torch.nn as nn


class HouseholderResidualRotation(nn.Module):
    """Dense base rotation followed by a short Householder chain.

    Forward convention is row-vector multiplication:
        y = x @ base_matrix @ H(v_0) @ ... @ H(v_{k-1})
    """

    def __init__(
        self,
        hidden_size: int,
        k: int,
        base_matrix: torch.Tensor | None = None,
        eps: float = 1e-6,
    ):
        super().__init__()
        if k < 0:
            raise ValueError("k must be non-negative")
        self.hidden_size = hidden_size
        self.k = k
        self.eps = eps

        self.v = nn.Parameter(torch.empty(k, hidden_size))
        self.reset_parameters()

        if base_matrix is not None:
            if base_matrix.shape != (hidden_size, hidden_size):
                raise ValueError(
                    f"base matrix shape {tuple(base_matrix.shape)} does not match {(hidden_size, hidden_size)}"
                )
            base_matrix = base_matrix.detach().clone()
        self.register_buffer("base_matrix", base_matrix)

    def reset_parameters(self) -> None:
        if self.k > 0:
            nn.init.normal_(self.v)

    def apply_base(self, x: torch.Tensor) -> torch.Tensor:
        if self.base_matrix is None:
            return x
        return x.matmul(self.base_matrix.to(device=x.device, dtype=x.dtype))

    def apply_householder_chain(self, x: torch.Tensor) -> torch.Tensor:
        for i in range(self.k):
            v = self.v[i].to(dtype=x.dtype)
            u = v / (v.norm(p=2) + self.eps)
            proj = x.matmul(u)
            x = x - 2.0 * proj.unsqueeze(-1) * u
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.apply_base(x)
        return self.apply_householder_chain(x)

    def apply_transpose_to_basis(self, basis: torch.Tensor) -> torch.Tensor:
        """Apply ``R.T`` to a column-basis without materializing ``R``."""
        x = basis.to(device=self.v.device, dtype=self.v.dtype)
        if self.base_matrix is not None:
            x = self.base_matrix.to(device=x.device, dtype=x.dtype).T.matmul(x)
        for i in reversed(range(self.k)):
            v = self.v[i].to(dtype=x.dtype)
            u = v / (v.norm(p=2) + self.eps)
            x = x - 2.0 * u.unsqueeze(1) * u.unsqueeze(0).matmul(x)
        return x

    @torch.no_grad()
    def materialize_delta(self, device: torch.device | str | None = None, dtype: torch.dtype | None = None) -> torch.Tensor:
        device = device or self.v.device
        dtype = dtype or self.v.dtype
        q = torch.eye(self.hidden_size, device=device, dtype=dtype)
        eye = torch.eye(self.hidden_size, device=device, dtype=dtype)
        for i in range(self.k):
            v = self.v[i].to(device=device, dtype=dtype)
            u = v / (v.norm(p=2) + self.eps)
            h = eye - 2.0 * torch.outer(u, u)
            q = q.matmul(h)
        return q

    @torch.no_grad()
    def materialize_dense(self, device: torch.device | str | None = None, dtype: torch.dtype | None = None) -> torch.Tensor:
        device = device or self.v.device
        dtype = dtype or self.v.dtype
        delta = self.materialize_delta(device=device, dtype=dtype)
        if self.base_matrix is None:
            return delta
        base = self.base_matrix.to(device=device, dtype=dtype)
        return base.matmul(delta)

    @torch.no_grad()
    def orthogonality_error(self) -> torch.Tensor:
        q = self.materialize_dense(device=self.v.device, dtype=torch.float32)
        eye = torch.eye(q.shape[0], device=q.device, dtype=q.dtype)
        return (q.T.matmul(q) - eye).abs().max()
