"""Validate CUDA execution and autograd; does not validate the GS extensions."""
import json
import platform
import torch

if not torch.cuda.is_available():
    raise SystemExit('FAIL: CUDA unavailable')
device = torch.device('cuda')
x = torch.randn(256, 256, device=device, requires_grad=True)
loss = (x @ x.T).square().mean()
loss.backward()
torch.cuda.synchronize()
assert torch.isfinite(loss) and torch.isfinite(x.grad).all()
raw = torch.nn.Parameter(torch.zeros(32, 3, device=device))
target = torch.full_like(raw, 0.7)
optimizer = torch.optim.Adam([raw], lr=0.05)
initial = (raw.sigmoid() - target).square().mean().item()
for _ in range(100):
    optimizer.zero_grad(set_to_none=True)
    loss = (raw.sigmoid() - target).square().mean()
    loss.backward()
    optimizer.step()
final = (raw.sigmoid() - target).square().mean().item()
assert final < initial * 0.01
print(json.dumps({
    'python': platform.python_version(), 'torch': torch.__version__,
    'cuda_runtime': torch.version.cuda, 'gpu': torch.cuda.get_device_name(),
    'compute_capability': torch.cuda.get_device_capability(),
    'vram_GiB': torch.cuda.get_device_properties(0).total_memory / 2**30,
    'initial_loss': initial, 'final_loss': final,
    'cuda_autograd': 'PASS', 'gaussian_extensions': 'NOT_TESTED',
}, indent=2))
