import torch, time, sys
sys.path.insert(0, r'training\tools\policy_head')
from train_conv_policy import ConvPolicyHead

torch.set_num_threads(8)
print(f'CPU threads: {torch.get_num_threads()}')

model = ConvPolicyHead(n_channels=64, n_blocks=6, head_channels=8)
x = torch.randn(512, 1134)
y = torch.randint(0, 209, (512,))

# CPU: full training step
opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
model.train()
for _ in range(5):
    loss = torch.nn.functional.cross_entropy(model(x), y)
    opt.zero_grad(); loss.backward(); opt.step()
t0 = time.time()
for _ in range(100):
    loss = torch.nn.functional.cross_entropy(model(x), y)
    opt.zero_grad(); loss.backward(); opt.step()
cpu_time = time.time() - t0
print(f'CPU full step: {100/cpu_time:.1f} batch/s ({cpu_time/100*1000:.1f} ms/step)')

# DirectML: full training step
import torch_directml
dml = torch_directml.device()
model_d = ConvPolicyHead(n_channels=64, n_blocks=6, head_channels=8).to(dml)
opt_d = torch.optim.SGD(model_d.parameters(), lr=0.05, momentum=0.9)
xd = x.to(dml); yd = y.to(dml)
model_d.train()
for _ in range(5):
    loss = torch.nn.functional.cross_entropy(model_d(xd), yd)
    opt_d.zero_grad(); loss.backward(); opt_d.step()
torch_directml.empty_cache()
t0 = time.time()
for _ in range(100):
    loss = torch.nn.functional.cross_entropy(model_d(xd), yd)
    opt_d.zero_grad(); loss.backward(); opt_d.step()
dml_time = time.time() - t0
print(f'DirectML full step: {100/dml_time:.1f} batch/s ({dml_time/100*1000:.1f} ms/step)')

if 100/cpu_time > 100/dml_time:
    print(f'Winner: CPU ({100/cpu_time / (100/dml_time):.1f}x faster)')
else:
    print(f'Winner: DirectML ({100/dml_time / (100/cpu_time):.1f}x faster)')
