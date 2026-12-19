import torch
from modules.layers import AntiAlias, SampleNorm
torch.set_num_threads(2)
torch.manual_seed(71)
x=torch.rand(1,32,8,8,dtype=torch.double,requires_grad=True)
try:AntiAlias()(x)
except RuntimeError as e:print(str(e))
else:raise AssertionError()
for m in (AntiAlias().double(),SampleNorm(32).double()):
    assert torch.autograd.gradcheck(m,x,fast_mode=True)
    print(type(m).__name__,'gradcheck ok')
    torch.testing.assert_close(m(torch.cat([x,x*20]))[:1],m(x))
    print('peer invariant')
