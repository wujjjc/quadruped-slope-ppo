"""Final MI model, first seed fixed before evaluation. Inference returns bounded residuals."""
from policy import *
from simulator import *
class Inference(nn.Module):
    def __init__(self):
        super().__init__();self.net=load('MI',CFG['seeds'][0])
    def forward(self,x):return self.net.act(x)
if __name__=='__main__':
    m=Inference().eval();fp=ROOT/'policies'/'final.jit'
    j=torch.jit.script(m);j.save(str(fp));a=torch.jit.load(str(fp))
    x=torch.randn(300,21,generator=torch.Generator().manual_seed(123))
    torch.testing.assert_close(a(x),m(x),atol=1e-6,rtol=1e-6)
    print('TorchScript test passed. [batch,21] -> [batch,6]')
