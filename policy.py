"""PPO networks. Z2 projection on stance-ordered legs; no copied third-party code."""
import torch
from torch import nn
from simulator import CFG,P,ROOT
torch.set_num_threads(1)
class Policy(nn.Module):
    def __init__(self,mirrored=True):
        super().__init__(); h=P['hidden']; self.mirrored=mirrored
        self.register_buffer('mx',torch.tensor([1,1,-1,1,1,-1,1,-1,-1,1,-1,-1,1,1,-1,1,-1,1,1,-1,1],dtype=torch.float32))
        self.register_buffer('ma',torch.tensor([1,-1,1,1,-1,1],dtype=torch.float32))
        self.actor=nn.Sequential(nn.Linear(21,h),nn.Tanh(),nn.Linear(h,h),nn.Tanh(),nn.Linear(h,6))
        with torch.no_grad():
            self.actor[-1].weight.mul_(.1);self.actor[-1].bias.zero_()
    def forward(self,x):
        if not self.mirrored:return self.actor(x)
        a,b=self.actor(torch.cat((x,x*self.mx),dim=0)).chunk(2,0)
        return (a+b*self.ma)*.5
    @torch.jit.export
    def act(self,x):
        return torch.tanh(self.forward(x))
def load(variant='MI',seed=17):
    cp=torch.load(ROOT/'policies'/f'{variant}_{seed}.pt',map_location='cpu',weights_only=True)
    net=Policy(cp['mirror']);net.load_state_dict(cp['actor']);net.eval()
    return net
