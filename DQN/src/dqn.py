import torch
from torch import nn
import torch.nn.functional as F

class DQN(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(DQN, self).__init__()

        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        x = x.view(x.size(0), -1) 
        
        x = F.relu(self.fc1(x))
        return self.fc2(x)

if __name__ == '__main__':
    features_dim = 13
    vechicles_count = 30 
    
    state_dim = vechicles_count * features_dim
    action_dim = 5
    net = DQN(state_dim, action_dim)

    state = torch.randn(16, state_dim)
    output = net(state)

    print(output)