import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


class MaskedActorCritic(nn.Module):
    def __init__(self, observation_size, action_count, hidden_size=64):
        super().__init__()
        self.observation_size = observation_size
        self.action_count = action_count
        self.hidden_size = hidden_size

        self.actor_body = nn.Sequential(
            nn.Linear(observation_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
        )
        self.critic_body = nn.Sequential(
            nn.Linear(observation_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
        )
        self.actor_head = nn.Linear(hidden_size, action_count)
        self.critic_head = nn.Linear(hidden_size, 1)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=2**0.5)
                nn.init.zeros_(module.bias)
        nn.init.orthogonal_(self.actor_head.weight, gain=0.01)
        nn.init.orthogonal_(self.critic_head.weight, gain=1.0)

    def forward(self, observations):
        logits = self.actor_head(self.actor_body(observations))
        values = self.critic_head(self.critic_body(observations)).squeeze(-1)
        return logits, values


def masked_categorical(logits, action_mask):
    mask = torch.as_tensor(action_mask, dtype=torch.bool, device=logits.device)
    if mask.shape != logits.shape:
        raise ValueError(
            f"Action mask shape {tuple(mask.shape)} does not match logits "
            f"shape {tuple(logits.shape)}."
        )
    if not torch.all(mask.any(dim=-1)):
        raise ValueError("Every observation must have at least one valid action.")
    return Categorical(
        logits=logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
    )


def select_action(model, observation, action_mask, deterministic=True):
    observation_tensor = torch.as_tensor(
        np.asarray(observation, dtype=np.float32)
    ).reshape(1, -1)
    mask_tensor = torch.as_tensor(action_mask, dtype=torch.bool).reshape(1, -1)
    with torch.no_grad():
        logits, _ = model(observation_tensor)
        distribution = masked_categorical(logits, mask_tensor)
        if deterministic:
            action = logits.masked_fill(
                ~mask_tensor, torch.finfo(logits.dtype).min
            ).argmax(dim=-1)
        else:
            action = distribution.sample()
    return int(action.item())


def create_shared_adam(model, learning_rate):
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        eps=1e-5,
    )
    for parameter in model.parameters():
        state = optimizer.state[parameter]
        state["step"] = torch.zeros((), dtype=torch.float32).share_memory_()
        state["exp_avg"] = torch.zeros_like(parameter).share_memory_()
        state["exp_avg_sq"] = torch.zeros_like(parameter).share_memory_()
    return optimizer


def save_checkpoint(path, model, num_timesteps):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    checkpoint = {
        "state_dict": {
            name: tensor.detach().cpu().clone()
            for name, tensor in model.state_dict().items()
        },
        "observation_size": int(model.observation_size),
        "action_count": int(model.action_count),
        "hidden_size": int(model.hidden_size),
        "num_timesteps": int(num_timesteps),
    }
    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, path)


def load_checkpoint(path, device="cpu"):
    numpy_scalar_globals = [
        np._core.multiarray.scalar,
        np.dtype,
        type(np.dtype(np.int64)),
    ]
    with torch.serialization.safe_globals(numpy_scalar_globals):
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    required_keys = {
        "state_dict",
        "observation_size",
        "action_count",
        "hidden_size",
        "num_timesteps",
    }
    if not isinstance(checkpoint, dict) or not required_keys.issubset(checkpoint):
        raise ValueError(f"Invalid A3C checkpoint: {path}")

    model = MaskedActorCritic(
        observation_size=int(checkpoint["observation_size"]),
        action_count=int(checkpoint["action_count"]),
        hidden_size=int(checkpoint["hidden_size"]),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, int(checkpoint["num_timesteps"])
