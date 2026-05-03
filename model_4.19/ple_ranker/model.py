from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


def _make_mlp(input_dim: int, hidden_units: Sequence[int], output_dim: int | None = None, dropout: float = 0.0) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev_dim = int(input_dim)
    for hidden_dim in hidden_units:
        layers.append(nn.Linear(prev_dim, int(hidden_dim)))
        layers.append(nn.ReLU())
        if dropout > 0:
            layers.append(nn.Dropout(float(dropout)))
        prev_dim = int(hidden_dim)
    if output_dim is not None:
        layers.append(nn.Linear(prev_dim, int(output_dim)))
    return nn.Sequential(*layers)


class CGCLayer(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_tasks: int,
        num_shared_experts: int,
        num_task_experts: int,
        expert_hidden_units: Sequence[int],
        dropout: float,
        is_last: bool,
    ) -> None:
        super().__init__()
        self.num_tasks = int(num_tasks)
        self.num_shared_experts = int(num_shared_experts)
        self.num_task_experts = int(num_task_experts)
        self.is_last = bool(is_last)

        self.shared_experts = nn.ModuleList(
            _make_mlp(input_dim, expert_hidden_units, output_dim=output_dim, dropout=dropout)
            for _ in range(self.num_shared_experts)
        )
        self.task_experts = nn.ModuleList(
            nn.ModuleList(
                _make_mlp(input_dim, expert_hidden_units, output_dim=output_dim, dropout=dropout)
                for _ in range(self.num_task_experts)
            )
            for _ in range(self.num_tasks)
        )
        task_gate_dim = self.num_shared_experts + self.num_task_experts
        self.task_gates = nn.ModuleList(
            nn.Linear(input_dim, task_gate_dim)
            for _ in range(self.num_tasks)
        )
        if not self.is_last:
            self.shared_gate = nn.Linear(input_dim, self.num_shared_experts + self.num_tasks * self.num_task_experts)

    def _mix(self, experts: list[torch.Tensor], gate_logits: torch.Tensor) -> torch.Tensor:
        stacked = torch.stack(experts, dim=1)
        weights = torch.softmax(gate_logits, dim=1).unsqueeze(-1)
        return torch.sum(stacked * weights, dim=1)

    def forward(self, task_inputs: list[torch.Tensor], shared_input: torch.Tensor | None) -> tuple[list[torch.Tensor], torch.Tensor | None]:
        base_shared_input = task_inputs[0] if shared_input is None else shared_input
        shared_outputs = [expert(base_shared_input) for expert in self.shared_experts]

        next_task_outputs: list[torch.Tensor] = []
        all_task_expert_outputs: list[torch.Tensor] = []
        for task_idx in range(self.num_tasks):
            task_input = task_inputs[task_idx]
            task_outputs = [expert(task_input) for expert in self.task_experts[task_idx]]
            all_task_expert_outputs.extend(task_outputs)
            gate_logits = self.task_gates[task_idx](task_input)
            next_task_outputs.append(self._mix(task_outputs + shared_outputs, gate_logits))

        next_shared: torch.Tensor | None = None
        if not self.is_last:
            next_shared = self._mix(all_task_expert_outputs + shared_outputs, self.shared_gate(base_shared_input))
        return next_task_outputs, next_shared


class PLEModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_tasks: int = 3,
        ple_layers: int = 3,
        num_shared_experts: int = 4,
        num_task_experts: int = 2,
        expert_hidden_units: Sequence[int] = (256, 128),
        tower_hidden_units: Sequence[int] = (128, 64),
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        if ple_layers < 1:
            raise ValueError("ple_layers must be >= 1")
        self.input_dim = int(input_dim)
        self.num_tasks = int(num_tasks)
        self.ple_layers = int(ple_layers)
        expert_output_dim = int(expert_hidden_units[-1])

        layers: list[CGCLayer] = []
        current_dim = int(input_dim)
        for layer_idx in range(self.ple_layers):
            is_last = layer_idx == self.ple_layers - 1
            layers.append(
                CGCLayer(
                    input_dim=current_dim,
                    output_dim=expert_output_dim,
                    num_tasks=self.num_tasks,
                    num_shared_experts=num_shared_experts,
                    num_task_experts=num_task_experts,
                    expert_hidden_units=expert_hidden_units,
                    dropout=dropout,
                    is_last=is_last,
                )
            )
            current_dim = expert_output_dim
        self.layers = nn.ModuleList(layers)
        self.towers = nn.ModuleList(
            _make_mlp(expert_output_dim, tower_hidden_units, output_dim=1, dropout=dropout)
            for _ in range(self.num_tasks)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        task_inputs = [x for _ in range(self.num_tasks)]
        shared_input: torch.Tensor | None = x
        for layer in self.layers:
            task_inputs, shared_input = layer(task_inputs, shared_input)
        logits = [tower(task_inputs[idx]).squeeze(-1) for idx, tower in enumerate(self.towers)]
        return torch.stack(logits, dim=1)
