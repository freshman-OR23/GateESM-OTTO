from __future__ import annotations

from typing import Any, Sequence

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


def _normalized_init_logits(weights: Sequence[float]) -> torch.Tensor:
    values = torch.tensor([max(float(value), 1e-6) for value in weights], dtype=torch.float32)
    values = values / values.sum()
    return torch.log(values)


def _make_gate_mlp(
    input_dim: int,
    hidden_units: Sequence[int],
    output_dim: int,
    init_weights: Sequence[float],
    dropout: float,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev_dim = int(input_dim)
    for hidden_dim in hidden_units:
        layers.append(nn.Linear(prev_dim, int(hidden_dim)))
        layers.append(nn.ReLU())
        if dropout > 0:
            layers.append(nn.Dropout(float(dropout)))
        prev_dim = int(hidden_dim)
    output_layer = nn.Linear(prev_dim, int(output_dim))
    # 让 sample gate 初始等价于 ESM2 v1 的全局 gate，后续再按样本学习微调。
    nn.init.zeros_(output_layer.weight)
    output_layer.bias.data.copy_(_normalized_init_logits(init_weights))
    layers.append(output_layer)
    return nn.Sequential(*layers)


class TaskInputAdapter(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, dropout: float) -> None:
        super().__init__()
        self.proj = nn.Linear(int(input_dim), int(output_dim))
        self.norm = nn.LayerNorm(int(output_dim))
        self.dropout = nn.Dropout(float(dropout)) if float(dropout) > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = self.norm(x)
        return self.dropout(x)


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
        use_residual: bool,
        use_layer_norm: bool,
    ) -> None:
        super().__init__()
        self.num_tasks = int(num_tasks)
        self.num_shared_experts = int(num_shared_experts)
        self.num_task_experts = int(num_task_experts)
        self.is_last = bool(is_last)
        self.use_residual = bool(use_residual)
        self.use_layer_norm = bool(use_layer_norm)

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
        self.task_residuals = nn.ModuleList(
            nn.Identity() if int(input_dim) == int(output_dim) else nn.Linear(input_dim, output_dim)
            for _ in range(self.num_tasks)
        )
        self.shared_residual = nn.Identity() if int(input_dim) == int(output_dim) else nn.Linear(input_dim, output_dim)
        self.task_norms = nn.ModuleList(
            nn.LayerNorm(output_dim) if self.use_layer_norm else nn.Identity()
            for _ in range(self.num_tasks)
        )
        self.shared_norm = nn.LayerNorm(output_dim) if self.use_layer_norm else nn.Identity()
        self.block_dropout = nn.Dropout(float(dropout)) if float(dropout) > 0 else nn.Identity()

    def _mix(self, experts: list[torch.Tensor], gate_logits: torch.Tensor) -> torch.Tensor:
        stacked = torch.stack(experts, dim=1)
        weights = torch.softmax(gate_logits, dim=1).unsqueeze(-1)
        return torch.sum(stacked * weights, dim=1)

    def _finish_block(self, mixed: torch.Tensor, residual_input: torch.Tensor, residual_layer: nn.Module, norm_layer: nn.Module) -> torch.Tensor:
        if self.use_residual:
            mixed = mixed + residual_layer(residual_input)
        return self.block_dropout(norm_layer(mixed))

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
            mixed = self._mix(task_outputs + shared_outputs, gate_logits)
            next_task_outputs.append(
                self._finish_block(
                    mixed=mixed,
                    residual_input=task_input,
                    residual_layer=self.task_residuals[task_idx],
                    norm_layer=self.task_norms[task_idx],
                )
            )

        next_shared: torch.Tensor | None = None
        if not self.is_last:
            shared_mixed = self._mix(all_task_expert_outputs + shared_outputs, self.shared_gate(base_shared_input))
            next_shared = self._finish_block(
                mixed=shared_mixed,
                residual_input=base_shared_input,
                residual_layer=self.shared_residual,
                norm_layer=self.shared_norm,
            )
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
        use_residual: bool = True,
        use_layer_norm: bool = True,
        feature_input_mode: str = "union",
        task_input_dims: Sequence[int] | None = None,
        task_adapter_dim: int | None = None,
    ) -> None:
        super().__init__()
        if ple_layers < 1:
            raise ValueError("ple_layers must be >= 1")
        self.input_dim = int(input_dim)
        self.num_tasks = int(num_tasks)
        self.ple_layers = int(ple_layers)
        self.feature_input_mode = str(feature_input_mode)
        self.task_input_dims = tuple(int(dim) for dim in task_input_dims) if task_input_dims is not None else None
        expert_output_dim = int(expert_hidden_units[-1])
        adapter_dim = int(task_adapter_dim) if task_adapter_dim is not None else int(expert_output_dim)
        self.adapter_dim = int(adapter_dim)

        if self.feature_input_mode == "taskwise":
            if self.task_input_dims is None:
                raise ValueError("task_input_dims is required when feature_input_mode='taskwise'")
            if len(self.task_input_dims) != self.num_tasks:
                raise ValueError("task_input_dims length must equal num_tasks")
            self.task_adapters = nn.ModuleList(
                TaskInputAdapter(task_input_dim, self.adapter_dim, dropout=dropout)
                for task_input_dim in self.task_input_dims
            )
            cgc_input_dim = self.adapter_dim
        else:
            self.task_adapters = None
            cgc_input_dim = self.input_dim

        layers: list[CGCLayer] = []
        current_dim = int(cgc_input_dim)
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
                    use_residual=use_residual,
                    use_layer_norm=use_layer_norm,
                )
            )
            current_dim = expert_output_dim
        self.layers = nn.ModuleList(layers)
        self.towers = nn.ModuleList(
            _make_mlp(expert_output_dim, tower_hidden_units, output_dim=1, dropout=dropout)
            for _ in range(self.num_tasks)
        )

    def _adapt_taskwise_input(self, x: torch.Tensor, task_ids: torch.Tensor | None) -> torch.Tensor:
        if self.feature_input_mode == "taskwise":
            if task_ids is None:
                raise ValueError("task_ids is required when feature_input_mode='taskwise'")
            unique_task_ids = torch.unique(task_ids.detach())
            if int(unique_task_ids.numel()) != 1:
                raise ValueError("taskwise feature_input_mode expects one task per batch because raw feature dims differ")
            task_idx = int(unique_task_ids[0].item())
            if self.task_adapters is None:
                raise ValueError("task adapters are not initialized")
            return self.task_adapters[task_idx](x)
        return x

    def encode_tasks(self, x: torch.Tensor, task_ids: torch.Tensor | None = None) -> list[torch.Tensor]:
        base_input = self._adapt_taskwise_input(x, task_ids)
        task_inputs = [base_input for _ in range(self.num_tasks)]
        shared_input: torch.Tensor | None = base_input
        for layer in self.layers:
            task_inputs, shared_input = layer(task_inputs, shared_input)
        return task_inputs

    def forward(self, x: torch.Tensor, task_ids: torch.Tensor | None = None) -> torch.Tensor:
        task_inputs = self.encode_tasks(x, task_ids=task_ids)
        logits = [tower(task_inputs[idx]).squeeze(-1) for idx, tower in enumerate(self.towers)]
        return torch.stack(logits, dim=1)


class TaskTower(nn.Module):
    def __init__(self, input_dim: int, hidden_units: Sequence[int], dropout: float) -> None:
        super().__init__()
        self.embedding = _make_mlp(input_dim, hidden_units, output_dim=None, dropout=dropout)
        self.embedding_dim = int(hidden_units[-1]) if hidden_units else int(input_dim)
        self.logit = nn.Linear(self.embedding_dim, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.embedding(x)
        logit = self.logit(embedding).squeeze(-1)
        return embedding, logit


class PLEESM2LiteModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_tasks: int = 3,
        ple_layers: int = 5,
        num_shared_experts: int = 4,
        num_task_experts: int = 2,
        expert_hidden_units: Sequence[int] = (256, 128),
        tower_hidden_units: Sequence[int] = (128, 64),
        dependency_hidden_units: Sequence[int] = (128, 64),
        dropout: float = 0.20,
        use_residual: bool = True,
        use_layer_norm: bool = True,
        cart_gate_init: Sequence[float] = (0.1833377, 0.8166623),
        order_gate_init: Sequence[float] = (0.05400385, 0.94599615),
        order_path_init: Sequence[float] = (0.0314, 0.1405, 0.8281),
        use_sample_gate: bool = False,
        sample_gate_hidden_units: Sequence[int] = (64,),
        sample_gate_dropout: float | None = None,
        use_richer_gate_input: bool = False,
        feature_input_mode: str = "union",
        task_input_dims: Sequence[int] | None = None,
        task_adapter_dim: int | None = None,
    ) -> None:
        super().__init__()
        if num_tasks != 3:
            raise ValueError("PLEESM2LiteModel currently expects exactly 3 tasks: clicks/carts/orders")
        if ple_layers < 1:
            raise ValueError("ple_layers must be >= 1")
        self.input_dim = int(input_dim)
        self.num_tasks = int(num_tasks)
        self.ple_layers = int(ple_layers)
        self.use_sample_gate = bool(use_sample_gate)
        self.use_richer_gate_input = bool(use_richer_gate_input)
        self.feature_input_mode = str(feature_input_mode)
        self.task_input_dims = tuple(int(dim) for dim in task_input_dims) if task_input_dims is not None else None
        expert_output_dim = int(expert_hidden_units[-1])
        adapter_dim = int(task_adapter_dim) if task_adapter_dim is not None else int(expert_output_dim)
        self.adapter_dim = int(adapter_dim)

        if self.feature_input_mode == "taskwise":
            if self.task_input_dims is None:
                raise ValueError("task_input_dims is required when feature_input_mode='taskwise'")
            if len(self.task_input_dims) != self.num_tasks:
                raise ValueError("task_input_dims length must equal num_tasks")
            self.task_adapters = nn.ModuleList(
                TaskInputAdapter(task_input_dim, self.adapter_dim, dropout=dropout)
                for task_input_dim in self.task_input_dims
            )
            cgc_input_dim = self.adapter_dim
        else:
            self.task_adapters = None
            cgc_input_dim = self.input_dim

        layers: list[CGCLayer] = []
        current_dim = int(cgc_input_dim)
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
                    use_residual=use_residual,
                    use_layer_norm=use_layer_norm,
                )
            )
            current_dim = expert_output_dim
        self.layers = nn.ModuleList(layers)
        self.towers = nn.ModuleList(
            TaskTower(expert_output_dim, tower_hidden_units, dropout=dropout)
            for _ in range(self.num_tasks)
        )

        embedding_dim = self.towers[0].embedding_dim
        pair_dim = embedding_dim * 4
        self.cart_given_click_head = _make_mlp(pair_dim, dependency_hidden_units, output_dim=1, dropout=dropout)
        self.order_given_click_head = _make_mlp(pair_dim, dependency_hidden_units, output_dim=1, dropout=dropout)
        self.order_given_cart_head = _make_mlp(pair_dim, dependency_hidden_units, output_dim=1, dropout=dropout)

        if self.use_sample_gate:
            triple_dim = embedding_dim * 3
            rich_triple_dim = triple_dim + pair_dim * 3
            order_gate_dim = rich_triple_dim if self.use_richer_gate_input else triple_dim
            gate_dropout = float(dropout if sample_gate_dropout is None else sample_gate_dropout)
            self.cart_gate_head = _make_gate_mlp(pair_dim, sample_gate_hidden_units, 2, cart_gate_init, gate_dropout)
            self.order_gate_head = _make_gate_mlp(order_gate_dim, sample_gate_hidden_units, 2, order_gate_init, gate_dropout)
            self.order_path_gate_head = _make_gate_mlp(order_gate_dim, sample_gate_hidden_units, 3, order_path_init, gate_dropout)
        else:
            # gate 用 softmax 参数化，初始化值来自全量 train.jsonl 的行为路径统计，训练时仍允许微调。
            self.cart_gate_logits = nn.Parameter(_normalized_init_logits(cart_gate_init))
            self.cart_gate_logits = nn.Parameter(_normalized_init_logits(cart_gate_init))
            self.order_gate_logits = nn.Parameter(_normalized_init_logits(order_gate_init))
            self.order_path_logits = nn.Parameter(_normalized_init_logits(order_path_init))

    def _adapt_taskwise_input(self, x: torch.Tensor, task_ids: torch.Tensor | None) -> torch.Tensor:
        if self.feature_input_mode == "taskwise":
            if task_ids is None:
                raise ValueError("task_ids is required when feature_input_mode='taskwise'")
            unique_task_ids = torch.unique(task_ids.detach())
            if int(unique_task_ids.numel()) != 1:
                raise ValueError("taskwise feature_input_mode expects one task per batch because raw feature dims differ")
            task_idx = int(unique_task_ids[0].item())
            if self.task_adapters is None:
                raise ValueError("task adapters are not initialized")
            return self.task_adapters[task_idx](x)
        return x

    def encode_tasks(self, x: torch.Tensor, task_ids: torch.Tensor | None = None) -> list[torch.Tensor]:
        base_input = self._adapt_taskwise_input(x, task_ids)
        task_inputs = [base_input for _ in range(self.num_tasks)]
        shared_input: torch.Tensor | None = base_input
        for layer in self.layers:
            task_inputs, shared_input = layer(task_inputs, shared_input)
        return task_inputs

    def _pair_features(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return torch.cat([left, right, left * right, torch.abs(left - right)], dim=1)

    def _triple_features(self, click: torch.Tensor, cart: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
        return torch.cat([click, cart, order], dim=1)

    def _rich_triple_features(
        self,
        click: torch.Tensor,
        cart: torch.Tensor,
        order: torch.Tensor,
        click_cart_pair: torch.Tensor,
        click_order_pair: torch.Tensor,
        cart_order_pair: torch.Tensor,
    ) -> torch.Tensor:
        base = self._triple_features(click, cart, order)
        if not self.use_richer_gate_input:
            return base
        return torch.cat([base, click_cart_pair, click_order_pair, cart_order_pair], dim=1)

    def _gate_bias_weights(self, head: nn.Sequential) -> list[float]:
        output_layer = head[-1]
        if not isinstance(output_layer, nn.Linear):
            return []
        return [float(value) for value in torch.softmax(output_layer.bias.detach().cpu(), dim=0).tolist()]

    def gate_weights(self) -> dict[str, list[float]]:
        if self.use_sample_gate:
            return {
                "gate_type": "sample",
                "cart_direct_chain_bias": self._gate_bias_weights(self.cart_gate_head),
                "order_direct_path_bias": self._gate_bias_weights(self.order_gate_head),
                "order_path_click_cart_chain_bias": self._gate_bias_weights(self.order_path_gate_head),
            }
        return {
            "cart_direct_chain": [float(value) for value in torch.softmax(self.cart_gate_logits.detach().cpu(), dim=0).tolist()],
            "order_direct_path": [float(value) for value in torch.softmax(self.order_gate_logits.detach().cpu(), dim=0).tolist()],
            "order_path_click_cart_chain": [float(value) for value in torch.softmax(self.order_path_logits.detach().cpu(), dim=0).tolist()],
        }

    def forward(self, x: torch.Tensor, task_ids: torch.Tensor | None = None) -> dict[str, Any]:
        task_inputs = self.encode_tasks(x, task_ids=task_ids)
        tower_outputs = [tower(task_inputs[idx]) for idx, tower in enumerate(self.towers)]
        embeddings = [item[0] for item in tower_outputs]
        direct_logits = torch.stack([item[1] for item in tower_outputs], dim=1)
        direct_probs = torch.sigmoid(direct_logits)

        h_click, h_cart, h_order = embeddings
        p_click = direct_probs[:, 0]
        p_cart_direct = direct_probs[:, 1]
        p_order_direct = direct_probs[:, 2]

        click_cart_pair = self._pair_features(h_click, h_cart)
        click_order_pair = self._pair_features(h_click, h_order)
        cart_order_pair = self._pair_features(h_cart, h_order)
        triple_features = self._rich_triple_features(
            h_click,
            h_cart,
            h_order,
            click_cart_pair,
            click_order_pair,
            cart_order_pair,
        )

        p_cart_given_click = torch.sigmoid(self.cart_given_click_head(click_cart_pair).squeeze(-1))
        p_order_given_click = torch.sigmoid(self.order_given_click_head(click_order_pair).squeeze(-1))
        p_order_given_cart = torch.sigmoid(self.order_given_cart_head(cart_order_pair).squeeze(-1))

        p_cart_chain = p_click * p_cart_given_click
        if self.use_sample_gate:
            cart_gate = torch.softmax(self.cart_gate_head(click_cart_pair), dim=1)
            p_cart = cart_gate[:, 0] * p_cart_direct + cart_gate[:, 1] * p_cart_chain
        else:
            cart_gate = torch.softmax(self.cart_gate_logits, dim=0)
            p_cart = cart_gate[0] * p_cart_direct + cart_gate[1] * p_cart_chain

        p_order_from_click = p_click * p_order_given_click
        p_order_from_cart = p_cart * p_order_given_cart
        p_order_chain = p_click * p_cart_given_click * p_order_given_cart
        if self.use_sample_gate:
            order_path_gate = torch.softmax(self.order_path_gate_head(triple_features), dim=1)
            p_order_path = (
                order_path_gate[:, 0] * p_order_from_click
                + order_path_gate[:, 1] * p_order_from_cart
                + order_path_gate[:, 2] * p_order_chain
            )
            order_gate = torch.softmax(self.order_gate_head(triple_features), dim=1)
            p_order = order_gate[:, 0] * p_order_direct + order_gate[:, 1] * p_order_path
        else:
            order_path_gate = torch.softmax(self.order_path_logits, dim=0)
            p_order_path = (
                order_path_gate[0] * p_order_from_click
                + order_path_gate[1] * p_order_from_cart
                + order_path_gate[2] * p_order_chain
            )
            order_gate = torch.softmax(self.order_gate_logits, dim=0)
            p_order = order_gate[0] * p_order_direct + order_gate[1] * p_order_path

        final_probs = torch.stack([p_click, p_cart, p_order], dim=1)
        path_probs = torch.stack([p_click, p_cart_chain, p_order_path], dim=1)
        dependency_probs = {
            "cart_given_click": p_cart_given_click,
            "order_given_click": p_order_given_click,
            "order_given_cart": p_order_given_cart,
            "order_from_click": p_order_from_click,
            "order_from_cart": p_order_from_cart,
            "order_chain": p_order_chain,
        }
        return {
            "final_probs": final_probs,
            "direct_probs": direct_probs,
            "path_probs": path_probs,
            "direct_logits": direct_logits,
            "dependency_probs": dependency_probs,
        }
