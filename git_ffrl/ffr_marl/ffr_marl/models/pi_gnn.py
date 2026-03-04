"""
Physics-Informed Graph Neural Network (PI-GNN) for Power Systems.

This module implements a GNN that encodes power system physics directly into
the message passing mechanism, including:
- Admittance-weighted edges from the Ybus matrix
- Power flow physics in the aggregation kernel
- Swing equation dynamics in node updates
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple


class PowerFlowKernel(nn.Module):
    """
    Computes power-flow-aware edge weights for message passing.

    Implements: ψ(V_i, V_j, θ_ij) = V_i * V_j * [cos(θ_ij), sin(θ_ij)]

    This kernel captures the fundamental AC power flow relationship where
    power transfer depends on voltage magnitudes and angle differences.
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        # Learnable transformation of power flow features
        self.pf_transform = nn.Sequential(
            nn.Linear(4, hidden_dim),  # [V_i, V_j, cos(θ_ij), sin(θ_ij)]
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(
        self,
        V_i: torch.Tensor,
        V_j: torch.Tensor,
        theta_ij: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute power flow kernel values.

        Args:
            V_i: Voltage magnitude at source node [batch, num_edges]
            V_j: Voltage magnitude at target node [batch, num_edges]
            theta_ij: Angle difference θ_i - θ_j [batch, num_edges]

        Returns:
            Kernel values [batch, num_edges, hidden_dim]
        """
        cos_theta = torch.cos(theta_ij)
        sin_theta = torch.sin(theta_ij)

        # Stack power flow features
        pf_features = torch.stack([V_i, V_j, cos_theta, sin_theta], dim=-1)

        # Transform to edge weights
        return self.pf_transform(pf_features)


class SwingEquationLayer(nn.Module):
    """
    Embeds swing equation dynamics into node features.

    Swing equation: M * dω/dt = P_m - P_e - D * (ω - ω_0)

    This layer learns to extract relevant dynamics from node features
    that correspond to the swing equation behavior.
    """

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        # Process current state and derivative
        self.state_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # Learn inertia and damping effects
        self.dynamics_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh()  # Bounded output for stability
        )

    def forward(
        self,
        h: torch.Tensor,
        h_prev: Optional[torch.Tensor] = None,
        dt: float = 0.01
    ) -> torch.Tensor:
        """
        Apply swing equation dynamics to node features.

        Args:
            h: Current node features [batch, num_nodes, input_dim]
            h_prev: Previous node features (for derivative) [batch, num_nodes, input_dim]
            dt: Time step for derivative approximation

        Returns:
            Dynamics-enhanced features [batch, num_nodes, hidden_dim]
        """
        state = self.state_net(h)

        if h_prev is not None:
            # Approximate derivative
            dh_dt = (h - h_prev) / dt
            derivative = self.state_net(dh_dt)
        else:
            derivative = torch.zeros_like(state)

        # Combine state and derivative (like [h, dh/dt] in swing equation)
        combined = torch.cat([state, derivative], dim=-1)

        return self.dynamics_net(combined)


class PIGNNLayer(nn.Module):
    """
    Single Physics-Informed GNN layer.

    Message passing with physics-informed aggregation:
    h_i^{l+1} = σ(W_0 h_i^l + Σ_j |Y_ij| * ψ(V_i,V_j,θ_ij) * W_1 h_j^l + W_2 f_swing(h_i^l))
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        use_power_flow: bool = True,
        use_swing: bool = True
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.use_power_flow = use_power_flow
        self.use_swing = use_swing

        # Self-connection weights
        self.W_self = nn.Linear(input_dim, output_dim, bias=False)

        # Neighbor aggregation weights
        self.W_neighbor = nn.Linear(input_dim, output_dim, bias=False)

        # Power flow kernel
        if use_power_flow:
            self.pf_kernel = PowerFlowKernel(output_dim)
            self.pf_combine = nn.Linear(output_dim * 2, output_dim)

        # Swing dynamics
        if use_swing:
            self.swing_layer = SwingEquationLayer(input_dim, output_dim)
            self.W_swing = nn.Linear(output_dim, output_dim, bias=False)

        # Bias and normalization
        self.bias = nn.Parameter(torch.zeros(output_dim))
        self.layer_norm = nn.LayerNorm(output_dim)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        V: Optional[torch.Tensor] = None,
        theta: Optional[torch.Tensor] = None,
        h_prev: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass of PI-GNN layer.

        Args:
            h: Node features [batch, num_nodes, input_dim]
            edge_index: Edge connectivity [2, num_edges]
            edge_attr: Edge attributes including |Y_ij| [num_edges, edge_dim]
            V: Voltage magnitudes [batch, num_nodes]
            theta: Voltage angles [batch, num_nodes]
            h_prev: Previous layer features for swing dynamics

        Returns:
            Updated node features [batch, num_nodes, output_dim]
        """
        batch_size, num_nodes, _ = h.shape
        src, dst = edge_index[0], edge_index[1]

        # Self connection
        h_self = self.W_self(h)

        # Neighbor aggregation with admittance weighting
        Y_mag = edge_attr[:, 0]  # Admittance magnitude |Y_ij|

        # Gather neighbor features
        h_src = h[:, src, :]  # [batch, num_edges, input_dim]
        h_transformed = self.W_neighbor(h_src)  # [batch, num_edges, output_dim]

        # Weight by admittance
        Y_weight = Y_mag.unsqueeze(0).unsqueeze(-1)  # [1, num_edges, 1]
        h_weighted = h_transformed * Y_weight

        # Apply power flow kernel if available
        if self.use_power_flow and V is not None and theta is not None:
            V_src = V[:, src]  # [batch, num_edges]
            V_dst = V[:, dst]
            theta_diff = theta[:, src] - theta[:, dst]

            pf_weights = self.pf_kernel(V_src, V_dst, theta_diff)  # [batch, num_edges, output_dim]
            h_weighted = self.pf_combine(torch.cat([h_weighted, pf_weights], dim=-1))

        # Aggregate (scatter_add equivalent)
        h_agg = torch.zeros(batch_size, num_nodes, self.output_dim, device=h.device)
        dst_expanded = dst.unsqueeze(0).unsqueeze(-1).expand(batch_size, -1, self.output_dim)
        h_agg = h_agg.scatter_add(1, dst_expanded, h_weighted)

        # Add swing dynamics if available
        if self.use_swing:
            h_swing = self.swing_layer(h, h_prev)
            h_swing = self.W_swing(h_swing)
        else:
            h_swing = 0

        # Combine all components
        h_out = h_self + h_agg + h_swing + self.bias
        h_out = self.layer_norm(h_out)
        h_out = F.relu(h_out)

        return h_out


class PIGNN(nn.Module):
    """
    Complete Physics-Informed Graph Neural Network for power systems.

    Architecture:
    1. Input embedding layer
    2. Multiple PI-GNN layers with physics-informed message passing
    3. Output projection for RL agent observations
    """

    def __init__(
        self,
        node_input_dim: int,
        edge_input_dim: int,
        hidden_dim: int = 128,
        output_dim: int = 64,
        num_layers: int = 3,
        use_power_flow: bool = True,
        use_swing: bool = True,
        dropout: float = 0.1
    ):
        super().__init__()
        self.node_input_dim = node_input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers

        # Input embedding
        self.node_embed = nn.Sequential(
            nn.Linear(node_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.edge_embed = nn.Sequential(
            nn.Linear(edge_input_dim, hidden_dim),
            nn.ReLU()
        )

        # PI-GNN layers
        self.gnn_layers = nn.ModuleList([
            PIGNNLayer(
                input_dim=hidden_dim,
                output_dim=hidden_dim,
                use_power_flow=use_power_flow,
                use_swing=use_swing
            )
            for _ in range(num_layers)
        ])

        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # Store previous layer outputs for swing dynamics
        self.register_buffer('h_prev', None)

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        V: Optional[torch.Tensor] = None,
        theta: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass of PI-GNN.

        Args:
            node_features: Node features [batch, num_nodes, node_input_dim]
            edge_index: Edge connectivity [2, num_edges]
            edge_attr: Edge attributes [num_edges, edge_input_dim]
            V: Voltage magnitudes [batch, num_nodes]
            theta: Voltage angles [batch, num_nodes]

        Returns:
            Node embeddings [batch, num_nodes, output_dim]
        """
        # Embed inputs
        h = self.node_embed(node_features)
        edge_attr = self.edge_embed(edge_attr)

        h_prev = self.h_prev if hasattr(self, 'h_prev') and self.h_prev is not None else None

        # Apply PI-GNN layers
        for layer in self.gnn_layers:
            h_new = layer(h, edge_index, edge_attr, V, theta, h_prev)
            h_prev = h
            h = self.dropout(h_new)

        # Store for next forward pass (swing dynamics)
        if self.training:
            self.h_prev = h.detach()

        # Output projection
        return self.output_proj(h)

    def reset_hidden(self):
        """Reset stored hidden state."""
        self.h_prev = None


class ElectricalDistanceAttention(nn.Module):
    """
    Attention mechanism with electrical distance prior.

    Attention(Q, K, V) = softmax(QK^T/√d + α * A_elec) * V

    where A_elec encodes electrical distances between buses.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        # Query, Key, Value projections
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        # Learnable electrical distance scaling
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.beta = nn.Parameter(torch.tensor(0.1))

        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5

    def compute_electrical_distance(
        self,
        Z_bus: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute electrical distance matrix from bus impedance matrix.

        d_ij = |Z_ii + Z_jj - 2*Z_ij|

        Args:
            Z_bus: Bus impedance matrix [num_buses, num_buses]

        Returns:
            Electrical distance matrix [num_buses, num_buses]
        """
        Z_diag = torch.diag(Z_bus).unsqueeze(1)  # [n, 1]

        # d_ij = |Z_ii + Z_jj - 2*Z_ij|
        d_elec = torch.abs(Z_diag + Z_diag.T - 2 * Z_bus)

        return d_elec

    def forward(
        self,
        x: torch.Tensor,
        Z_bus: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with electrical distance attention.

        Args:
            x: Input features [batch, num_nodes, embed_dim]
            Z_bus: Bus impedance matrix [num_nodes, num_nodes]
            mask: Attention mask [batch, num_nodes, num_nodes]

        Returns:
            Output features [batch, num_nodes, embed_dim]
            Attention weights [batch, num_heads, num_nodes, num_nodes]
        """
        batch_size, num_nodes, _ = x.shape

        # Project to Q, K, V
        Q = self.q_proj(x).view(batch_size, num_nodes, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(x).view(batch_size, num_nodes, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(x).view(batch_size, num_nodes, self.num_heads, self.head_dim).transpose(1, 2)

        # Compute attention scores
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale

        # Add electrical distance bias if available
        if Z_bus is not None:
            d_elec = self.compute_electrical_distance(Z_bus)
            # Closer buses get higher attention (negative distance -> higher score)
            elec_bias = -self.beta * d_elec
            elec_bias = elec_bias.unsqueeze(0).unsqueeze(0)  # [1, 1, n, n]
            attn_scores = attn_scores + self.alpha * elec_bias

        # Apply mask if provided
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))

        # Softmax and dropout
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Apply attention to values
        out = torch.matmul(attn_weights, V)
        out = out.transpose(1, 2).contiguous().view(batch_size, num_nodes, self.embed_dim)
        out = self.out_proj(out)

        return out, attn_weights


class PIGNNEncoder(nn.Module):
    """
    Complete PI-GNN encoder for RL agent observations.

    Combines:
    1. Physics-informed graph convolutions
    2. Electrical distance attention
    3. Global graph pooling for centralized critic
    """

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        hidden_dim: int = 128,
        output_dim: int = 64,
        num_gnn_layers: int = 3,
        num_attention_heads: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()

        # PI-GNN backbone
        self.pi_gnn = PIGNN(
            node_input_dim=node_dim,
            edge_input_dim=edge_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim,
            num_layers=num_gnn_layers,
            dropout=dropout
        )

        # Electrical distance attention
        self.ed_attention = ElectricalDistanceAttention(
            embed_dim=hidden_dim,
            num_heads=num_attention_heads,
            dropout=dropout
        )

        # Node-level output
        self.node_output = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

        # Global pooling for centralized critic
        self.global_pool = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        V: Optional[torch.Tensor] = None,
        theta: Optional[torch.Tensor] = None,
        Z_bus: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Encode power system state using PI-GNN.

        Args:
            node_features: Node features [batch, num_nodes, node_dim]
            edge_index: Edge connectivity [2, num_edges]
            edge_attr: Edge attributes [num_edges, edge_dim]
            V: Voltage magnitudes [batch, num_nodes]
            theta: Voltage angles [batch, num_nodes]
            Z_bus: Bus impedance matrix [num_nodes, num_nodes]

        Returns:
            node_embeddings: Per-node embeddings for actors [batch, num_nodes, output_dim]
            global_embedding: Global embedding for critic [batch, output_dim]
            attention_weights: Attention weights [batch, num_heads, num_nodes, num_nodes]
        """
        # Apply PI-GNN
        h_gnn = self.pi_gnn(node_features, edge_index, edge_attr, V, theta)

        # Apply electrical distance attention
        h_attn, attn_weights = self.ed_attention(h_gnn, Z_bus)

        # Combine GNN and attention features
        h_combined = torch.cat([h_gnn, h_attn], dim=-1)
        node_embeddings = self.node_output(h_combined)

        # Global pooling (mean + max)
        h_mean = h_gnn.mean(dim=1)
        h_max, _ = h_gnn.max(dim=1)
        h_global = h_mean + h_max
        global_embedding = self.global_pool(h_global)

        return node_embeddings, global_embedding, attn_weights


def build_power_system_graph(
    Y_bus: np.ndarray,
    node_data: Dict[str, np.ndarray]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Build graph representation from power system data.

    Args:
        Y_bus: Bus admittance matrix [n_buses, n_buses] (complex)
        node_data: Dictionary containing:
            - 'P_gen': Generator power [n_buses]
            - 'Q_gen': Generator reactive power [n_buses]
            - 'P_load': Load power [n_buses]
            - 'Q_load': Load reactive power [n_buses]
            - 'V': Voltage magnitudes [n_buses]
            - 'theta': Voltage angles [n_buses]
            - 'f': Local frequencies [n_buses]

    Returns:
        node_features: [n_buses, node_dim]
        edge_index: [2, n_edges]
        edge_attr: [n_edges, edge_dim]
    """
    n_buses = Y_bus.shape[0]

    # Build node features
    node_features = np.stack([
        node_data.get('P_gen', np.zeros(n_buses)),
        node_data.get('Q_gen', np.zeros(n_buses)),
        node_data.get('P_load', np.zeros(n_buses)),
        node_data.get('Q_load', np.zeros(n_buses)),
        node_data.get('V', np.ones(n_buses)),
        node_data.get('theta', np.zeros(n_buses)),
        node_data.get('f', np.ones(n_buses) * 50.0)
    ], axis=1)

    # Build edge list from Y_bus (non-zero off-diagonal elements)
    src_list, dst_list = [], []
    edge_attrs = []

    for i in range(n_buses):
        for j in range(n_buses):
            if i != j and np.abs(Y_bus[i, j]) > 1e-6:
                src_list.append(i)
                dst_list.append(j)

                Y_ij = Y_bus[i, j]
                edge_attrs.append([
                    np.abs(Y_ij),           # Admittance magnitude
                    np.angle(Y_ij),         # Admittance angle
                    np.real(Y_ij),          # Conductance
                    np.imag(Y_ij)           # Susceptance
                ])

    edge_index = np.array([src_list, dst_list])
    edge_attr = np.array(edge_attrs) if edge_attrs else np.zeros((0, 4))

    return (
        torch.FloatTensor(node_features),
        torch.LongTensor(edge_index),
        torch.FloatTensor(edge_attr)
    )
