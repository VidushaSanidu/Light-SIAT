"""
Personalized SIAT: Social Interaction-Aware Transformer model with client-specific personalization layer.

This model extends the standard SIAT with a personalization layer that allows each client
to adapt the global model to their local data distribution while keeping the shared backbone frozen.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .gcn import GCNLayer


class PersonalizationLayer(nn.Module):
    """
    Personalization Layer for federated learning.
    
    This layer is NOT shared with the server and allows each client to adapt
    the global model outputs to their local data distribution.
    """
    
    def __init__(self, embed_size: int, pred_len: int, hidden_dim: int = None):
        """
        Initialize personalization layer.
        
        Args:
            embed_size: Embedding dimension from the shared backbone
            pred_len: Prediction length
            hidden_dim: Hidden dimension for the personalization layer
        """
        super().__init__()
        
        if hidden_dim is None:
            hidden_dim = embed_size
        
        self.embed_size = embed_size
        self.pred_len = pred_len
        self.hidden_dim = hidden_dim
        
        # Personalization network: adapts shared features to local distribution
        self.personalization_net = nn.Sequential(
            nn.Linear(embed_size, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, pred_len * 2)  # Final prediction
        )
        
        # Initialize weights
        self._reset_parameters()
    
    def _reset_parameters(self):
        """Initialize personalization network parameters."""
        for p in self.personalization_net.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, shared_features: torch.Tensor) -> torch.Tensor:
        """
        Apply personalization to shared features.
        
        Args:
            shared_features: Features from shared backbone (B, embed_size)
            
        Returns:
            Personalized predictions (B, pred_len, 2)
        """
        pred = self.personalization_net(shared_features)  # (B, pred_len*2)
        pred = pred.view(pred.size(0), self.pred_len, 2)  # (B, pred_len, 2)
        return pred


class SIATPersonalized(nn.Module):
    """
    Architecture:
    1. Shared Backbone (global model weights):
       - Agent embedding
       - Transformer encoder
       - GCN for social interactions
       - Feature fusion
       - Transformer decoder
    
    2. Personalization Layer (local to each client, NOT shared):
       - Adapts decoded features to client's local data distribution
       - Only trained on client data
       - Parameters not sent to server during aggregation
    """

    def __init__(self,
                 obs_len: int = 8,
                 pred_len: int = 12,
                 in_size: int = 2,
                 embed_size: int = 64,
                 enc_layers: int = 1,
                 dec_layers: int = 1,
                 nhead: int = 4,
                 gcn_hidden: int = 64,
                 gcn_layers: int = 1,
                 dropout: float = 0.1,
                 personalization_hidden: int = None):
        """
        Initialize Personalized SIAT model.
        
        Args:
            obs_len: Number of observed timesteps
            pred_len: Number of predicted timesteps
            in_size: Input feature dimension (typically 2 for x,y coordinates)
            embed_size: Embedding dimension
            enc_layers: Number of transformer encoder layers
            dec_layers: Number of transformer decoder layers
            nhead: Number of attention heads
            gcn_hidden: Hidden dimension for GCN layers
            gcn_layers: Number of GCN layers
            dropout: Dropout rate
            personalization_hidden: Hidden dimension for personalization layer
        """
        super().__init__()
        self.obs_len = obs_len
        self.pred_len = pred_len
        self.in_size = in_size
        self.embed_size = embed_size

        # ==================== SHARED BACKBONE ====================
        # These parameters are shared with server and updated during aggregation
        
        # Embedding: flatten (obs+pred) segment per mode as in paper
        seq_len = obs_len + pred_len
        self.flatten_dim = seq_len * in_size
        self.embedding = nn.Linear(self.flatten_dim, embed_size)

        # Positional encoding for Transformer (use learnable or standard PE)
        self.pos_enc = nn.Parameter(torch.randn(1, embed_size))

        # Transformer Encoder (applied per pedestrian embedding)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_size, 
            nhead=nhead, 
            dim_feedforward=embed_size * 2,
            dropout=dropout, 
            activation='relu'
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=enc_layers)

        # GCN to process social graph
        gcn_modules = []
        gcn_in = embed_size
        for _ in range(gcn_layers):
            gcn_modules.append(GCNLayer(gcn_in, gcn_hidden))
            gcn_in = gcn_hidden
        self.gcn = nn.ModuleList(gcn_modules)

        # Feature fusion projection
        self.fuse_trans = nn.Linear(embed_size, embed_size)
        self.fuse_gcn = nn.Linear(gcn_hidden, embed_size)
        # Learnable scalar weights
        self.lambda1 = nn.Parameter(torch.tensor(0.5))
        self.lambda2 = nn.Parameter(torch.tensor(0.5))

        # Transformer Decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_size, 
            nhead=nhead, 
            dim_feedforward=embed_size * 2,
            dropout=dropout, 
            activation='relu'
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=dec_layers)

        # ==================== PERSONALIZATION LAYER ====================
        # These parameters are LOCAL to each client and NOT shared with server
        # They allow adaptation to local data distribution
        
        if personalization_hidden is None:
            personalization_hidden = embed_size
        
        self.personalization = PersonalizationLayer(
            embed_size=embed_size,
            pred_len=pred_len,
            hidden_dim=personalization_hidden
        )
        
        # Optional: Standard regression head (can be used for shared predictions)
        self.reg_head = nn.Linear(embed_size, pred_len * 2)

        # Initialize shared backbone parameters
        self._reset_parameters()

    def _reset_parameters(self):
        """Initialize model parameters using Xavier uniform initialization."""
        for name, p in self.named_parameters():
            # Skip personalization layer parameters
            if 'personalization' not in name:
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)

    def compute_adjacency(self, positions: torch.Tensor, sigma: float = 1.5, eps: float = 1e-6) -> torch.Tensor:
        """
        Compute normalized adjacency matrix using Gaussian kernel.
        
        Args:
            positions: Agent positions of shape (B, N, 2)
            sigma: Standard deviation for Gaussian kernel
            eps: Small epsilon for numerical stability
            
        Returns:
            Normalized adjacency matrix of shape (B, N, N)
        """
        B, N, _ = positions.shape
        # Pairwise distances
        pos_expand1 = positions.unsqueeze(2)  # (B, N, 1, 2)
        pos_expand2 = positions.unsqueeze(1)  # (B, 1, N, 2)
        diff = pos_expand1 - pos_expand2
        dist2 = (diff ** 2).sum(-1)  # (B, N, N)
        A = torch.exp(-dist2 / (sigma ** 2 + eps))
        # Degree & normalization
        deg = A.sum(-1)  # (B, N)
        # D^{-1/2} A D^{-1/2}
        deg_inv_sqrt = (deg + eps).pow(-0.5)
        D_inv_sqrt = deg_inv_sqrt.unsqueeze(-1) * deg_inv_sqrt.unsqueeze(-2)
        A_norm = A * D_inv_sqrt
        return A_norm

    def forward_shared_backbone(self, obs: torch.Tensor, full_window: torch.Tensor, 
                               agent_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Forward pass through the shared backbone (global model).
        Returns the decoder features before personalization.
        
        Args:
            obs: Target pedestrian observation of shape (B, obs_len, 2)
            full_window: All agents positions in window of shape (B, N_agents, obs_len+pred_len, 2)
            agent_mask: Boolean mask indicating valid agents of shape (B, N_agents)

        Returns:
            Decoder features of shape (pred_len, B, E) - features BEFORE final prediction layer
        """
        B = obs.size(0)
        device = obs.device

        # Prepare per-agent embeddings
        N = full_window.size(1)
        seq_len = full_window.size(2)

        # Flatten each agent's full window
        agent_flat = full_window.view(B, N, -1)  # (B, N, seq_len*2)
        agent_emb = self.embedding(agent_flat)  # (B, N, embed)

        # Apply agent mask if provided
        if agent_mask is not None:
            agent_emb = agent_emb * agent_mask.unsqueeze(-1).float()

        # Transformer encoder
        agent_emb_t = agent_emb.permute(1, 0, 2)  # (N, B, E)
        
        if agent_mask is not None:
            src_key_padding_mask = ~agent_mask  # (B, N)
        else:
            src_key_padding_mask = None
            
        trans_enc_out = self.transformer_encoder(
            agent_emb_t, 
            src_key_padding_mask=src_key_padding_mask
        )  # (N, B, E)
        trans_enc_out = trans_enc_out.permute(1, 0, 2)  # (B, N, E)

        # GCN
        last_pos = full_window[:, :, self.obs_len - 1, :]  # (B, N, 2)
        A_norm = self.compute_adjacency(last_pos)  # (B, N, N)
        
        if agent_mask is not None:
            mask_matrix = agent_mask.unsqueeze(-1) & agent_mask.unsqueeze(-2)  # (B, N, N)
            A_norm = A_norm * mask_matrix.float()

        H = agent_emb  # (B, N, E)
        for layer in self.gcn:
            H = layer(H, A_norm)  # (B, N, gcn_hidden)

        # Feature fusion
        H_trans_proj = self.fuse_trans(trans_enc_out)  # (B, N, embed)
        H_gcn_proj = self.fuse_gcn(H)  # (B, N, embed)
        H_fused = self.lambda1 * H_trans_proj + self.lambda2 * H_gcn_proj  # (B, N, embed)

        # Extract target pedestrian's fused features
        target_feat = H_fused[:, 0, :].unsqueeze(0)  # (1, B, E)

        # Decoder queries
        query = target_feat.repeat(self.pred_len, 1, 1)  # (pred_len, B, E)

        # Decoder
        memory = H_fused.permute(1, 0, 2)  # (N, B, E)
        
        if agent_mask is not None:
            memory_key_padding_mask = ~agent_mask  # (B, N)
        else:
            memory_key_padding_mask = None

        dec_out = self.transformer_decoder(
            tgt=query, 
            memory=memory,
            memory_key_padding_mask=memory_key_padding_mask
        )  # (pred_len, B, E)
        
        return dec_out

    def forward(self, obs: torch.Tensor, full_window: torch.Tensor, 
                agent_mask: torch.Tensor = None, use_personalization: bool = True) -> torch.Tensor:
        """
        Forward pass of Personalized SIAT model.
        
        Args:
            obs: Target pedestrian observation of shape (B, obs_len, 2)
            full_window: All agents positions in window of shape (B, N_agents, obs_len+pred_len, 2)
            agent_mask: Boolean mask indicating valid agents of shape (B, N_agents)
            use_personalization: Whether to use personalization layer (True for training on client data,
                                False for evaluation on server without personalization layer)

        Returns:
            Predicted future trajectory for the target of shape (B, pred_len, 2)
        """
        dec_out = self.forward_shared_backbone(obs, full_window, agent_mask)
        
        if use_personalization:
            # FIXED: Preserve temporal structure instead of collapsing to mean
            # dec_out shape: (pred_len, B, embed_size)
            dec_out_t = dec_out.permute(1, 0, 2)  # (B, pred_len, embed_size)
            B, T, E = dec_out_t.shape
            
            # Reshape to process all timesteps at once
            dec_out_flat = dec_out_t.reshape(B * T, E)  # (B*pred_len, embed_size)
            pred_flat = self.personalization(dec_out_flat)  # (B*pred_len, pred_len, 2)
            
            # Reshape back and average across timestep dimension
            # This allows each timestep to influence the final prediction
            pred = pred_flat.reshape(B, T, self.pred_len, 2).mean(dim=1)  # (B, pred_len, 2)
        else:
            # Use shared regression head (without personalization)
            dec_out_mean = dec_out.permute(1, 0, 2).mean(dim=1)  # (B, E)
            reg = self.reg_head(dec_out_mean)  # (B, pred_len*2)
            pred = reg.view(obs.size(0), self.pred_len, 2)
        
        return pred

    def get_shared_parameters(self):
        """
        Get shared backbone parameters (excluding personalization layer).
        Used for federated aggregation on the server.
        
        Returns:
            OrderedDict of shared parameters
        """
        shared_params = {}
        for name, param in self.named_parameters():
            if 'personalization' not in name:
                shared_params[name] = param
        return shared_params
    
    def get_personalization_parameters(self):
        """
        Get personalization layer parameters (local to each client).
        These should NOT be sent to server.
        
        Returns:
            OrderedDict of personalization parameters
        """
        personal_params = {}
        for name, param in self.named_parameters():
            if 'personalization' in name:
                personal_params[name] = param
        return personal_params
    
    def freeze_shared_backbone(self):
        """Freeze all shared backbone parameters. Useful for fine-tuning personalization layer only."""
        for name, param in self.named_parameters():
            if 'personalization' not in name:
                param.requires_grad = False
    
    def unfreeze_shared_backbone(self):
        """Unfreeze all shared backbone parameters."""
        for name, param in self.named_parameters():
            if 'personalization' not in name:
                param.requires_grad = True
    
    def freeze_personalization(self):
        """Freeze personalization layer parameters."""
        for name, param in self.named_parameters():
            if 'personalization' in name:
                param.requires_grad = False
    
    def unfreeze_personalization(self):
        """Unfreeze personalization layer parameters."""
        for name, param in self.named_parameters():
            if 'personalization' in name:
                param.requires_grad = True
