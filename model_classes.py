"""
model.py
=============
Definición de los modelos de recomendación usados para las 
distintas pruebas.
"""

import math
import os 
import time
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


class GroupAggregationSR(nn.Module):
    def __init__(self, n_users: int, n_items:int, emb_dim: int=64, agg: str = 'attention', dropout = 0.1):
        super().__init__()
        assert agg in ('mean', 'max', 'min', 'attention'), f"agg debe ser uno de 'mean', 'max', 'min' o 'attention', no {agg}"
        self.agg = agg
        self.user_emb = nn.Embedding(n_users, emb_dim, padding_idx=0) # E_u \in R^(n_users × 64)
        # con el padding_idx=0, el índice 0 se reserva para "sin usuario" en grupos más pequeños que M_max, y no se actualizará durante el entrenamiento
        self.item_emb = nn.Embedding(n_items, emb_dim) # E_i \in R^(n_items × 64)
        self.dropout = nn.Dropout(dropout)
        
        if agg == 'attention':
            self.attn_layer = nn.Sequential(
                nn.Linear(2*emb_dim, emb_dim),
                nn.ReLU(),
                nn.Linear(emb_dim, 1)
            )


        self._init_weights()
        
    def _init_weights(self):
        nn.init.xavier_uniform_(self.user_emb.weight)
        nn.init.xavier_uniform_(self.item_emb.weight)
        if self.agg == 'attention':
            for layer in self.attn_layer:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)
                    
    def group_rep(self, members: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        members: (B, M_max) con índices de usuarios (0 para padding)
        mask: (B, M_max) con 1 para miembros reales y 0 para padding
        """
        mem_emb = self.dropout(self.user_emb(members)) # (B, M_max, emb_dim)
        
        if self.agg == 'mean':
            mask_f = mask.unsqueeze(-1).float() # (B, M_max, 1)
            group_emb = (mem_emb * mask_f).sum(dim=1) / mask_f.sum(1).clamp(min=1) # (B, emb_dim)
        
        elif self.agg == 'max':
            masked_embs = mem_emb.masked_fill(mask.unsqueeze(-1) == 0, float('-inf')) # (B, M_max, emb_dim)
            group_emb = masked_embs.max(dim=1).values # (B, emb_dim)
        
        elif self.agg == 'min':
            masked_embs = mem_emb.masked_fill(mask.unsqueeze(-1) == 0, float('inf')) # (B, M_max, emb_dim)
            group_emb = masked_embs.min(dim=1).values # (B, emb_dim)
        
        elif self.agg == 'attention':
            # group_query: (d,) -> (B, M, d)
            B, M, d   = mem_emb.shape
            mask_f = mask.unsqueeze(-1).float()
            
            # El 'query' es el contexto real del grupo (la media de sus miembros)
            group_context = (mem_emb * mask_f).sum(dim=1) / mask_f.sum(1).clamp(min=1) # (B, d)
            # Expandimos este contexto a todos los miembros
            query_exp = group_context.unsqueeze(1).expand(B, M, d) # (B, M, d)
            
            # Calculamos la atención basada en cómo cada miembro se relaciona con su grupo
            attn_in     = torch.cat([mem_emb, query_exp], dim=-1)  # (B, M_max, 2*emb_dim)
            attn_scores = self.attn_layer(attn_in).squeeze(-1)     # (B, M_max)
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf')) # (B, M_max)
            attn_weights = F.softmax(attn_scores, dim=1) # (B, M_max)
            group_emb = (attn_weights.unsqueeze(-1) * mem_emb).sum(1) # (B, emb_dim)
        
        return group_emb
    
    def forward_user(self, user_ids: torch.Tensor, pos_items: torch.Tensor, neg_items: torch. Tensor) -> tuple:
        """
        user_ids: (B,)
        pos_items: (B,)
        neg_items: (B, N_neg)
        """
        u_emb = self.dropout(self.user_emb(user_ids)) # (B, emb_dim)
        pos_emb = self.item_emb(pos_items) # (B, emb_dim)
        neg_emb = self.item_emb(neg_items) # (B, N_neg, emb_dim)
        
        pos_scores = (u_emb * pos_emb).sum(dim=-1) # (B,)
        # neg_scores = torch.bmm(neg_emb, u_emb.unsqueeze(-1)).squeeze(-1) # (B, N_neg)
        neg_scores  = (u_emb*neg_emb).sum(-1) # (B, )
        
        return pos_scores, neg_scores  
    
    def forward_group(self, members: torch.Tensor, mask: torch.Tensor, pos_items: torch.Tensor, neg_items: torch.Tensor) -> tuple:
        """
        members: (B, M_max) con índices de usuarios (0 para padding)
        mask: (B, M_max) con 1 para miembros reales y 0 para padding
        pos_items: (B,)
        neg_items: (B, N_neg)
        """
        pos_emb = self.item_emb(pos_items) # (B, emb_dim)
        neg_emb = self.item_emb(neg_items) # (B, N_neg, emb_dim)
        
        group_emb = self.group_rep(members, mask) # (B, emb_dim)
        
        pos_scores = (group_emb * pos_emb).sum(dim=-1) # (B,)
        # neg_scores = torch.bmm(neg_emb, group_emb.unsqueeze(-1)).squeeze(-1) # (B, N_neg)
        neg_scores  = (group_emb*neg_emb).sum(-1) # (B, )
        
        return pos_scores, neg_scores
    
    @torch.no_grad()
    def score_user(self, user_ids: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        """
        user_ids: (B,)
        item_ids: (B, N_items)
        """
        u_emb = self.user_emb(user_ids) # (B, emb_dim)
        i_emb = self.item_emb(item_ids) # (B, N_items, emb_dim)
        
        scores = torch.bmm(i_emb, u_emb.unsqueeze(-1)).squeeze(-1) # (B, N_items)
        # scores = (u_emb*i_emb).sum(-1) # (B, N_items) # el producto escalar
        return scores
    
    @torch.no_grad()
    def score_group(self, members: torch.Tensor, mask: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        """
        members: (B, M_max) con índices de usuarios (0 para padding)
        mask: (B, M_max) con 1 para miembros reales y 0 para padding
        item_ids: (B, N_items)
        """
        group_emb = self.group_rep(members, mask) # (B, emb_dim)
        
        i_emb = self.item_emb(item_ids) # (B, N_items, emb_dim)
        scores = torch.bmm(i_emb, group_emb.unsqueeze(-1)).squeeze(-1) # (B, N_items)
        # scores = (group_emb.unsqueeze(1) * i_emb).sum(-1) # (B, N_items) # el producto escalar
        return scores


class GroupAggregationSR_plus(nn.Module):
    def __init__(self, n_users: int, n_items:int, emb_dim: int=64, agg: str = 'attention', dropout = 0.1):
        super().__init__()
        assert agg in ('mean', 'max', 'min', 'attention'), f"agg debe ser uno de 'mean', 'max', 'min' o 'attention', no {agg}"
        self.agg = agg
        self.user_emb = nn.Embedding(n_users, emb_dim, padding_idx=0) # E_u \in R^(n_users × 64)
        # con el padding_idx=0, el índice 0 se reserva para "sin usuario" en grupos más pequeños que M_max, y no se actualizará durante el entrenamiento
        self.item_emb = nn.Embedding(n_items, emb_dim) # E_i \in R^(n_items × 64)
        self.dropout = nn.Dropout(dropout)
        
        if agg == 'attention':
            self.attn_layer = nn.Sequential(
                nn.Linear(2*emb_dim, emb_dim),
                nn.ReLU(),
                nn.Linear(emb_dim, 1)
            )
        
        self.group_mlp = nn.Sequential(
            nn.Linear(emb_dim, emb_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim * 2, emb_dim)
        )
        
        self._init_weights()
        
    def _init_weights(self):
        nn.init.xavier_uniform_(self.user_emb.weight)
        nn.init.xavier_uniform_(self.item_emb.weight)
        if self.agg == 'attention':
            for layer in self.attn_layer:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)
        for layer in self.group_mlp:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)
                    
    def group_rep(self, members: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        members: (B, M_max) con índices de usuarios (0 para padding)
        mask: (B, M_max) con 1 para miembros reales y 0 para padding
        item_emb: (B, emb_dim) representación del ítem a recomendar
        """
        mem_emb = self.dropout(self.user_emb(members)) # (B, M_max, emb_dim)
        
        if self.agg == 'mean':
            mask_f = mask.unsqueeze(-1).float() # (B, M_max, 1)
            group_emb = (mem_emb * mask_f).sum(dim=1) / mask_f.sum(1).clamp(min=1) # (B, emb_dim)
        
        elif self.agg == 'max':
            masked_embs = mem_emb.masked_fill(mask.unsqueeze(-1) == 0, float('-inf')) # (B, M_max, emb_dim)
            group_emb = masked_embs.max(dim=1).values # (B, emb_dim)
        
        elif self.agg == 'min':
            masked_embs = mem_emb.masked_fill(mask.unsqueeze(-1) == 0, float('inf')) # (B, M_max, emb_dim)
            group_emb = masked_embs.min(dim=1).values # (B, emb_dim)
        
        elif self.agg == 'attention':
            B, M, d   = mem_emb.shape
            mask_f = mask.unsqueeze(-1).float()
            
            # El 'query' es el contexto real del grupo (la media de sus miembros)
            group_context = (mem_emb * mask_f).sum(dim=1) / mask_f.sum(1).clamp(min=1) # (B, d)
            # Expandimos este contexto a todos los miembros
            query_exp = group_context.unsqueeze(1).expand(B, M, d) # (B, M, d)
            
            attn_in = torch.cat([mem_emb, query_exp], dim=-1) # (B, M_max, 2*emb_dim)
            attn_scores = self.attn_layer(attn_in).squeeze(-1) # (B, M_max)
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf')) # (B, M_max)
            attn_weights = F.softmax(attn_scores, dim=1) # (B, M_max)
            group_emb = (attn_weights.unsqueeze(-1) * mem_emb).sum(1) # (B, emb_dim)
            
        group_emb = self.group_mlp(group_emb) # (B, emb_dim)
        
        return group_emb
    
    def forward_user(self, user_ids: torch.Tensor, pos_items: torch.Tensor, neg_items: torch. Tensor) -> tuple:
        """
        user_ids: (B,)
        pos_items: (B,)
        neg_items: (B, N_neg)
        """
        u_emb = self.dropout(self.user_emb(user_ids)) # (B, emb_dim)
        pos_emb = self.item_emb(pos_items) # (B, emb_dim)
        neg_emb = self.item_emb(neg_items) # (B, N_neg, emb_dim)
        
        pos_scores = (u_emb * pos_emb).sum(dim=-1) # (B,)
        # neg_scores = torch.bmm(neg_emb, u_emb.unsqueeze(-1)).squeeze(-1) # (B, N_neg)
        neg_scores  = (u_emb*neg_emb).sum(-1) # (B, N_neg)
        
        return pos_scores, neg_scores  
    
    def forward_group(self, members: torch.Tensor, mask: torch.Tensor, pos_items: torch.Tensor, neg_items: torch.Tensor) -> tuple:
        """
        members: (B, M_max) con índices de usuarios (0 para padding)
        mask: (B, M_max) con 1 para miembros reales y 0 para padding
        pos_items: (B,)
        neg_items: (B, N_neg)
        """
        pos_emb = self.item_emb(pos_items) # (B, emb_dim)
        neg_emb = self.item_emb(neg_items) # (B, N_neg, emb_dim)
        
        group_emb = self.group_rep(members, mask) # (B, emb_dim)
        
        pos_scores = (group_emb * pos_emb).sum(dim=-1) # (B,)
        # neg_scores = torch.bmm(neg_emb, group_emb.unsqueeze(-1)).squeeze(-1) # (B, N_neg)
        neg_scores  = (group_emb*neg_emb).sum(-1) # (B, N_neg)
        
        return pos_scores, neg_scores
    
    @torch.no_grad()
    def score_user(self, user_ids: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        """
        user_ids: (B,)
        item_ids: (B, N_items)
        """
        u_emb = self.user_emb(user_ids) # (B, emb_dim)
        i_emb = self.item_emb(item_ids) # (B, N_items, emb_dim)
        
        scores = torch.bmm(i_emb, u_emb.unsqueeze(-1)).squeeze(-1) # (B, N_items)
        # scores = (u_emb*i_emb).sum(-1) # (B, N_items) # el producto escalar
        return scores
    
    @torch.no_grad()
    def score_group(self, members: torch.Tensor, mask: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        """
        members: (B, M_max) con índices de usuarios (0 para padding)
        mask: (B, M_max) con 1 para miembros reales y 0 para padding
        item_ids: (B, N_items)
        """
        group_emb = self.group_rep(members, mask) # (B, emb_dim)
        
        i_emb = self.item_emb(item_ids) # (B, N_items, emb_dim)
        scores = torch.bmm(i_emb, group_emb.unsqueeze(-1)).squeeze(-1) # (B, N_items)
        # scores = (group_emb.unsqueeze(1) * i_emb).sum(-1) # (B, N_items) # el producto escalar
        return scores
  
    
class GroupMLPSR(nn.Module):
    def __init__(self, n_users: int, n_items:int, emb_dim: int=64, dropout = 0.1):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, emb_dim, padding_idx=0) # E_u \in R^(n_users × 64)
        # con el padding_idx=0, el índice 0 se reserva para "sin usuario" en grupos más pequeños que M_max, y no se actualizará durante el entrenamiento
        self.item_emb = nn.Embedding(n_items, emb_dim) # E_i \in R^(n_items × 64)
        self.dropout = nn.Dropout(dropout)
        
        self.rho = nn.Sequential( # Transforma cada mienbro del grupo antes de agregarlos
            nn.Linear(emb_dim, emb_dim),
            nn.GELU(),
            nn.Linear(emb_dim, emb_dim)
        )
        
        self.phi = nn.Sequential( # Transforma la representación agregada del grupo
            nn.Linear(emb_dim, emb_dim),
            nn.GELU(),
            nn.Linear(emb_dim, emb_dim)
        )
                
        self._init_weights()
        
    def _init_weights(self):
        nn.init.xavier_uniform_(self.user_emb.weight)
        nn.init.xavier_uniform_(self.item_emb.weight)
        for layer in self.rho:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)
        for layer in self.phi:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)
                    
    def group_rep(self, members: torch.Tensor, mask: torch.Tensor, item_emb: torch.Tensor = None) -> torch.Tensor:
        """
        members: (B, M_max) con índices de usuarios (0 para padding)
        mask: (B, M_max) con 1 para miembros reales y 0 para padding
        item_emb: (B, emb_dim) representación del ítem a recomendar
        """
        mem_emb = self.dropout(self.user_emb(members)) # (B, M_max, emb_dim)
        transformed = self.rho(mem_emb) # (B, M_max, emb_dim)
        mask_f = mask.unsqueeze(-1).float() # (B, M_max, 1)
        transformed_masked = transformed * mask_f # (B, M_max, emb_dim)
        pooled = transformed_masked.sum(dim=1) / mask_f.sum(1).clamp(min=1) # (B, emb_dim)
        group_emb = self.phi(pooled) # (B, emb_dim)

        return group_emb
    
    def forward_user(self, user_ids: torch.Tensor, pos_items: torch.Tensor, neg_items: torch. Tensor) -> tuple:
        """
        user_ids: (B,)
        pos_items: (B,)
        neg_items: (B, N_neg)
        """
        u_emb = self.dropout(self.user_emb(user_ids)) # (B, emb_dim)
        pos_emb = self.item_emb(pos_items) # (B, emb_dim)
        neg_emb = self.item_emb(neg_items) # (B, N_neg, emb_dim)
        
        pos_scores = (u_emb * pos_emb).sum(dim=-1) # (B,)
        # neg_scores = torch.bmm(neg_emb, u_emb.unsqueeze(-1)).squeeze(-1) # (B, N_neg)
        neg_scores  = (u_emb*neg_emb).sum(-1) # (B, N_neg)
        
        return pos_scores, neg_scores  
    
    def forward_group(self, members: torch.Tensor, mask: torch.Tensor, pos_items: torch.Tensor, neg_items: torch.Tensor) -> tuple:
        """
        members: (B, M_max) con índices de usuarios (0 para padding)
        mask: (B, M_max) con 1 para miembros reales y 0 para padding
        pos_items: (B,)
        neg_items: (B, N_neg)
        """
        pos_emb = self.item_emb(pos_items) # (B, emb_dim)
        neg_emb = self.item_emb(neg_items) # (B, N_neg, emb_dim)
        
        group_emb = self.group_rep(members, mask, pos_emb) # (B, emb_dim)
        
        pos_scores = (group_emb * pos_emb).sum(dim=-1) # (B,)
        # neg_scores = torch.bmm(neg_emb, group_emb.unsqueeze(-1)).squeeze(-1) # (B, N_neg)
        neg_scores  = (group_emb*neg_emb).sum(-1) # (B, N_neg)
        
        return pos_scores, neg_scores
    
    @torch.no_grad()
    def score_user(self, user_ids: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        """
        user_ids: (B,)
        item_ids: (B, N_items)
        """
        u_emb = self.user_emb(user_ids) # (B, emb_dim)
        i_emb = self.item_emb(item_ids) # (B, N_items, emb_dim)
        
        scores = torch.bmm(i_emb, u_emb.unsqueeze(-1)).squeeze(-1) # (B, N_items)
        # scores = (u_emb*i_emb).sum(-1) # (B, N_items) # el producto escalar
        return scores
    
    @torch.no_grad()
    def score_group(self, members: torch.Tensor, mask: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        """
        members: (B, M_max) con índices de usuarios (0 para padding)
        mask: (B, M_max) con 1 para miembros reales y 0 para padding
        item_ids: (B, N_items)
        """
        ctx_item = self.item_emb(item_ids[:, 0]) # para asegurar que el item de la atención sea el primero de cada lista (el positivo)
        group_emb = self.group_rep(members, mask, ctx_item) # (B, emb_dim)
        
        i_emb = self.item_emb(item_ids) # (B, N_items, emb_dim)
        scores = torch.bmm(i_emb, group_emb.unsqueeze(-1)).squeeze(-1) # (B, N_items)
        # scores = (group_emb.unsqueeze(1) * i_emb).sum(-1) # (B, N_items) # el producto escalar
        return scores
   
    
class GroupMLPSR_plus(nn.Module):
    def __init__(self, n_users: int, n_items:int, emb_dim: int=64, dropout = 0.1):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, emb_dim, padding_idx=0) # E_u \in R^(n_users × 64)
        # con el padding_idx=0, el índice 0 se reserva para "sin usuario" en grupos más pequeños que M_max, y no se actualizará durante el entrenamiento
        self.item_emb = nn.Embedding(n_items, emb_dim) # E_i \in R^(n_items × 64)
        self.dropout = nn.Dropout(dropout)
        
        # Consulta de grupo aprendida - reemplaza al ítem en rho
        self.group_query = nn.Parameter(torch.empty(emb_dim))
        
        self.rho = nn.Sequential( # Transforma cada mienbro del grupo antes de agregarlos
            nn.Linear(emb_dim * 2, emb_dim), # Reecibe mienbro + item
            nn.GELU(),
            nn.Linear(emb_dim, emb_dim)
        )
        
        self.attn_scorer = nn.Linear(emb_dim, 1 , bias=False) # Para calcular la atención sobre cada miembro transformado, peso escalar.
        
        self.phi = nn.Sequential( # Transforma la representación agregada del grupo
            nn.Linear(emb_dim, emb_dim),
            nn.GELU(),
            nn.Linear(emb_dim, emb_dim)
        )
                
        self._init_weights()
        
    def _init_weights(self):
        nn.init.xavier_uniform_(self.user_emb.weight)
        nn.init.xavier_uniform_(self.item_emb.weight)
        nn.init.xavier_uniform_(self.group_query.unsqueeze(0))
        nn.init.xavier_uniform_(self.attn_scorer.weight)
        for mlp in [self.rho, self.phi]:
            for layer in mlp:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)
                    
    def group_rep(self, members: torch.Tensor, mask: torch.Tensor, item_emb: torch.Tensor = None) -> torch.Tensor:
        """
        members: (B, M_max) con índices de usuarios (0 para padding)
        mask: (B, M_max) con 1 para miembros reales y 0 para padding
        item_emb: (B, emb_dim) representación del ítem a recomendar
        """
        mem_emb = self.dropout(self.user_emb(members)) # (B, M_max, emb_dim)
        B, M, d  = mem_emb.shape
        
        # group_query como contexto fijo en lugar del ítem candidato
        query_exp   = self.group_query.unsqueeze(0).unsqueeze(0).expand(B, M, d)
        transformed = self.rho(torch.cat([mem_emb, query_exp], dim=-1)) # (B, M_max, emb_dim)
        
        scores = self.attn_scorer(transformed).squeeze(-1) # (B, M_max)
        scores = scores.masked_fill(mask == 0, float('-inf')) # (B, M_max)
        attn_weights = F.softmax(scores, dim=1) # (B, M_max) # para que sumen 1
        
        pooled = (attn_weights.unsqueeze(-1) * transformed).sum(dim=1) # (B, emb_dim)
        group_emb = self.phi(pooled) # (B, emb_dim)

        return group_emb
    
    def forward_user(self, user_ids: torch.Tensor, pos_items: torch.Tensor, neg_items: torch. Tensor) -> tuple:
        """
        user_ids: (B,)
        pos_items: (B,)
        neg_items: (B, N_neg)
        """
        u_emb = self.dropout(self.user_emb(user_ids)) # (B, emb_dim)
        pos_emb = self.item_emb(pos_items) # (B, emb_dim)
        neg_emb = self.item_emb(neg_items) # (B, N_neg, emb_dim)
        
        pos_scores = (u_emb * pos_emb).sum(dim=-1) # (B,)
        # neg_scores = torch.bmm(neg_emb, u_emb.unsqueeze(-1)).squeeze(-1) # (B, N_neg)
        neg_scores  = (u_emb*neg_emb).sum(-1) # (B, N_neg)
        
        return pos_scores, neg_scores  
    
    def forward_group(self, members: torch.Tensor, mask: torch.Tensor, pos_items: torch.Tensor, neg_items: torch.Tensor) -> tuple:
        """
        members: (B, M_max) con índices de usuarios (0 para padding)
        mask: (B, M_max) con 1 para miembros reales y 0 para padding
        pos_items: (B,)
        neg_items: (B, N_neg)
        """
        pos_emb = self.item_emb(pos_items) # (B, emb_dim)
        neg_emb = self.item_emb(neg_items) # (B, N_neg, emb_dim)
        
        group_emb = self.group_rep(members, mask) # (B, emb_dim)
        
        pos_scores = (group_emb * pos_emb).sum(dim=-1) # (B,)
        # neg_scores = torch.bmm(neg_emb, group_emb.unsqueeze(-1)).squeeze(-1) # (B, N_neg)
        neg_scores  = (group_emb*neg_emb).sum(-1) # (B, N_neg)
        
        return pos_scores, neg_scores
    
    @torch.no_grad()
    def score_user(self, user_ids: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        """
        user_ids: (B,)
        item_ids: (B, N_items)
        """
        u_emb = self.user_emb(user_ids) # (B, emb_dim)
        i_emb = self.item_emb(item_ids) # (B, N_items, emb_dim)
        
        scores = torch.bmm(i_emb, u_emb.unsqueeze(-1)).squeeze(-1) # (B, N_items)
        # scores = (u_emb*i_emb).sum(-1) # (B, N_items) # el producto escalar
        return scores
    
    @torch.no_grad()
    def score_group(self, members: torch.Tensor, mask: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        """
        members: (B, M_max) con índices de usuarios (0 para padding)
        mask: (B, M_max) con 1 para miembros reales y 0 para padding
        item_ids: (B, N_items)
        """
        group_emb = self.group_rep(members, mask) # (B, emb_dim)
        
        i_emb = self.item_emb(item_ids) # (B, N_items, emb_dim)
        scores = torch.bmm(i_emb, group_emb.unsqueeze(-1)).squeeze(-1) # (B, N_items)
        # scores = (group_emb.unsqueeze(1) * i_emb).sum(-1) # (B, N_items) # el producto escalar
        return scores


class GroupMLPSR_ItemAware(nn.Module):
    """
    DeepSets item-aware para recomendación de grupos.

    Arquitectura
    ------------
    Para cada ítem candidato k, calculamos una representación del grupo g_k condicionada a k.

    La clave es que g_k se recalcula para cada ítem candidato k,
    de modo que los pesos de atención sobre los miembros dependen del ítem
    que se está evaluando. Todos los candidatos reciben el mismo tratamiento.
    """

    def __init__(
        self,
        n_users:  int,
        n_items:  int,
        emb_dim:  int   = 64,
        dropout:  float = 0.1,
    ):
        super().__init__()
        self.emb_dim = emb_dim

        self.user_emb = nn.Embedding(n_users, emb_dim, padding_idx=0)
        # self.item_emb = nn.Embedding(n_items, emb_dim)
        # Para evitar el sesgo del modelo, creamos dos embeddings de ítems separados: uno para la atención (contexto) y otro para el scoring.
        self.item_emb_ctx   = nn.Embedding(n_items, emb_dim)  # contexto → group_rep
        self.item_emb_score = nn.Embedding(n_items, emb_dim)  # scoring  → dot-product
        self.dropout  = nn.Dropout(dropout)

        # Transforma cada miembro condicionado al ítem candidato
        self.rho = nn.Sequential(
            nn.Linear(emb_dim * 2, emb_dim),
            nn.GELU(),
            nn.Linear(emb_dim, emb_dim),
        )

        # Peso escalar por miembro tras la transformación
        self.attn_scorer = nn.Linear(emb_dim, 1, bias=False)

        # Proyección final de la representación agregada del grupo
        self.phi = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.GELU(),
            nn.Linear(emb_dim, emb_dim),
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.user_emb.weight)
        # nn.init.xavier_uniform_(self.item_emb.weight)
        nn.init.xavier_uniform_(self.item_emb_ctx.weight)
        nn.init.xavier_uniform_(self.item_emb_score.weight)
        nn.init.xavier_uniform_(self.attn_scorer.weight)
        for mlp in [self.rho, self.phi]:
            for layer in mlp:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)

    def group_rep(
        self,
        members:  torch.Tensor,  # (B, M_max)
        mask:     torch.Tensor,  # (B, M_max) - 1 para miembros reales
        item_emb_ctx: torch.Tensor,  # (B, d)     - ítem candidato/contexto
    ) -> torch.Tensor:           # (B, d)
        """
        Calcula la representación del grupo condicionada a un ítem concreto.
        Todos los tensores de entrada comparten la misma dimensión de batch B.
        
        Procesa el batch en trozos de `chunk_size` grupos para evitar OOM.
        """
        mem_emb = self.dropout(self.user_emb(members))              # (B, M, d)
        B, M, d = mem_emb.shape

        # Expandir el ítem para concatenarlo con cada miembro
        item_exp = item_emb_ctx.unsqueeze(1).expand(B, M, d)            # (B, M, d)
        rho_out  = self.rho(torch.cat([mem_emb, item_exp], dim=-1)) # (B, M, d)

        # Atención: peso escalar por miembro, enmascarar padding
        scores   = self.attn_scorer(rho_out).squeeze(-1)            # (B, M)
        scores   = scores.masked_fill(mask == 0, float('-inf'))
        attn_w   = F.softmax(scores, dim=1)                         # (B, M)

        pooled = (attn_w.unsqueeze(-1) * rho_out).sum(dim=1)
        # pooled   = (attn_w.unsqueeze(-1) * mem_emb).sum(dim=1)      # (B, d)
        
        group_emb = self.phi(pooled)                                      # (B, d)
        return group_emb                                

    def forward_user(
        self,
        user_ids:  torch.Tensor,  # (B,)
        pos_items: torch.Tensor,  # (B,)
        neg_items: torch.Tensor,  # (B,)  - un negativo por paso
    ) -> tuple:
        u_emb   = self.dropout(self.user_emb(user_ids))
        # Se podría hacer otro embedding de item para usuario pero por el momento usamos el embedding de score de grupo
        pos_emb = self.item_emb_score(pos_items)
        neg_emb = self.item_emb_score(neg_items)
        
        pos_scores = (u_emb * pos_emb).sum(dim=-1) # (B,)
        neg_scores  = (u_emb*neg_emb).sum(-1) # (B, N_neg)
        
        return pos_scores, neg_scores

    def forward_group(
        self,
        members:   torch.Tensor,  # (B, M_max)
        mask:      torch.Tensor,  # (B, M_max)
        pos_items: torch.Tensor,  # (B,)
        neg_items: torch.Tensor,  # (B,)  - un negativo por paso
    ) -> tuple:
        """
        Calcula g_pos con contexto del ítem positivo y
        g_neg con contexto del ítem negativo - simétricamente.

          score_pos = g_pos · e_pos
          score_neg = g_neg · e_neg
        """
        # Embedding de contexto para atención y para scoring, respectivamente
        pos_ctx_emb = self.item_emb_ctx(pos_items)   # (B, d)
        neg_ctx_emb = self.item_emb_ctx(neg_items)   # (B, d)
        
        pos_score_emb = self.item_emb_score(pos_items)   # (B, d)
        neg_score_emb = self.item_emb_score(neg_items)   # (B, d
    
        g_pos = self.group_rep(members, mask, pos_ctx_emb)   # (B, d)
        g_neg = self.group_rep(members, mask, neg_ctx_emb)   # (B, d)

        pos_scores = (g_pos * pos_score_emb).sum(dim=-1) # (B,)
        neg_scores = (g_neg * neg_score_emb).sum(dim=-1) # (B,)
        
        return pos_scores, neg_scores
    
    # def forward_group(
    #     self,
    #     members:   torch.Tensor,  # (B, M_max)
    #     mask:      torch.Tensor,  # (B, M_max)
    #     pos_items: torch.Tensor,  # (B,)
    #     neg_items: torch.Tensor,  # (B,)  - un negativo por paso
    # ) -> tuple:
    #     """
    #     Calcula g_pos con contexto del ítem positivo y
    #     g_neg con contexto del ítem negativo - simétricamente.

    #       score_pos = g_pos · e_pos
    #       score_neg = g_neg · e_neg
    #     """
    #     pos_emb = self.item_emb(pos_items)   # (B, d)
    #     neg_emb = self.item_emb(neg_items)   # (B, d)

    #     g_pos = self.group_rep(members, mask, pos_emb)   # (B, d)
    #     g_neg = self.group_rep(members, mask, neg_emb)   # (B, d)

    #     pos_scores = (g_pos * pos_emb).sum(dim=-1) # (B,)
    #     neg_scores = (g_neg * neg_emb).sum(dim=-1) # (B,)
        
    #     return pos_scores, neg_scores


    @torch.no_grad()
    def score_user(
        self,
        user_ids: torch.Tensor,  # (B,)
        item_ids: torch.Tensor,  # (B, K)
    ) -> torch.Tensor:           # (B, K)
        u_emb     = self.user_emb(user_ids)
        i_emb = self.item_emb_score(item_ids)
        
        scores = torch.bmm(i_emb, u_emb.unsqueeze(-1)).squeeze(-1) # (B, K)
        # scores = (u_emb.unsqueeze(1) * i_emb).sum(dim=-1) # (B, K)
        return scores

    @torch.no_grad()
    def score_group(
        self,
        members:    torch.Tensor,  # (B, M_max)
        mask:       torch.Tensor,  # (B, M_max)
        item_ids:   torch.Tensor,  # (B, K)
        chunk_size: int = 995,     # grupos por chunk
    ) -> torch.Tensor:             # (B, K)
        """
        Procesa el batch en trozos de `chunk_size` grupos para evitar OOM.
        """
        B, K = item_ids.shape
        M    = members.shape[1]

        item_ctx   = self.item_emb_ctx(item_ids)    # (B, K, d) - para group_rep
        item_score = self.item_emb_score(item_ids)  # (B, K, d) - para dot-product

        scores_list = []
        for start in range(0, B, chunk_size):
            end  = min(start + chunk_size, B)
            b    = end - start

            mem_exp  = members[start:end].unsqueeze(1).expand(b, K, M).reshape(b*K, M)
            mask_exp = mask[start:end].unsqueeze(1).expand(b, K, M).reshape(b*K, M)

            ctx_flat   = item_ctx[start:end].reshape(b*K, self.emb_dim)
            score_flat = item_score[start:end].reshape(b*K, self.emb_dim)

            g_flat  = self.group_rep(mem_exp, mask_exp, ctx_flat)   # (b*K, d)
            s_chunk = (g_flat * score_flat).sum(-1).reshape(b, K)   # (b, K)
            scores_list.append(s_chunk)

        return torch.cat(scores_list, dim=0)
    # def score_group(
    #     self,
    #     members:  torch.Tensor,  # (B, M_max)
    #     mask:     torch.Tensor,  # (B, M_max)
    #     item_ids: torch.Tensor,  # (B, K)  - K candidatos (pos + negativos)
    # ) -> torch.Tensor:           # (B, K)
    #     """
    #     Para cada uno de los K ítems candidatos se calcula una representación
    #     de grupo distinta condicionada a ese ítem - sin asimetría ni leakage.

    #     Implementación: aplana el batch (B, K) → (B*K) para procesar
    #     todos los pares (grupo, ítem_candidato) en una sola pasada por group_rep.
        
    #     Procesa el batch en trozos de `chunk_size` grupos para evitar OOM.
    #     """
    #     B, K = item_ids.shape
    #     M    = members.shape[1]

    #     # (B, M) → (B, K, M) → (B*K, M)
    #     members_exp = members.unsqueeze(1).expand(B, K, M).reshape(B * K, M)
    #     mask_exp    = mask.unsqueeze(1).expand(B, K, M).reshape(B * K, M)

    #     # (B, K, d) → (B*K, d)
    #     item_embs   = self.item_emb(item_ids)
    #     item_flat   = item_embs.reshape(B * K, self.emb_dim)

    #     # Una g para cada par (grupo, ítem_candidato): (B*K, d)
    #     g_flat  = self.group_rep(members_exp, mask_exp, item_flat)

    #     # score_k = g_k · e_k → (B, K)
    #     score = (g_flat * item_flat).sum(dim=-1).reshape(B, K)
        
    #     return score
