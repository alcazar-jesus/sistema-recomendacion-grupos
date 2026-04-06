
"""
train_eval.py
=============
Bucle de entrenamiento y evaluación para modelos de Group Recommendation.
Ahora usa validación separada de train para early stopping y selección de modelo.
El conjunto de test se reserva exclusivamente para la evaluación final.
"""

import argparse
import math
import os
import time
from typing import Dict, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
# from tqdm import tqdm
from tqdm.auto import tqdm


def bpr_loss(pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> torch.Tensor:
    return -torch.log(torch.sigmoid(pos_scores - neg_scores) + 1e-8).mean()


def l2_reg(model: nn.Module, lambda_l2: float) -> torch.Tensor:
    reg = torch.tensor(0.0, device=next(model.parameters()).device)
    for name, param in model.named_parameters():
        if 'emb' in name and 'weight' in name:
            reg = reg + param.norm(2) ** 2
    return lambda_l2 * reg


def hit_at_k(rank: int, k: int) -> float:
    return 1.0 if rank <= k else 0.0


def ndcg_at_k(rank: int, k: int) -> float:
    return 1.0 / math.log2(rank + 1) if rank <= k else 0.0

    
@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, mode: str, ks: List[int] = [5, 10, 20], device: torch.device = torch.device('cpu')) -> Dict[str, float]:
    model.eval()
    metrics = {f'HR@{k}': 0.0 for k in ks}
    metrics.update({f'NDCG@{k}': 0.0 for k in ks})
    n_samples = 0

    for batch in loader:
        if mode == 'user':
            user_ids, pos_items, neg_items = batch
            user_ids = user_ids.to(device)
            pos_items = pos_items.to(device)
            neg_items = neg_items.to(device)
            all_items = torch.cat([pos_items.unsqueeze(1), neg_items], dim=1)
            scores = model.score_user(user_ids, all_items)
        else:
            members, mask, pos_items, neg_items = batch
            members = members.to(device)
            mask = mask.to(device)
            pos_items = pos_items.to(device)
            neg_items = neg_items.to(device)
            all_items = torch.cat([pos_items.unsqueeze(1), neg_items], dim=1)
            scores = model.score_group(members, mask, all_items)

        pos_scores = scores[:, 0:1]
        ranks = (scores >= pos_scores).sum(dim=1).cpu()

        for rank in ranks.tolist():
            for k in ks:
                metrics[f'HR@{k}'] += hit_at_k(rank, k)
                metrics[f'NDCG@{k}'] += ndcg_at_k(rank, k)
        n_samples += len(ranks)

    for key in metrics:
        metrics[key] /= max(n_samples, 1)
    return metrics

def train_one_epoch(model: nn.Module, user_loader: DataLoader, group_loader: DataLoader, optimizer: torch.optim.Optimizer,
                    device: torch.device, lambda_group: float = 1.0, lambda_l2: float = 1e-4) -> Dict[str, float]:
    """Realiza una época de entrenamiento combinando batches de usuario y grupo."""
    model.train()
    total_loss = total_user_loss = total_group_loss = 0.0
    # n_teps: cada loader se recorre exactamente una vez por época
    n_user_steps  = len(user_loader)
    n_group_steps = len(group_loader)
    n_steps       = n_user_steps + n_group_steps
    
    pbar = tqdm(total=n_steps, desc='  train', leave=False, dynamic_ncols=True)
    postfix = {'Lu': 0.0, 'Lg': 0.0, 'L': 0.0}
    
    # -- Época completa de usuario ---------------------------------------------------
    for u_batch in user_loader:
        optimizer.zero_grad()
        user_ids, pos_items_u, neg_items_u = [t.to(device) for t in u_batch]
        pos_u, neg_u = model.forward_user(user_ids, pos_items_u, neg_items_u)
        loss_u = bpr_loss(pos_u, neg_u)
        reg    = l2_reg(model, lambda_l2)
        loss   = loss_u + reg
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        total_loss      += loss.item()
        total_user_loss += loss_u.item()
        postfix['Lu'] = f'{loss_u.item():.4f}'
        postfix['L']  = f'{loss.item():.4f}'
        pbar.set_postfix(postfix)
        pbar.update(1)

    # -- Época completa de grupo ---------------------------------------------------
    for g_batch in group_loader:
        optimizer.zero_grad()
        members, mask, pos_items_g, neg_items_g = [t.to(device) for t in g_batch]
        pos_g, neg_g = model.forward_group(members, mask, pos_items_g, neg_items_g)
        loss_g = bpr_loss(pos_g, neg_g)
        reg    = l2_reg(model, lambda_l2)
        loss   = lambda_group * loss_g + reg
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        total_loss       += loss.item()
        total_group_loss += loss_g.item()
        postfix['Lg'] = f'{loss_g.item():.4f}'
        postfix['L']  = f'{loss.item():.4f}'
        pbar.set_postfix(postfix)
        pbar.update(1)

    pbar.close()
    return {
        'loss': total_loss / n_steps,
        'loss_user': total_user_loss / n_steps,
        'loss_group': total_group_loss / n_steps,
    }

# def train_one_epoch(model: nn.Module, user_loader: DataLoader, group_loader: DataLoader, optimizer: torch.optim.Optimizer,
#                     device: torch.device, lambda_group: float = 1.0, lambda_l2: float = 1e-4) -> Dict[str, float]:
#     model.train()
#     total_loss = total_user_loss = total_group_loss = 0.0
#     user_iter = iter(user_loader)
#     group_iter = iter(group_loader)
#     # n_steps: recicla el loader más pequeño hasta igualar al más grande
#     n_steps = max(len(user_loader), len(group_loader))
#     # n_teps: cada loader se recorre exactamente una vez por época
#     # n_steps = len(user_loader) + len(group_loader)
#     pbar = tqdm(range(n_steps), desc='  train', leave=False, dynamic_ncols=True)

#     for _ in pbar:
#         optimizer.zero_grad()

#         try:
#             u_batch = next(user_iter)
#         except StopIteration:
#             user_iter = iter(user_loader)
#             u_batch = next(user_iter)

#         user_ids, pos_items_u, neg_items_u = [t.to(device) for t in u_batch]
#         pos_u, neg_u = model.forward_user(user_ids, pos_items_u, neg_items_u)
#         loss_u = bpr_loss(pos_u, neg_u)

#         try:
#             g_batch = next(group_iter)
#         except StopIteration:
#             group_iter = iter(group_loader)
#             g_batch = next(group_iter)

#         members, mask, pos_items_g, neg_items_g = [t.to(device) for t in g_batch]
#         pos_g, neg_g = model.forward_group(members, mask, pos_items_g, neg_items_g)
#         loss_g = bpr_loss(pos_g, neg_g)

#         reg = l2_reg(model, lambda_l2)
#         loss = loss_u + lambda_group * loss_g + reg
#         loss.backward()
#         # para prevenir los gradientes explosivos, aunque no debería ser un gran problema con este modelo pequeño:
#         nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
#         optimizer.step()

#         total_loss += loss.item()
#         total_user_loss += loss_u.item()
#         total_group_loss += loss_g.item()
#         pbar.set_postfix({'L': f'{loss.item():.4f}', 'Lu': f'{loss_u.item():.4f}', 'Lg': f'{loss_g.item():.4f}'})

#     return {
#         'loss': total_loss / n_steps,
#         'loss_user': total_user_loss / n_steps,
#         'loss_group': total_group_loss / n_steps,
#     }

def train(model: nn.Module, 
          loaders: dict, 
          optimizer: torch.optim.Optimizer,         
          scheduler = None,                          
          n_epochs: int = 50, 
          lambda_group: float = 1.0, 
          lambda_l2: float = 1e-4, 
          eval_every: int = 1,
          ks: List[int] = [5, 10, 20], 
          device: torch.device = torch.device('cpu'), 
          patience: int = 10) -> List[dict]:

    best_ndcg = -1.0
    best_state = None
    no_improve = 0
    history = []

    print('\n' + '─' * 70)
    print(f'  Entrenando {n_epochs} epochs | device={device}')
    print('  Selección de modelo por VALIDACIÓN (group NDCG@10)')
    print('─' * 70)

    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        
        # 1. Entrenamiento de la época
        train_metrics = train_one_epoch(
            model,
            loaders['user_train'],
            loaders['group_train'],
            optimizer,
            device,
            lambda_group=lambda_group,
            lambda_l2=lambda_l2,
        )
        elapsed = time.time() - t0
        row = {'epoch': epoch, **train_metrics, 'time': elapsed}

        # 2. Evaluación (solo cada 'eval_every' épocas o en la última)
        if epoch % eval_every == 0 or epoch == n_epochs:
            val_group_metrics = evaluate(model, loaders['group_val'], mode='group', ks=ks, device=device)
            val_user_metrics = evaluate(model, loaders['user_val'], mode='user', ks=ks, device=device)
            
            row.update({'val_group_' + k: v for k, v in val_group_metrics.items()})
            row.update({'val_user_' + k: v for k, v in val_user_metrics.items()})

            current_ndcg = val_group_metrics.get('NDCG@10', 0.0)

            print(
                f"  Epoch {epoch:>3}/{n_epochs}  "
                f"L={train_metrics['loss']:.4f}  "
                f"[VAL GROUP] HR@10={val_group_metrics.get('HR@10',0):.4f}  "
                f"NDCG@10={current_ndcg:.4f}  "
                f"[VAL USER] HR@10={val_user_metrics.get('HR@10',0):.4f}  "
                f"NDCG@10={val_user_metrics.get('NDCG@10',0):.4f}  "
                f"({elapsed:.1f}s)"
            )

            # --- Lógica para ReduceLROnPlateau ---
            # Se actualiza AQUÍ porque es cuando tenemos la métrica de validación nueva
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                lr_before = optimizer.param_groups[0]['lr']
                scheduler.step(current_ndcg)
                lr_after = optimizer.param_groups[0]['lr']
                if lr_after < lr_before:
                    # Se resetea el contador de no mejora si el scheduler ha reducido la LR, asumiendo que esto es una "señal de mejora"
                    no_improve = 0

            # --- Lógica de Early Stopping ---
            # Se podría usar esta para métrica combinada para seleccionar el mejor modelo
            # combined = val_group_metrics['NDCG@10'] + val_user_metrics['NDCG@10']
            if current_ndcg > best_ndcg:
                best_ndcg = current_ndcg
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f"\n  Early stopping en epoch {epoch} (sin mejora en validación durante {patience} evaluaciones)")
                    break
        else:
            print(
                f"  Epoch {epoch:>3}/{n_epochs}  "
                f"L={train_metrics['loss']:.4f}  "
                f"Lu={train_metrics['loss_user']:.4f}  "
                f"Lg={train_metrics['loss_group']:.4f}  "
                f"({elapsed:.1f}s)"
            )

        # --- Lógica para StepLR (y cualquier otro scheduler normal) ---
        # Se actualiza en todas las épocas, independientemente de la evaluación
        if scheduler is not None and not isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step()

        history.append(row)

    # 3. Restaurar el mejor modelo
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"\n  ✓ Mejor modelo restaurado según validación (group NDCG@10 = {best_ndcg:.4f})")

    return history

def train_old(model: nn.Module, loaders: dict, n_epochs: int = 50, lr: float = 1e-3,
          lambda_group: float = 1.0, lambda_l2: float = 1e-4, eval_every: int = 5,
          ks: List[int] = [5, 10, 20], device: torch.device = torch.device('cpu'), patience: int = 10) -> List[dict]:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)

    best_ndcg = -1.0
    best_state = None
    no_improve = 0
    history = []

    print('\n' + '─' * 70)
    print(f'  Entrenando {n_epochs} epochs | device={device} | agg={model.agg}')
    print('  Selección de modelo por VALIDACIÓN (group NDCG@10)')
    print('─' * 70)

    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        train_metrics = train_one_epoch(
            model,
            loaders['user_train'],
            loaders['group_train'],
            optimizer,
            device,
            lambda_group=lambda_group,
            lambda_l2=lambda_l2,
        )
        scheduler.step()
        elapsed = time.time() - t0
        row = {'epoch': epoch, **train_metrics, 'time': elapsed}

        if epoch % eval_every == 0 or epoch == n_epochs:
            val_group_metrics = evaluate(model, loaders['group_val'], mode='group', ks=ks, device=device)
            val_user_metrics = evaluate(model, loaders['user_val'], mode='user', ks=ks, device=device)
            row.update({'val_group_' + k: v for k, v in val_group_metrics.items()})
            row.update({'val_user_' + k: v for k, v in val_user_metrics.items()})

            print(
                f"  Epoch {epoch:>3}/{n_epochs}  "
                f"L={train_metrics['loss']:.4f}  "
                f"[VAL GROUP] HR@10={val_group_metrics.get('HR@10',0):.4f}  "
                f"NDCG@10={val_group_metrics.get('NDCG@10',0):.4f}  "
                f"[VAL USER] HR@10={val_user_metrics.get('HR@10',0):.4f}  "
                f"NDCG@10={val_user_metrics.get('NDCG@10',0):.4f}  "
                f"({elapsed:.1f}s)"
            )

            current_ndcg = val_group_metrics.get('NDCG@10', 0.0)
            if current_ndcg > best_ndcg:
                best_ndcg = current_ndcg
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f"\n  Early stopping en epoch {epoch} (sin mejora en validación durante {patience} evaluaciones)")
                    break
        else:
            print(
                f"  Epoch {epoch:>3}/{n_epochs}  "
                f"L={train_metrics['loss']:.4f}  "
                f"Lu={train_metrics['loss_user']:.4f}  "
                f"Lg={train_metrics['loss_group']:.4f}  "
                f"({elapsed:.1f}s)"
            )

        history.append(row)

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"\n  ✓ Mejor modelo restaurado según validación (group NDCG@10 = {best_ndcg:.4f})")

    return history
