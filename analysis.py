
"""
analysis.py
===========
Análisis visual del modelo de Group Recommendation entrenado.
Archivo independiente — no modifica data_utils.py ni train_eval.py.

Uso:
    python analysis.py --checkpoint group_rec_model.pt --data_dir data/Mafengwo

También puede usarse desde un notebook:
    from analysis import load_results, run_full_analysis
    load_results("group_rec_model.pt", data, loaders)
"""

import argparse
import math
import os
import gc
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap


# --------------------------------------------------------------
# UTILIDADES INTERNAS
# --------------------------------------------------------------

def _get_ranks(model, loader, mode: str, device: torch.device) -> np.ndarray:
    """
    Devuelve el array de ranks (base 1) del ítem positivo en cada test sample.
    Rank=1 → el ítem positivo es el más puntuado (perfecto).
    """
    model.eval()
    all_ranks = []
    with torch.no_grad():
        for batch in loader:
            if mode == "user":
                user_ids, pos_items, neg_items = batch
                user_ids  = user_ids.to(device)
                pos_items = pos_items.to(device)
                neg_items = neg_items.to(device)
                all_items = torch.cat([pos_items.unsqueeze(1), neg_items], dim=1)
                scores    = model.score_user(user_ids, all_items)
            else:
                members, mask, pos_items, neg_items = batch
                members   = members.to(device)
                mask      = mask.to(device)
                pos_items = pos_items.to(device)
                neg_items = neg_items.to(device)
                all_items = torch.cat([pos_items.unsqueeze(1), neg_items], dim=1)
                scores    = model.score_group(members, mask, all_items)

            ranks = (scores >= scores[:, 0:1]).sum(dim=1).cpu().numpy()
            all_ranks.extend(ranks.tolist())
    return np.array(all_ranks)


def _get_ranks_and_meta(model, loader, mode: str, device: torch.device,
                         group_members: Dict[int, List[int]] = None) -> dict:
    """
    Como _get_ranks pero también recopila metadatos:
      - group_size por muestra (solo mode='group')
    """
    model.eval()
    all_ranks = []
    all_group_sizes = [] if mode == "group" else None
    all_scores_pos = []

    with torch.no_grad():
        for batch in loader:
            if mode == "user":
                user_ids, pos_items, neg_items = batch
                user_ids  = user_ids.to(device)
                pos_items = pos_items.to(device)
                neg_items = neg_items.to(device)
                all_items = torch.cat([pos_items.unsqueeze(1), neg_items], dim=1)
                scores    = model.score_user(user_ids, all_items)
            else:
                members, mask, pos_items, neg_items = batch
                all_group_sizes.extend(mask.sum(dim=1).cpu().tolist())
                members   = members.to(device)
                mask      = mask.to(device)
                pos_items = pos_items.to(device)
                neg_items = neg_items.to(device)
                all_items = torch.cat([pos_items.unsqueeze(1), neg_items], dim=1)
                scores    = model.score_group(members, mask, all_items)

            ranks = (scores >= scores[:, 0:1]).sum(dim=1).cpu().numpy()
            all_ranks.extend(ranks.tolist())
            all_scores_pos.extend(scores[:, 0].cpu().tolist())

    return {
        "ranks": np.array(all_ranks),
        "group_sizes": np.array(all_group_sizes) if all_group_sizes else None,
        "scores_pos": np.array(all_scores_pos),
    }


def _metrics_from_ranks(ranks: np.ndarray, ks=(5, 10, 20)) -> dict:
    metrics = {}
    for k in ks:
        metrics[f"HR@{k}"]   = (ranks <= k).mean()
        metrics[f"NDCG@{k}"] = np.mean([1.0 / math.log2(r + 1) if r <= k else 0.0 for r in ranks])
    return metrics


# --------------------------------------------------------------
# BLOQUE 1: CURVAS DE ENTRENAMIENTO
# --------------------------------------------------------------

def plot_training_curves(history: List[dict], save_path: str = "curves_training.png", show_plot: bool = False):
    """
    Dibuja la loss y las métricas de validación (grupo y usuario) epoch a epoch.
    history: lista de dicts devuelta por train().
    """
    eval_epochs  = [r["epoch"] for r in history if "val_group_HR@10" in r]
    all_epochs   = [r["epoch"] for r in history]

    loss_vals       = [r["loss"]       for r in history]
    loss_user_vals  = [r["loss_user"]  for r in history]
    loss_group_vals = [r["loss_group"] for r in history]

    g_hr10   = [r["val_group_HR@10"]   for r in history if "val_group_HR@10"   in r]
    g_ndcg10 = [r["val_group_NDCG@10"] for r in history if "val_group_NDCG@10" in r]
    u_hr10   = [r["val_user_HR@10"]    for r in history if "val_user_HR@10"    in r]
    u_ndcg10 = [r["val_user_NDCG@10"]  for r in history if "val_user_NDCG@10"  in r]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Curvas de entrenamiento", fontsize=14, fontweight="bold")

    # -- subplot izquierdo: pérdidas --
    ax = axes[0]
    ax.plot(all_epochs, loss_vals,       label="Loss total", color="#20808D", linewidth=2)
    ax.plot(all_epochs, loss_user_vals,  label="Loss usuario",  color="#3B8C74", linewidth=1.5, linestyle="--")
    ax.plot(all_epochs, loss_group_vals, label="Loss grupo",    color="#B45309", linewidth=1.5, linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("BPR Loss")
    ax.set_title("Pérdidas por epoch")
    ax.legend(framealpha=0.9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(1, max(all_epochs))

    # -- subplot derecho: métricas de validación --
    ax = axes[1]
    ax.plot(eval_epochs, g_hr10,   label="VAL-Group HR@10",   color="#20808D", linewidth=2, marker="o", ms=5)
    ax.plot(eval_epochs, g_ndcg10, label="VAL-Group NDCG@10", color="#20808D", linewidth=2, marker="s", ms=5, linestyle="--")
    ax.plot(eval_epochs, u_hr10,   label="VAL-User HR@10",    color="#B45309", linewidth=2, marker="o", ms=5)
    ax.plot(eval_epochs, u_ndcg10, label="VAL-User NDCG@10",  color="#B45309", linewidth=2, marker="s", ms=5, linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Métrica")
    ax.set_title("Métricas de validación por epoch")
    ax.legend(framealpha=0.9, fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)
    ax.set_xlim(eval_epochs[0], eval_epochs[-1])
    
    plt.tight_layout()
    if show_plot:
        plt.show()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Guardado: {save_path}")

# --------------------------------------------------------------
# BLOQUE 2: DISTRIBUCIÓN DE RANKS
# --------------------------------------------------------------

def plot_rank_distributions(
    ranks_group: np.ndarray,
    ranks_user: np.ndarray,
    save_path: str = "rank_distribution.png",
    show_plot: bool = False,
):
    """
    Histograma de ranks (1-101) y CDF acumulada para grupos y usuarios.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("Distribución de ranks en test (posición del ítem positivo)", fontsize=14, fontweight="bold")

    for row, (ranks, tag, color) in enumerate([
        (ranks_group, "Grupos",   "#20808D"),
        (ranks_user,  "Usuarios", "#B45309"),
    ]):
        # -- histograma --
        ax = axes[row, 0]
        ax.hist(ranks, bins=range(1, 103), color=color, alpha=0.8, edgecolor="white", linewidth=0.3)
        for k, ls in [(5, "-"), (10, "--"), (20, ":")]:
            ax.axvline(k, color="crimson", linestyle=ls, linewidth=1.4,
                       label=f"k={k}  HR={((ranks<=k).mean()):.3f}")
        ax.set_xlabel("Rank del ítem positivo")
        ax.set_ylabel("Nº de muestras")
        ax.set_title(f"{tag} — histograma de rank")
        ax.legend(fontsize=8, framealpha=0.9)
        ax.set_xlim(0, 102)
        ax.grid(True, alpha=0.3, axis="y")

        # -- CDF --
        ax = axes[row, 1]
        sorted_ranks = np.sort(ranks)
        cdf = np.arange(1, len(sorted_ranks) + 1) / len(sorted_ranks)
        ax.step(sorted_ranks, cdf, color=color, linewidth=2, where="post")
        ax.fill_between(sorted_ranks, cdf, alpha=0.15, color=color, step="post")
        for k, ls in [(5, "-"), (10, "--"), (20, ":")]:
            hr = (ranks <= k).mean()
            ax.axvline(k, color="crimson", linestyle=ls, linewidth=1.3, label=f"HR@{k}={hr:.3f}")
        ax.set_xlabel("Rank del ítem positivo")
        ax.set_ylabel("CDF (fracción de muestras)")
        ax.set_title(f"{tag} — CDF del rank")
        ax.legend(fontsize=8, framealpha=0.9)
        ax.set_xlim(0, 101)
        ax.set_ylim(0, 1.02)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show_plot:
        plt.show()
    plt.close()
    print(f"  ✓ Guardado: {save_path}")


# --------------------------------------------------------------
# BLOQUE 3: MÉTRICAS POR TAMAÑO DE GRUPO
# --------------------------------------------------------------

def plot_metrics_by_group_size(
    ranks_group: np.ndarray,
    group_sizes: np.ndarray,
    save_path: str = "metrics_by_group_size.png",
    show_plot: bool = False,
):
    """
    HR@10 y NDCG@10 segmentados por tamaño de grupo.
    Útil para ver si grupos grandes son más difíciles de recomendar.
    """
    bins  = [(2, 4, "2-4"), (5, 8, "5-8"), (9, 12, "9-12"), (13, 20, "13-20"), (21, 999, "21+")]
    labels, hr10_vals, ndcg10_vals, counts = [], [], [], []

    for lo, hi, label in bins:
        mask = (group_sizes >= lo) & (group_sizes <= hi)
        if mask.sum() == 0:
            continue
        r = ranks_group[mask]
        labels.append(f"{label}\n(n={mask.sum()})")
        hr10_vals.append((r <= 10).mean())
        ndcg10_vals.append(np.mean([1.0 / math.log2(x + 1) if x <= 10 else 0.0 for x in r]))
        counts.append(mask.sum())

    x = np.arange(len(labels))
    w = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Métricas en test segmentadas por tamaño de grupo", fontsize=14, fontweight="bold")

    # -- HR@10 y NDCG@10 por tramo --
    ax1.bar(x - w/2, hr10_vals,   width=w, label="HR@10",   color="#20808D", alpha=0.85)
    ax1.bar(x + w/2, ndcg10_vals, width=w, label="NDCG@10", color="#3B8C74", alpha=0.85)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("Métrica")
    ax1.set_ylim(0, 1.0)
    ax1.set_title("HR@10 y NDCG@10 por tamaño de grupo")
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis="y")
    for i, (h, n) in enumerate(zip(hr10_vals, ndcg10_vals)):
        ax1.text(i - w/2, h + 0.01, f"{h:.3f}", ha="center", fontsize=8)
        ax1.text(i + w/2, n + 0.01, f"{n:.3f}", ha="center", fontsize=8)

    # -- distribución de grupo sizes --
    ax2.hist(group_sizes, bins=range(2, int(group_sizes.max()) + 2),
             color="#6B7280", alpha=0.8, edgecolor="white", linewidth=0.3)
    ax2.axvline(np.mean(group_sizes), color="crimson", linestyle="--",
                linewidth=1.8, label=f"Media={np.mean(group_sizes):.1f}")
    ax2.axvline(np.median(group_sizes), color="darkorange", linestyle=":",
                linewidth=1.8, label=f"Mediana={np.median(group_sizes):.0f}")
    ax2.set_xlabel("Tamaño del grupo")
    ax2.set_ylabel("Nº de grupos en test")
    ax2.set_title("Distribución de tamaños de grupo")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show_plot:
        plt.show()
    plt.close()
    print(f"  ✓ Guardado: {save_path}")


# --------------------------------------------------------------
# BLOQUE 4: TABLA DE MÉTRICAS RESUMEN
# --------------------------------------------------------------

def plot_metrics_table(
    ranks_group_val:  np.ndarray,
    ranks_user_val:   np.ndarray,
    ranks_group_test: np.ndarray,
    ranks_user_test:  np.ndarray,
    save_path: str = "metrics_summary_table.png",
    show_plot: bool = False
):
    """
    Tabla visual comparando validación vs test para grupos y usuarios.
    """
    ks = [5, 10, 20]
    splits = [
        ("Val - Grupo",   ranks_group_val),
        ("Val - Usuario", ranks_user_val),
        ("Test - Grupo",  ranks_group_test),
        ("Test - Usuario",ranks_user_test),
    ]

    col_labels = [f"HR@{k}" for k in ks] + [f"NDCG@{k}" for k in ks]
    rows = []
    for name, ranks in splits:
        m = _metrics_from_ranks(ranks, ks=ks)
        rows.append([name] + [f"{m[c]:.4f}" for c in col_labels])

    fig, ax = plt.subplots(figsize=(13, 3.2))
    ax.axis("off")
    tbl = ax.table(
        cellText=rows,
        colLabels=["Split"] + col_labels,
        cellLoc="center",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10.5)
    tbl.scale(1, 2.1)

    # Colores
    header_color = "#20808D"
    row_colors   = ["#f0f9fa", "#ffffff"]
    test_color   = "#fff5e6"

    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor(header_color)
            cell.set_text_props(color="white", fontweight="bold")
        elif r in (3, 4):      # filas de test
            cell.set_facecolor(test_color)
        else:
            cell.set_facecolor(row_colors[(r - 1) % 2])
        cell.set_edgecolor("#cccccc")

    ax.set_title("Métricas de evaluación — validación vs. test", fontsize=13,
                 fontweight="bold", pad=14)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show_plot:
        plt.show()
    plt.close()
    print(f"  ✓ Guardado: {save_path}")


# --------------------------------------------------------------
# BLOQUE 5: FUNCIÓN PRINCIPAL — run_full_analysis
# --------------------------------------------------------------

def run_full_analysis(
    model: nn.Module,
    loaders: dict,
    history: List[dict],
    device: torch.device,
    output_dir: str = "analysis_output",
    show_plot: bool = False
):
    """
    Ejecuta todos los bloques de análisis y guarda los gráficos en output_dir.

    Parámetros:
        model       : modelo entrenado (GroupRecAgg)
        loaders     : dict devuelto por build_dataloaders()
        history     : lista devuelta por train()
        device      : torch.device
        output_dir  : carpeta donde se guardan los PNG
        show_plot   : si se desea mostrar los gráficos
    """
    os.makedirs(output_dir, exist_ok=True)

    print("\n─" * 35)
    print("  Análisis visual del modelo")
    print("─" * 35)

    # Obtener ranks en val y test
    print("\n  Calculando ranks en val/test…")
    meta_g_val  = _get_ranks_and_meta(model, loaders["group_val"],  "group", device)
    meta_u_val  = _get_ranks_and_meta(model, loaders["user_val"],   "user",  device)
    meta_g_test = _get_ranks_and_meta(model, loaders["group_test"], "group", device)
    meta_u_test = _get_ranks_and_meta(model, loaders["user_test"],  "user",  device)

    # 1. Curvas de entrenamiento
    if history:
        plot_training_curves(
            history,
            save_path=os.path.join(output_dir, "01_curves_training.png"),
            show_plot=show_plot
        )

    # 2. Distribución de ranks
    plot_rank_distributions(
        meta_g_test["ranks"],
        meta_u_test["ranks"],
        save_path=os.path.join(output_dir, "02_rank_distribution.png"),
        show_plot=show_plot
    )

    # 3. Métricas por tamaño de grupo
    if meta_g_test["group_sizes"] is not None:
        plot_metrics_by_group_size(
            meta_g_test["ranks"],
            meta_g_test["group_sizes"],
            save_path=os.path.join(output_dir, "03_metrics_by_group_size.png"),
            show_plot=show_plot
        )

    # 4. Tabla resumen val vs test
    plot_metrics_table(
        meta_g_val["ranks"],
        meta_u_val["ranks"],
        meta_g_test["ranks"],
        meta_u_test["ranks"],
        save_path=os.path.join(output_dir, "04_metrics_summary_table.png"),
        show_plot=show_plot
    )

    # Imprimir resumen en consola
    print("\n  Métricas finales:")
    for label, ranks in [("Grupo  [test]", meta_g_test["ranks"]), ("Usuario[test]", meta_u_test["ranks"])]:
        m = _metrics_from_ranks(ranks)
        row = "  ".join(f"{k}={v:.4f}" for k, v in m.items())
        print(f"    [{label}]  {row}")

    print(f"\n  Gráficos guardados en: {output_dir}/")

def plot_multi_model_curves(checkpoints_paths: List[str], save_path: str = "multi_model_comparison.png", show_plot: bool = False):
    """
    Compara las curvas de validación (NDCG@10) y Loss de múltiples modelos en una sola figura.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Comparativa de Modelos", fontsize=16, fontweight="bold")
    
    colors = plt.cm.tab10.colors # Paleta de colores para distintos modelos
    
    for idx, path in enumerate(checkpoints_paths):
        ckpt = torch.load(path, map_location="cpu")
        history = ckpt["history"]
        name = ckpt.get("exp_name", f"Model_{idx}")
        color = colors[idx % len(colors)]
        
        epochs = [r["epoch"] for r in history]
        val_epochs = [r["epoch"] for r in history if "val_group_NDCG@10" in r]
        
        loss_vals = [r["loss"] for r in history]
        ndcg_vals = [r["val_group_NDCG@10"] for r in history if "val_group_NDCG@10" in r]
        
        # Plot Loss
        axes[0].plot(epochs, loss_vals, label=name, color=color, linewidth=2, alpha=0.8)
        # Plot Validation NDCG
        axes[1].plot(val_epochs, ndcg_vals, label=name, color=color, linewidth=2, marker='o')

    axes[0].set_title("Loss Total en Entrenamiento")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_title("NDCG@10 en Validación (Group)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("NDCG@10")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    if show_plot:
        plt.show()
    plt.close()


def compare_models_on_test(
    checkpoints_paths: List[str], 
    loaders: dict, 
    model_registry: dict,  # <--- Nuevo parámetro clave
    device: torch.device
):
    """
    Evalúa modelos heterogéneos leyendo su clase y argumentos desde el checkpoint.
    """
    results = []
    
    for path in checkpoints_paths:
        ckpt = torch.load(path, map_location="cpu")
        
        name = ckpt.get("exp_name", path.split('/')[-1])
        cls_name = ckpt.get("model_class_name")
        kwargs = ckpt.get("model_kwargs", {})
        
        # 1. Verificamos que la clase exista en nuestro registro
        if cls_name not in model_registry:
            raise ValueError(f"El modelo '{cls_name}' no está en el model_registry. ¡Añádelo!")
            
        ModelClass = model_registry[cls_name]
        
        # 2. Instanciamos el modelo de forma dinámica
        print(f"Evaluando {name} (Arquitectura: {cls_name})...")
        model = ModelClass(**kwargs).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        
        # 3. Calculamos métricas (usamos tu función interna)
        meta_g_test = _get_ranks_and_meta(model, loaders["group_test"], "group", device)
        metrics = _metrics_from_ranks(meta_g_test["ranks"], ks=[5, 10, 20])
        
        metrics["Model"] = name
        results.append(metrics)
        
        # 4. Limpiamos la memoria para que el siguiente modelo no explote la GPU
        del model
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    
    # Imprimir como tabla markdown
    print("\n| Model | HR@5 | NDCG@5 | HR@10 | NDCG@10 | HR@20 | NDCG@20 |")
    print("|-------|------|--------|-------|---------|-------|---------|")
    for r in results:
        print(f"| {r['Model']:<20} | {r['HR@5']:.4f} | {r['NDCG@5']:.4f} | {r['HR@10']:.4f} | {r['NDCG@10']:.4f} | {r['HR@20']:.4f} | {r['NDCG@20']:.4f} |")

# --------------------------------------------------------------
# SCRIPT PRINCIPAL
# --------------------------------------------------------------

if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from data_utils_old  import load_mafengwo, build_dataloaders
    from train_eval  import GroupRecAgg

    parser = argparse.ArgumentParser(description="Análisis visual — Group Rec Mafengwo")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Ruta al checkpoint (group_rec_model.pt)")
    parser.add_argument("--data_dir",   type=str, default="data/Mafengwo")
    parser.add_argument("--output_dir", type=str, default="analysis_output")
    parser.add_argument("--val_ratio_user",  type=float, default=0.1)
    parser.add_argument("--val_ratio_group", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--show_plot", action="store_true", help="Mostrar gráficos en pantalla")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Cargar checkpoint
    ckpt    = torch.load(args.checkpoint, map_location="cpu")
    history = ckpt.get("history", [])
    saved   = ckpt.get("args", {})

    # Cargar datos con el mismo split que en el entrenamiento
    data    = load_mafengwo(args.data_dir)
    loaders = build_dataloaders(
        data,
        val_ratio_user=saved.get("val_ratio_user", args.val_ratio_user),
        val_ratio_group=saved.get("val_ratio_group", args.val_ratio_group),
        seed=saved.get("seed", args.seed),
    )

    # Instanciar y cargar modelo
    model = GroupRecAgg(
        n_users=data["n_users"],
        n_items=data["n_items"],
        emb_dim=saved.get("emb_dim", 64),
        agg=saved.get("agg", "attention"),
        dropout=saved.get("dropout", 0.1),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # Análisis completo
    run_full_analysis(model, loaders, history, device, output_dir=args.output_dir, show_plot=args.show_plot)
