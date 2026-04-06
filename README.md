# Sistema de Recomendación de Grupos - Dataset Mafengwo

Sistema de recomendación de grupos basado en redes neuronales que analiza preferencias de usuarios y grupos en la plataforma Mafengwo. Implementa múltiples arquitecturas de modelos con diferentes estrategias de agregación de miembros de grupo.

## Descripción del Proyecto

Este proyecto implementa un sistema de recomendación que funciona a dos niveles:

1. **Recomendación a nivel de usuario**: Predice qué ítems le gustarán a usuarios individuales
2. **Recomendación a nivel de grupo**: Predice qué ítems le gustarán a grupos de usuarios

El sistema utiliza embeddings de usuarios e ítems, y aplica diferentes métodos de agregación para generar representaciones de grupos (media, máximo, mínimo, atención).

## Estructura del Proyecto

```
.
├── README.md                          # Este archivo
├── run_train_model.ipynb             # Notebook principal de entrenamiento
├── analysis.py                        # Análisis y visualización de resultados
├── data_utils.py                      # Carga y preprocesamiento de datos
├── model_classes.py                   # Definición de arquitecturas de modelos
├── train_eval.py                      # Bucle de entrenamiento y evaluación
├── data/                              # Dataset de Mafengwo
│   ├── groupMember.txt               # Membresía de grupos
│   ├── groupRatingTrain.txt          # Ratings de grupos (entrenamiento)
│   ├── groupRatingTest.txt           # Ratings de grupos (test)
│   ├── groupRatingNegative.txt       # Samples negativos de grupos
│   ├── userRatingTrain.txt           # Ratings de usuarios (entrenamiento)
│   ├── userRatingTest.txt            # Ratings de usuarios (test)
│   ├── userRatingNegative.txt        # Samples negativos de usuarios
│   └── userFollow.txt                # Grafo social (relaciones entre usuarios)
├── checkpoints/                       # Modelos entrenados guardados
└── analysis_output/                   # Resultados y visualizaciones

```

## Requisitos

- Python 3.8+
- PyTorch 1.12+
- NumPy
- Matplotlib
- tqdm
- Jupyter Notebook

## Instalación

### 1. Crear un entorno virtual (recomendado)

```bash
python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate
```

### 2. Instalar dependencias

```bash
pip install torch
pip install numpy matplotlib tqdm
pip install jupyter
```

O si prefieres instalar desde `requirements.txt` (si existe):

```bash
pip install -r requirements.txt
```

## Ejecución

### Ejecutar desde Jupyter Notebook

O bien hacer
```bash
jupyter notebook run_train_model.ipynb
```
O bien abrir notebook e ir ejecutando celdas (o runall).

El notebook incluye toda la canalización, desde la carga de datos hasta el entrenamiento y análisis:

1. **Importación de librerías**: Carga todas las dependencias necesarias
2. **Configuración del entorno**: Establece seed, device (CPU/GPU)
3. **Carga de datos**: Lee el dataset de Mafengwo desde `/data/`
4. **Construcción de dataloaders**: Crea loaders para entrenamiento y validación
5. **Definición de modelos**: Instancia los diferentes modelos a entrenar
6. **Entrenamiento**: Ejecuta el bucle de entrenamiento con early stopping
7. **Evaluación**: Evalúa en test con métricas HR@k y NDCG@k
8. **Análisis**: Genera visualizaciones y análisis de resultados

### NOTA: Ejecución en Dos Partes (Si hay Problemas de RAM/OOM)

Si experimentas errores de **Out of Memory (OOM)** durante la ejecución, es recomendable ejecutar el notebook en **dos fases** para liberar memoria entre experimentos:

#### **Fase 1: Experimentos 1 y 2 (~ 30 minutos)**

Ejecuta únicamente las celdas correspondientes a:
- **Experimento 1**: `GroupAggregationSR` (con diferentes agregaciones: mean, max, min, attention)
- **Experimento 2**: `GroupAggregationSR_plus` (versión mejorada con MLP)

Estos modelos entrenarán completamente. Tiempo estimado: **~30 minutos**

#### **Limpiar kernel - IMPORTANTE**

Después de completar la Fase 1, **limpia el kernel de Jupyter** para liberar toda la memoria:

**En Jupyter Notebook:**
- Ve al menú: `Kernel → Restart & Clear Output`
- O presiona: `Ctrl+Shift+P` → "Clear All Cells Output" → Kernel → "Restart"

Esto eliminará todas las variables cargadas en memoria, permitiendo ejecutar modelos adicionales sin problemas de OOM. No hay problemas con los resultados ya que se van guardando en sus carpetas correspondientes a medida que se van entrenando los modelos.

#### **Fase 2: Experimento 3 (~ 5-7 minutos)**

Ejecuta únicamente las celdas correspondientes a:
- **Experimento 3**: `GroupMLPSR_ItemAware` (arquitectura que considera contexto del ítem)

Este modelo entrenarán en esta segunda fase. Tiempo estimado: **~5-7 minutos**

**Ventajas de este enfoque:**
- ✅ Evita errores de OOM en máquinas con RAM limitada
- ✅ Permite entrenar y guardar checkpoints de forma segura
- ✅ Los modelos de la Fase 1 quedan almacenados en `checkpoints/` antes de limpiar
- ✅ Cada experimento tiene espacio limpio en memoria para ejecutarse

**Notas:**
- Asegúrate de que los checkpoints se han guardado correctamente en `checkpoints/` antes de limpiar el kernel
- Los análisis comparativos pueden ejecutarse después de ambas fases usando los checkpoints almacenados



## Arquitecturas de Modelos

### 1. **GroupAggregationSR**
Arquitectura base con embeddings de usuario/ítem y diferentes métodos de agregación:

- **mean**: Promedio de embeddings de miembros
- **max**: Máximo de embeddings de miembros
- **min**: Mínimo de embeddings de miembros
- **attention**: Suma ponderada usando mecanismo de atención

**Parámetros principales:**
```python
GroupAggregationSR(
    n_users=int,              # Número de usuarios
    n_items=int,              # Número de ítems
    emb_dim=64,               # Dimensión de embeddings
    agg='attention',          # Método de agregación
    dropout=0.1               # Ratio de dropout
)
```

### 2. **GroupAggregationSR_plus**
Extensión de GA que añade un MLP después de la agregación:

- Procesa la representación del grupo a través de capas densas
- Permite capturar relaciones más complejas
- Disponible con todos los métodos de agregación

### 3. **GroupMLPSR**
Arquitectura alternativa basada en MLPs:

- Sustitituye la agregación simple por capas densas
- Mejor capacidad de modelado para grupos complejos

### 4. **GroupMLPSR_ItemAware**
Versión mejorada que considera el ítem en el proceso de agregación:

- Incorpora información contextual del ítem durante la agregación
- Arquitectura más expresiva y dirigida a la tarea

## Métricas de Evaluación

El sistema utiliza métricas estándar en sistemas de recomendación:

- **HR@k (Hit Rate)**: Proporción de items relevantes en los top-k
- **NDCG@k (Normalized Discounted Cumulative Gain)**: Ranking considerando posición

Por defecto se evalúa con k = [5, 10, 20]

## Dataset Mafengwo

**Fuente original**: https://github.com/FDUDSDE/WWW2023ConsRec/tree/master/data/Mafengwo

**Características:**
- Plataforma china de recomendación de viajes
- Contiene ratings de usuarios e ítems a nivel individual y grupal
- Incluye información de membresía de grupos
- Relaciones sociales entre usuarios

**Archivos:**
- `groupMember.txt`: Mapeo grupo → lista de usuarios
- `groupRatingTrain.txt`: Pairs (grupo, ítem) positivos de entrenamiento
- `groupRatingTest.txt`: Pairs (grupo, ítem) para evaluación
- `groupRatingNegative.txt`: Samples negativos para cada pair (grupo, ítem)
- `userRatingTrain.txt`: Pairs (usuario, ítem) positivos de entrenamiento
- `userRatingTest.txt`: Pairs (usuario, ítem) para evaluación
- `userRatingNegative.txt`: Samples negativos para cada pair (usuario, ítem)
- `userFollow.txt`: Relaciones de seguimiento entre usuarios

## Parámetros de Entrenamiento

Parámetros principales configurables en el notebook:

```python
# Hiperparámetros del dataset
BATCH_SIZE_USER = 128
BATCH_SIZE_GROUP = 128
VAL_RATIO_USER = 0.1
VAL_RATIO_GROUP = 0.1

# Hiperparámetros del modelo
EMB_DIM = 64
DROPOUT = 0.1

# Hiperparámetros de entrenamiento
LR = 1e-3
LAMBDA_GROUP = 1.0      # Peso de la pérdida de grupo
LAMBDA_L2 = 1e-4        # Regularización L2
N_EPOCHS = 50
EVAL_EVERY = 1
PATIENCE = 10           # Early stopping

# Optimizador
optimizer = Adam(model.parameters(), lr=LR)
scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
```

## Salida y Checkpoints

### Archivos Generados

- **checkpoints/**: Modelos entrenados (.pt)
- **analysis_output/**: Visualizaciones y resultados
  - Gráficos de evolución de métricas
  - Análisis de rankings
  - Comparativas entre modelos

### Cómo Cargar un Checkpoint

```python
import torch

model = GroupAggregationSR(n_users=n_users, n_items=n_items)
model.load_state_dict(torch.load('checkpoints/mi_modelo.pt'))
model.eval()
```

## Ejemplos de Uso

### Entrenar múltiples modelos

```python
architectures = [
    ('GA_mean_64', {'agg': 'mean'}),
    ('GA_attention_64', {'agg': 'attention'}),
    ('GMLP_64', {'agg': None}),  # Para GMLP
]

for name, config in architectures:
    model = get_model_by_name(name, data, **config)
    history = train(model, loaders, optimizer, n_epochs=50)
    torch.save(model.state_dict(), f'checkpoints/{name}.pt')
```

### Evaluar múltiples modelos en test

```python
from analysis import compare_models_on_test

compare_models_on_test(
    checkpoint_paths=['checkpoints/GA_mean_64.pt', 'checkpoints/GA_attention_64.pt'],
    model_names=['Mean Aggregation', 'Attention Aggregation'],
    data=data,
    loaders=loaders
)
```

## Notas Importantes

- El dataset se divide automáticamente en train/validación/test
- Se usa BPR (Bayesian Personalized Ranking) como función de pérdida
- La selección de best model se basa en Group NDCG@10 en validación
- Se aplica early stopping basado en falta de mejora en validación
- Se usa L2 regularization sobre embeddings para evitar overfitting
- Gradient clipping (max_norm=5.0) para estabilidad del entrenamiento
