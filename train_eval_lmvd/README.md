# Entrenamiento local de MMFformer con LMVD

Ejecuta los comandos desde la raíz del repositorio. El entrenamiento inicia con pesos aleatorios, usa fusión tardía (`lt`) y guarda en disco el historial, los checkpoints y las métricas.

## 1. Entorno

Usa Python 3.11 o 3.12. En macOS o Linux, crea un entorno virtual e instala las dependencias.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r train_eval_lmvd/requirements.txt
```

En Windows puedes activar el entorno desde PowerShell con `.venv\Scripts\Activate.ps1`. Para usar una GPU NVIDIA, instala una versión de PyTorch compatible con CUDA y el controlador de tu equipo. [Instalación de PyTorch](https://pytorch.org/get-started/locally/)

## 2. Preparar LMVD

Descarga y descomprime `LMVD_Feature.zip`. El archivo comprimido ocupa aproximadamente 16 GB. Usa como `--data` el directorio que contiene directamente `Audio_feature/` y `Video_feature/`. Si el ZIP crea una carpeta intermedia, apunta a esa carpeta. En los ejemplos se usa `dataset/`. [LMVD en Figshare](https://figshare.com/articles/dataset/LMVD/25698351)

```text
dataset/
├── Audio_feature/     # Características de audio en .npy
└── Video_feature/     # Características faciales en .csv
```

```bash
python -m datasets_process.prepare_lmvd --data dataset --workers 4
```

`prepare_lmvd.py` valida los pares de audio y video. Llama a `extract_features_single()` de `lmvd_extract_npy.py` para seleccionar un fotograma cada 30, estandarizar sus 136 coordenadas faciales y guardar los arreglos en `dataset/lmvd/visual/`. Usa `build_lmvd_labels()` de `lmvd_prepare_labels.py` para generar las particiones fijas con semilla 42 y escribir el manifiesto en `dataset/lmvd/lmvd_labels.csv`.

| Partición | Muestras | Muestras con etiqueta `depression` |
| --- | ---: | ---: |
| `train` | 1,275 | 635 |
| `valid` | 181 | 90 |
| `test` | 367 | 183 |

`read_manifest()` comprueba los identificadores, las etiquetas y los tamaños de las particiones. Durante el entrenamiento, `PreparedLMVD` carga ambas modalidades y las recorta a la longitud común. `collate()` rellena las secuencias dentro de cada lote y genera la máscara que recibe el modelo.

## 3. Probar y entrenar

Comprueba primero que el modelo puede procesar un microlote de entrenamiento, calcular gradientes y procesar un microlote de validación. La comprobación escribe `smoke.json` y termina antes de evaluar `test`.

```bash
python -m train_eval_lmvd.train_local \
  --data dataset --output runs/lmvd-smoke \
  --device auto --micro-batch-size 1 --smoke-test
```

Para entrenar desde cero, usa un directorio de salida sin checkpoints de una corrida anterior.

```bash
python -m train_eval_lmvd.train_local \
  --data dataset --output runs/lmvd \
  --device auto --epochs 225 --batch-size 16 --micro-batch-size 2
```

- `--device auto` elige CUDA, MPS en un Mac compatible o CPU, en ese orden. Fija el dispositivo con `--device cuda`, `--device mps` o `--device cpu`.
- `--precision auto` usa BF16 si CUDA ofrece soporte nativo y FP32 en los demás casos. Puedes fijar `--precision fp32` explícitamente.
- `--batch-size` es el tamaño de lote efectivo y debe ser múltiplo de `--micro-batch-size`. Si falta memoria, reduce el microlote a 1. El `train_epoch()` compartido en `train_eval/train_val.py` acumula los gradientes antes de cada actualización.
- `--workers` controla los procesos que cargan datos y por defecto vale `0`. La semilla de entrenamiento es `2025` por defecto.

El flujo local comparte el recorrido de lotes de validación con el evaluador original y calcula la pérdida de validación al final de cada época. El entrenamiento selecciona el checkpoint con mayor F1 macro de validación y desempata por menor pérdida. Al completar la última época configurada, carga el mejor checkpoint y calcula las métricas en `test`.

## 4. Pausar y reanudar

Para programar una pausa después de la época 10, inicia la corrida con `--stop-after-epoch 10`. El comando guarda el checkpoint y deja pendiente la evaluación final.

```bash
python -m train_eval_lmvd.train_local \
  --data dataset --output runs/lmvd \
  --device auto --epochs 225 --batch-size 16 --micro-batch-size 2 \
  --stop-after-epoch 10
```

Repite la configuración y añade `--resume`. El comando restaura los pesos y el optimizador desde `last.pt`. Si omites `--stop-after-epoch` en la reanudación, continúa hasta la última época configurada.

```bash
python -m train_eval_lmvd.train_local \
  --data dataset --output runs/lmvd \
  --device auto --epochs 225 --batch-size 16 --micro-batch-size 2 \
  --resume
```

Conserva el manifiesto, el número total de épocas, los tamaños de lote, la semilla y los demás hiperparámetros al reanudar. El directorio de salida contiene `last.pt`, `best_model.pt`, su alias `best.pt` e `history.csv`. Al terminar, también contiene `metrics.json`.

## 5. Evaluar un checkpoint

`evaluate_lmvd.py` usa la partición `test` y escribe un JSON con la pérdida, la exactitud, la precisión, el recall, el F1 macro y la matriz de confusión. `--history` permite comprobar que los pesos corresponden a la mejor época de validación. La matriz usa filas reales y columnas predichas en el orden `normal`, `depression`.

```bash
python -m train_eval_lmvd.evaluate_lmvd \
  --data dataset --weights runs/lmvd/best_model.pt \
  --history runs/lmvd/history.csv --output runs/lmvd/test_metrics.json \
  --device auto
```

Para ver todas las opciones, agrega `--help` al módulo correspondiente. Las pruebas automatizadas se ejecutan con este comando.

```bash
python -m unittest discover -s train_eval_lmvd/tests -v
```
