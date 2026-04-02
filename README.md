# Classify Landmarks

Proyecto de Deep Learning para clasificar monumentos y lugares emblemáticos a partir de imágenes. La entrega está organizada en tres partes:

1. CNN desde cero
2. Transfer Learning
3. App final de inferencia con TorchScript y Voila

## Estructura del repositorio

```text
.
├── app.ipynb
├── app.html
├── cnn_from_scratch.ipynb
├── cnn_from_scratch.html
├── transfer_learning.ipynb
├── transfer_learning.html
├── checkpoints/
│   ├── original_exported.pt
│   └── transfer_exported.pt
├── src/
│   ├── data.py
│   ├── helpers.py
│   ├── model.py
│   ├── optimization.py
│   ├── predictor.py
│   ├── train.py
│   └── transfer.py
├── static_images/
├── PROF_REVIEW.md
├── ENTREGA_FINAL.md
└── requirements.txt
```

## Notebooks principales

- `cnn_from_scratch.ipynb`: entrenamiento y análisis de una CNN construida desde cero.
- `transfer_learning.ipynb`: entrenamiento y evaluación de un modelo con transferencia.
- `app.ipynb`: app interactiva para cargar una imagen y predecir el landmark.

## Modelos incluidos

- `checkpoints/original_exported.pt`: modelo exportado de la CNN desde cero.
- `checkpoints/transfer_exported.pt`: mejor modelo exportado para usar en la app.

No se incluye el dataset completo en GitHub para mantener el repositorio liviano.

## Ejecución rápida

Instalar dependencias:

```bash
python -m pip install -r requirements.txt
```

Lanzar la app con Voila:

```bash
python -m pip install voila jupyterlab nbconvert
python -m voila app.ipynb --strip_sources=True --show_tracebacks=True
```

## Revisión del profesor

La guía corta para validar la app está en:

- `PROF_REVIEW.md`

La nota de entrega y qué archivos enviar está en:

- `ENTREGA_FINAL.md`

## Archivos que no deben subirse

Este repositorio está preparado para subirlo a GitHub sin:

- `landmark_images/`
- checkpoints intermedios de entrenamiento
- archivos temporales, caches y paquetes `.tar.gz`

## Subida a GitHub

La forma recomendada es usar esta carpeta como raíz del repo:

```bash
cd home
git init
git add .
git commit -m "Initial submission"
```

Luego puedes crear el repo remoto y subirlo con `gh`:

```bash
gh repo create classify-landmarks --public --source=. --remote=origin --push
```

Si lo prefieres privado:

```bash
gh repo create classify-landmarks --private --source=. --remote=origin --push
```
