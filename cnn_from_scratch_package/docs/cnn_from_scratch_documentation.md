# Documentación de trabajo: `cnn_from_scratch.ipynb`

## 1) Objetivo del notebook
Implementar y entrenar una CNN desde cero para clasificación de landmarks (50 clases), validar su desempeño, exportar un predictor con TorchScript y recargarlo para inferencia.

---

## 2) Entorno y preparación

### Entorno Python usado
- Entorno virtual del proyecto: `.venv` (Python 3.12.3)
- Kernel Jupyter configurado para el proyecto y pruebas con GPU.

### Dependencias
Se actualizaron dependencias para compatibilidad moderna (Python 3.12), porque el `requirements.txt` original tenía versiones antiguas que fallaban al instalar (ej. `opencv-python-headless==4.5.3.56`).

Archivo afectado:
- `home/requirements.txt`

---

## 3) Cambios implementados en código fuente (`home/src`)

## `data.py`
- Se completaron transformaciones y dataloaders.
- Se añadieron funciones modulares:
  - `get_train_transforms()`
  - `get_test_transforms()`
- Preprocesamiento:
  - Train: `Resize(256)`, `RandomCrop(224)`, `RandomHorizontalFlip`, `ToTensor`, `Normalize(ImageNet)`
  - Valid/Test: `Resize(256)`, `CenterCrop(224)`, `ToTensor`, `Normalize(ImageNet)`
- Se implementó split train/valid usando `SubsetRandomSampler`.
- `pin_memory=True` en loaders para mejorar performance en GPU.
- Soporte para `num_workers=-1` (usa todos los CPUs disponibles).
- Compatibilidad PyTorch nueva para tests legacy:
  - Se añadió shim para soportar `dataiter.next()` en lugar de `next(dataiter)`.
- Se completó `visualize_one_batch`.

## `model.py`
- Se definió arquitectura CNN (versión mejorada):
  - Bloques convolucionales con `BatchNorm2d` + `ReLU`
  - Canales progresivos `32 -> 64 -> 128 -> 256`
  - `MaxPool2d` para reducción espacial
  - `AdaptiveAvgPool2d((1,1))`
  - Clasificador:
    - `Flatten`
    - `Dropout`
    - `Linear(256, 512)`
    - `ReLU`
    - `Dropout`
    - `Linear(512, num_classes)`

## `optimization.py`
- `get_loss()` con `CrossEntropyLoss`.
- `get_optimizer()` implementado para:
  - `SGD`
  - `Adam`
- Ajuste aplicado: `momentum` default de `0.5` a `0.9`.

## `train.py`
- Se completaron:
  - `train_one_epoch`
  - `valid_one_epoch`
  - `one_epoch_test`
  - scheduler con `ReduceLROnPlateau`
- Guardado del mejor checkpoint:
  - Antes: solo guardaba con mejora >1%
  - Ahora: guarda ante **cualquier mejora** de `valid_loss`

## `transfer.py`
- Se congelan parámetros del backbone.
- Se reemplaza capa final `fc` por `Linear(..., n_classes)`.

## `predictor.py`
- Se completó `forward`:
  - aplicar transforms
  - ejecutar modelo
  - aplicar `softmax(dim=1)`

---

## 4) Ajustes en `cnn_from_scratch.ipynb`

Se completaron celdas clave del flujo:

### Hiperparámetros (celda de configuración)
Configuración usada en la última corrida planificada:
- `batch_size = 32`
- `valid_size = 0.2`
- `num_epochs = 35`
- `num_classes = 50`
- `dropout = 0.3`
- `learning_rate = 0.0007`
- `opt = 'adam'`
- `weight_decay = 1e-4`

### Celda de entrenamiento
Se completó con:
- construcción de `data_loaders`
- instanciación de `MyModel`
- creación de `optimizer` y `loss`
- `optimize(...)` con checkpoint dedicado:
  - `save_path="checkpoints/best_val_loss_try3.pt"`

### Evaluación (Step 6)
Se completó carga de pesos y test:
- `model.load_state_dict(torch.load("checkpoints/best_val_loss_try3.pt", map_location="cpu"))`
- `one_epoch_test(...)`

### Exportación TorchScript
Se completó:
- carga del checkpoint
- creación de `Predictor`
- `scripted_predictor = torch.jit.script(predictor)`
- guardado:
  - `checkpoints/original_exported.pt`

### Recarga del modelo exportado
Se completó:
- `model_reloaded = torch.jit.load("checkpoints/original_exported.pt", map_location="cpu")`

---

## 5) Preguntas del notebook (respuestas)

## Pregunta de preprocesamiento
- Se dejó respuesta en español explicando:
  - resizing + crop
  - tamaño de entrada `224x224`
  - augmentación usada (`RandomCrop`, `RandomHorizontalFlip`)

## Pregunta de arquitectura
- Se actualizó para reflejar la arquitectura final con:
  - bloques más profundos
  - `BatchNorm`
  - clasificador con capa intermedia

---

## 6) Problemas encontrados y solución aplicada

1. **Kernel Jupyter quedaba en "Connecting"**
   - Se validó kernel funcional fuera del IDE.
   - Se creó configuración alternativa de kernel para estabilizar conexión.

2. **Instalación fallida de dependencias antiguas**
   - Causa: `requirements.txt` con versiones incompatibles para Python 3.12.
   - Solución: actualizar versiones.

3. **`setup_env()` tardando demasiado / sin avance**
   - Causa habitual: descarga dataset (2GB+) + cálculo `mean/std`.
   - Solución: verificar ruta, ejecución en terminal y esperar generación de `mean_and_std.pt`.

4. **Tests de `data.py` fallaban por `.next()`**
   - Causa: API iterator en PyTorch moderno.
   - Solución: shim de compatibilidad para tests legacy.

5. **`NameError: optimizer_name`**
   - Causa: variable real del notebook era `opt`.
   - Solución: usar `optimizer=opt` en `get_optimizer`.

6. **Degradación de accuracy entre corridas**
   - Causa: sobrescritura de checkpoints (`best_val_loss.pt`).
   - Solución: usar nombres versionados (`best_val_loss_try3.pt`, `try4`, etc.).

---

## 7) Resultados registrados durante el proceso

Resultados observados en diferentes corridas:
- ~2% (modelo no aprendiendo / configuración inicial deficiente)
- 46% (mejor corrida intermedia)
- 36% (degradación por corrida posterior)
- 44% (`best_val_loss_try3.pt` en la última evaluación registrada)

Estado: mejora clara respecto al azar (2%), pero aún por debajo del objetivo ideal de 50% en la última corrida.

---

## 8) Recomendaciones para continuar

1. Mantener checkpoints por experimento:
   - `best_val_loss_try5.pt`, `try6`, etc.
2. Probar 1 variable por experimento:
   - primero `num_epochs` (35 -> 45)
   - luego `learning_rate` (0.0007 -> 0.0005)
3. No sobrescribir `original_exported.pt` hasta confirmar mejor checkpoint.
4. Registrar por corrida:
   - hiperparámetros
   - mejor `valid_loss`
   - `test_accuracy`

---

## 9) Archivos principales tocados
- `home/requirements.txt`
- `home/src/data.py`
- `home/src/model.py`
- `home/src/optimization.py`
- `home/src/train.py`
- `home/src/transfer.py`
- `home/src/predictor.py`
- `home/cnn_from_scratch.ipynb`

