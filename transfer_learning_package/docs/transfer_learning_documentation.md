# Documentación de trabajo: `transfer_learning.ipynb`

> Nota para revisión académica integral (incluyendo Punto 3/app):
> consultar también `home/PROF_REVIEW.md`.

## 1) Objetivo del notebook
Implementar clasificación de landmarks con **Transfer Learning** usando un backbone preentrenado de `torchvision`, entrenar la cabeza de clasificación, evaluar en test y exportar el predictor con TorchScript.

---

## 2) Estado del notebook revisado

Notebook analizado:
- `home/transfer_learning.ipynb`

### Celdas clave detectadas
- `CELL 7`: entrenamiento de modelo transfer (`get_model_transfer_learning`, `optimize`)
- `CELL 8`: pregunta teórica sobre arquitectura final
- `CELL 9`: respuesta (vacía en el archivo revisado)
- `CELL 12`: carga de checkpoint + test (`one_epoch_test`)
- `CELL 14`: exportación a TorchScript (`transfer_exported.pt`)
- `CELL 15`: recarga del modelo exportado + `predictor_test` + matriz de confusión

### Observación importante
En el archivo actual, las celdas no tenían outputs persistidos guardados (sin ejecución almacenada en JSON), aunque durante la sesión sí se reportó error de incompatibilidad de pesos.

---

## 3) Implementación actual en `src/transfer.py`

Función principal:
- `get_model_transfer_learning(model_name="resnet18", n_classes=50)`

Comportamiento implementado:
1. Carga arquitectura de `torchvision.models` con `pretrained=True`.
2. Congela parámetros del backbone (`requires_grad=False`).
3. Reemplaza `fc` por `nn.Linear(num_ftrs, n_classes)`.

Esto es funcional para fine-tuning de la última capa, pero puede mejorarse para alinearse con API moderna y con el requerimiento de una cabeza más rica (lineal + ReLU + dropout + salida).

---

## 4) Problema principal encontrado en ejecución

Error observado en sesión:
- `RuntimeError` al hacer `load_state_dict` en `CELL 12`.

Causa raíz:
- El checkpoint `checkpoints/model_transfer.pt` fue entrenado con una arquitectura (ResNet50) y luego se intentó cargar en otra (ResNet18).

Síntomas:
- `Unexpected key(s) in state_dict`
- `size mismatch ...`

Regla práctica:
- Un checkpoint solo puede cargarse en **la misma arquitectura** (mismo backbone y misma cabeza).

Corrección aplicada recomendada:
- Si entrenaste con `resnet50`, cargar con:
  - `get_model_transfer_learning("resnet50", n_classes=num_classes)`

---

## 5) Decisiones técnicas recomendadas para este notebook

## Selección de backbone
- Recomendado: **ResNet50**
- Motivo: mejor capacidad de representación para landmarks y buen comportamiento en transfer learning frente a una red entrenada desde cero.

## Coherencia de datos
- Mantener transforms tipo ImageNet del paso anterior:
  - `Resize(256)` + crop a `224`
  - normalización ImageNet

## Entrenamiento
- Entrenar solo parámetros con `requires_grad=True`.
- Usar Adam para la cabeza nueva.

## Exportación
- Exportar con `torch.jit.script` usando modelo en CPU para evitar problemas de dispositivo.

---

## 6) Estado de artefactos en `checkpoints/`

Se observaron estos archivos:
- `model_transfer.pt` (~91MB)
- `transfer_exported.pt` (~91MB)

Esto indica que el flujo de entrenamiento/export se alcanzó al menos una vez.

---

## 7) Respuesta sugerida para la pregunta del notebook (CELL 8/9)

Texto recomendado (resumen):
- Se seleccionó ResNet50 preentrenada en ImageNet.
- Se congeló el backbone para usarlo como extractor de características.
- Se reemplazó la cabeza final para 50 clases.
- Se entrenó solo la nueva cabeza con Adam.
- Esta arquitectura es adecuada porque reduce costo de entrenamiento y mejora desempeño frente a entrenar desde cero.

---

## 8) Checklist de validación para cerrar el notebook

1. `CELL 7` entrena sin errores y guarda `checkpoints/model_transfer.pt`.
2. `CELL 12` carga checkpoint con la misma arquitectura usada en entrenamiento.
3. `CELL 14` exporta `checkpoints/transfer_exported.pt`.
4. `CELL 15` recarga y ejecuta `predictor_test`.
5. Completar `CELL 9` con respuesta final de arquitectura.

---

## 9) Siguientes mejoras sugeridas

1. Migrar `pretrained=True` a API moderna:
   - `weights=models.ResNet50_Weights.DEFAULT`
2. Usar cabeza más expresiva:
   - `Linear -> ReLU -> Dropout(0.2) -> Linear`
3. Versionar checkpoints por arquitectura:
   - `model_transfer_resnet50.pt`
   - `model_transfer_resnet18.pt`
4. Guardar métricas por experimento (lr, epochs, test accuracy) para comparación objetiva.
