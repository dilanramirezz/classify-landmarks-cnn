# Guía de Revisión para Profesor

Este documento resume cómo ejecutar y validar rápidamente la app del Punto 3 del proyecto usando Voila.

## 1. Objetivo de la revisión

Verificar que el proyecto:

1. Carga un modelo exportado con TorchScript (`.pt`).
2. Permite subir una imagen de un monumento.
3. Ejecuta inferencia y muestra predicción con su confianza.

## 2. Archivos clave

- App interactiva: `app.ipynb`
- Modelo exportado principal: `checkpoints/transfer_exported.pt`
- Modelo exportado alterno: `checkpoints/original_exported.pt`
- Lógica de predictor: `src/predictor.py`

## 3. Preparación rápida

Desde la carpeta `home` del proyecto:

```bash
python -m pip install -r requirements.txt
python -m pip install voila jupyterlab nbconvert
```

## 4. Ejecución rápida con Voila

Desde terminal:

```bash
cd home
python -m voila app.ipynb --strip_sources=True --show_tracebacks=True --no-browser
```

Luego abrir en navegador la URL que imprima Voila, por ejemplo:

- `http://localhost:8867/`
- `http://localhost:8870/`
- `http://localhost:8871/`

El puerto puede variar si ya hay otro proceso corriendo.

## 5. Qué debe observar el profesor

1. Interfaz con botón `Subir imagen`.
2. Vista previa de la imagen cargada.
3. Texto final con formato:
   - `Predicción: <Clase> | Confianza: <Porcentaje>%`

## 6. Imágenes sugeridas para la demo

Las siguientes imágenes del repositorio ya fueron verificadas con el modelo exportado:

- `static_images/test/37.Atomium/5ecb74282baee5aa.jpg` -> `37.Atomium` con confianza aproximada de `99.61%`
- `static_images/test/09.Golden_Gate_Bridge/190f3bae17c32c37.jpg` -> `09.Golden_Gate_Bridge` con confianza aproximada de `80.39%`
- `static_images/test/24.Soreq_Cave/18dbbad48a83a742.jpg` -> `24.Soreq_Cave` con confianza aproximada de `71.63%`
- `static_images/test/41.Machu_Picchu/4336abf3179202f2.jpg` -> `41.Machu_Picchu` con confianza aproximada de `78.74%`

## 7. Criterio de cumplimiento del Punto 3

Se considera cumplido si:

1. La app usa un modelo TorchScript mediante `torch.jit.load`.
2. La predicción se actualiza al subir imagen o con el botón de respaldo `Clasificar`.
3. La interfaz funciona bajo Voila sin mostrar el código fuente.

## 8. Solución de problemas rápida

Si un puerto está ocupado:

```bash
python -m voila app.ipynb --strip_sources=True --show_tracebacks=True --no-browser --port=8875
```

Si no actualiza la predicción al subir:

1. Reintentar con otra imagen.
2. Hacer clic en `Clasificar`.

## 9. Evidencia adicional en el repositorio

Se incluyen exportaciones HTML y paquetes de entrega generados, por ejemplo:

- `app.html`
- `transfer_learning.html`
- `cnn_from_scratch.html`
- `submission_professor_*.tar.gz`
