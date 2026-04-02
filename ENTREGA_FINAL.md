# Entrega Final

Este proyecto sigue la estructura descrita en el PDF de la actividad: una CNN desde cero, una solución con Transfer Learning y una app final para inferencia con TorchScript.

## Qué enviar

La entrega principal recomendada es el enlace al repositorio con estos archivos:

- `cnn_from_scratch.ipynb` y `cnn_from_scratch.html`
- `transfer_learning.ipynb` y `transfer_learning.html`
- `app.ipynb` y `app.html`
- `checkpoints/original_exported.pt`
- `checkpoints/transfer_exported.pt`
- `PROF_REVIEW.md`

Como respaldo adicional, se puede enviar también el paquete generado con:

```bash
cd home
python src/create_submit_pkg.py
```

Ese script genera un archivo `submission_professor_<fecha>.tar.gz` con la app, notebooks, exportaciones HTML, archivos fuente, modelos TorchScript y recursos estáticos necesarios para la revisión.

## Nota sobre el README original

El `README.md` base del starter de Udacity menciona `landmark.ipynb` y `report.html/report.pdf`. En esta entrega, el proyecto quedó organizado en tres notebooks, que coincide mejor con la guía del PDF:

1. `cnn_from_scratch.ipynb`
2. `transfer_learning.ipynb`
3. `app.ipynb`

Por eso, la revisión debe considerar el conjunto completo de esos tres notebooks y sus exportaciones HTML.

## Qué no enviar

- No incluir el dataset pesado de `landmark_images/`.
- No es necesario incluir checkpoints intermedios de entrenamiento si ya se entregan los modelos exportados con TorchScript.

## GitHub recomendado

La carpeta ideal para usar como raíz del repositorio es `home/`. Ya quedó organizada para GitHub con:

- `README.md` actualizado
- `.gitignore` para excluir dataset, caches y checkpoints intermedios
- notebooks, reportes HTML y modelos exportados listos para revisión

Comandos sugeridos:

```bash
cd home
git init
git add .
git commit -m "Initial submission"
gh repo create classify-landmarks --public --source=. --remote=origin --push
```

Si prefieres que el profe solo lo vea con enlace directo pero no quede público, cambia `--public` por `--private`.

## Demo recomendada para el profesor

Para una prueba rápida de la app, estas imágenes del repositorio dieron buenas predicciones con el modelo exportado:

- `static_images/test/37.Atomium/5ecb74282baee5aa.jpg` -> `37.Atomium` con confianza aproximada de `99.61%`
- `static_images/test/09.Golden_Gate_Bridge/190f3bae17c32c37.jpg` -> `09.Golden_Gate_Bridge` con confianza aproximada de `80.39%`
- `static_images/test/41.Machu_Picchu/4336abf3179202f2.jpg` -> `41.Machu_Picchu` con confianza aproximada de `78.74%`
