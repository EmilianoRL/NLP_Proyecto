# Evaluación Comparativa de Arquitecturas Seq2Seq en Traducción Automática Neuronal (EN → ES)

Proyecto Final Integrador — Procesamiento de Lenguaje Natural (TC3009C), Tecnológico de Monterrey.
Concentración en Inteligencia Artificial Avanzada para la Ciencia de Datos.

## Integrantes

- Diego Octavio Arias Incháustegui (A00838285)
- Emiliano Ruiz López (A01659693)

## Resumen ejecutivo

Se implementaron, entrenaron y evaluaron cuatro arquitecturas para traducción EN a ES sobre exactamente las mismas particiones del corpus Tatoeba/ManyThings (`spa.txt`):

| Modelo | Descripción |
|--------|-------------|
| **A** | BiLSTM Encoder–Decoder con atención de producto punto (desde cero) |
| **B** | Transformer compacto: d_model=128, 4 cabezas, d_ff=512, 2 capas (desde cero) |
| **C** | Transformer base: d_model=512, 8 cabezas, d_ff=2048, 6 capas (desde cero) |
| **D** | Fine-tuning de `Helsinki-NLP/opus-mt-en-es` (preentrenado) |

**Hallazgos principales** (evaluación en test, decodificación greedy en los cuatro):

1. **D es el mejor por un margen amplio** (BLEU 57.62). Aun sin ajuste fino ya alcanza 55.57, el fine-tuning aporta solo ~2 puntos. Casi todo su rendimiento viene del preentrenamiento.
2. **El Transformer compacto (B) supera a la BiLSTM (A)** en BLEU global (32.02 contra 31.00) con un tercio de los parámetros (5.97M contra 17.6M) y 2.5 veces menos tiempo por época. A, sin embargo obtiene mejor perplejidad (9.03 contra 10.03) y mejor BLEU en oraciones largas.
3. **Más capacidad no ayudó al entrenar desde cero.** El Transformer base (C, 64.3M parámetros) es el peor (BLEU 19.97) y el más costoso. Con ~29k pares de entrenamiento sobreajusta: su pérdida de validación toca fondo en la época 17 mientras la de entrenamiento sigue bajando.
4. **Los mapas de atención reflejan la calidad:** A produce alineaciones nítidas y casi diagonales (aunque nítido no implica correcto), B alinea palabras clave pero se difumina en oraciones largas y C muestra atención casi uniforme.

## Auditoría de datos

Partición determinista 80/10/10 con `random.Random(23)`, tras el filtro de complejidad mínima (≥ 8 palabras en inglés, ≤ 120 tokens).

| Partición | Muestras |
|-----------|----------|
| Train | 29,130 |
| Validation | 3,641 |
| Test | 3,642 |

**SHA-256 Test Audit ID:** `dbac04ac5648`

La partición se verifica con un `assert` en el código (`common/data.py`) y se vuelve a comprobar en `06_consolidacion.ipynb`.

Reglas de integridad aplicadas:

- **Cero fuga de datos:** los vocabularios (`eng_word2idx`, `spa_word2idx`) se construyen solo con `train_pairs`. Lo que no esté ahí se mapea a `<unk>` en val y test.
- **Aislamiento de test:** `test_pairs` se usa únicamente en la evaluación final. Épocas (early stopping) y configuraciones se eligieron con la pérdida y el BLEU de **validación**.
- **Normalización simétrica para BLEU:** se aplica la misma función `clean()` (minúsculas y sin acentos ni puntuación) a predicciones y referencias de los cuatro modelos. El BLEU se recalcula de forma independiente en `06_consolidacion.ipynb` a partir de las predicciones guardadas y coincide con el reportado por cada notebook.
- **Corrección posicional:** `PositionalEmbedding` genera una matriz de forma `(1, max_seq_len, d_model)` y se suma sobre `x.size(1)` (`batch_first=True`).

## Resultados en test (Tabla 1)

Todos los modelos se entrenaron y midieron en la misma GPU (Tesla T4), el tiempo por época y latencia son comparables gracias a esto.

| Métrica | A (BiLSTM+Attn) | B (Transf. Comp.) | C (Transf. Base) | D (Fine-Tuning) |
|---|---|---|---|---|
| Corpus BLEU global (sacrebleu) | 31.00 | 32.02 | 19.97 | 57.62 |
| BLEU oraciones medias (8–18 pal., n=3,611) | 31.18 | 32.45 | 20.18 | 57.56 |
| BLEU oraciones largas (>18 pal., n=31) | 23.89 | 17.34 | 9.73 | 58.87 |
| Loss en test | 2.2002 | 2.3055 | 3.0091 | 0.5380 * |
| Perplejidad en test | 9.03 | 10.03 | 20.27 | 1.71 * |
| Parámetros entrenables | 17,645,158 | 5,970,406 | 64,271,718 | 25,486,336 |
| Tiempo / época (s) | 32.5 | 12.9 | 78.5 | 90.5 |
| Latencia (ms/oración) | 9.6 | 34.5 | 100.8 | 83.0 |
| Configuración elegida (por val) | A2 | B2 | C1 | config2 |
| Épocas entrenadas (mejor época) | 25 (25) | 14 (11) | 20 (17) | 4 (3) |

\* La pérdida y la perplejidad de D se miden por subpalabra (tokenizador de Marian), mientras que las de A, B y C son por palabra. No son comparables entre sí.

El tiempo por época de D lo reporta el `Trainer` de Hugging Face e incluye la evaluación en validación de cada época; el de A, B y C solo incluye el entrenamiento.

Referencia adicional: D sin fine-tuning (modelo preentrenado sin entrenar) obtiene BLEU 55.57 global, 55.54 en medias y 56.90 en largas.

La tabla completa se genera en `notebooks/06_consolidacion.ipynb` y se guarda como `tabla1.csv`.

### Curvas de aprendizaje

![Curvas comparativas](figures/curvas_comparativas.png)

| Modelo | Mejor época (val) | Brecha val−train en la mejor | Diagnóstico |
|---|---|---|---|
| A | 25 de 25 | 0.91 | Val casi plana; llegó al tope de 25 épocas sin activar early stopping. Probablemente no convergió del todo. |
| B | 11 de 14 | 1.11 | Val sube después de la época 11 (2.334 a 2.407): sobreajuste claro, early stopping en la 14. |
| C | 17 de 20 | 1.85 | Sobreajuste marcado: la brecha crece hasta 2.22 al final. |
| D | 3 de 4 | 0.10 | Casi sin sobreajuste; val plana. |

En las primeras épocas la pérdida de validación queda por debajo de la de entrenamiento. Esto no es sobreajuste, la pérdida de entrenamiento es un promedio durante la época, con dropout activo.

### Mapas de atención

Figuras en `figures/atencion_modelo{A,B,C}_{1,2}.png`. En A es la atención de producto punto del decoder; en B y C, la cross-attention de la última capa del decoder promediada sobre cabezas. La atención casi uniforme de C debe leerse con cautela porque el promedio sobre cabezas podría ocultar cabezas con alineación.

## Búsqueda de hiperparámetros

La selección de configuración se hizo siempre con BLEU de validación.

| Modelo | Configuraciones exploradas | BLEU val |
|---|---|---|
| A | A1: dropout 0.3, sin weight decay<br>A2: dropout 0.5, wd 1e-5 *<br>A3: 2 capas, dropout 0.5, wd 1e-5 | 25.83<br>30.87<br>27.78 |
| B | B1: lr 1e-4, sin warmup<br>B2: lr 5e-4, warmup 1000 *<br>B3: lr 1e-3, warmup 1000 | 29.15<br>32.21<br>30.95 |
| C | C1: lr 1e-4, sin warmup (la fijada por el enunciado) | — |
| D | sin fine-tuning (referencia)<br>config1: ajuste completo, lr 5e-5, wd 0.01<br>config2: encoder congelado, lr 5e-5, wd 0.01 * | 54.21<br>56.15<br>57.12 |

Comunes: A usa lr 1e-3, 25 épocas máx., paciencia 3 y recorte de gradiente 1.0. B y C usan Adam, paciencia 3 y recorte 1.0 (B con 30 épocas máx., C con 25). D usa warmup del 10 % de los pasos y 4 épocas.

## Limitaciones y consideraciones para interpretar los resultados

- **Búsqueda asimétrica.** A y B exploraron 3 configuraciones, D 2 (más la línea base) y C solo 1. La comparación no es simétrica y C pudo quedar subajustado en hiperparámetros.
- **Una sola corrida por configuración.** No hay semillas múltiples, así que no se estiman intervalos de variación.
- **Topes de épocas.** A (25) y B1 (30) terminaron en el tope de épocas, no por early stopping.
- **Oraciones largas.** Solo hay 31 en test, el BLEU de esa fila puede ser ruidoso.
- **Repetición train/test.** El 15.49 % de las oraciones de test (564) tiene su inglés repetido en train, lo que favorece a los modelos que memorizan.
- **D pudo haber visto datos parecidos.** OPUS incluye datos de Tatoeba, el BLEU alto de la línea base sin fine-tuning apoya esta lectura.
- **Referencias en español de España.** Una variante legítima del modelo (por ejemplo "centavos" en lugar de "céntimos") se penaliza en BLEU.
- **Decodificación greedy** en los cuatro modelos, sin beam search.

## Checkpoints y resultados en Google Drive

Los checkpoints entrenados, las particiones, los resultados y las figuras están en la carpeta compartida [Proyecto_NLP_NMT](https://drive.google.com/drive/folders/1HgxifzBVoT7OmwUR2LRmFLDhRRBuuOow?usp=sharing). Los checkpoints pesan demasiado para GitHub, por eso no están en el repositorio.

Para que los notebooks los encuentren sin volver a entrenar, agregar la carpeta a *Mi unidad* (clic derecho → *Organizar* → *Agregar acceso directo*). Así queda en `MyDrive/Proyecto_NLP_NMT/`, que es la ruta que usan los notebooks.

## Reproducción

### En Google Colab (recomendado)

Usar GPU T4. Todos los notebooks clonan este repositorio, montan Google Drive y guardan lo que comparten entre sí en `MyDrive/Proyecto_NLP_NMT/`.

1. Abrir en Colab (pestaña *GitHub* → `EmilianoRL/NLP_Proyecto`) y ejecutar en este orden:
   1. `01_datos_auditoria.ipynb` — descarga el corpus, aplica el protocolo, imprime el Test Audit ID y genera `data/splits.json` y `data/vocab.json`. Es obligatorio correrlo primero.
   2. `02_modeloA.ipynb`
   3. `03_modeloB.ipynb`
   4. `04_modeloC.ipynb`
   5. `05_modeloD.ipynb`
   6. `06_consolidacion.ipynb` — no entrena: lee los resultados guardados y genera la Tabla 1, las curvas comparativas, los heatmaps y el análisis cualitativo.
2. Cada notebook guarda un checkpoint por época y retoma desde el último si la sesión se desconecta.

Estructura de `MyDrive/Proyecto_NLP_NMT/` tras correr todo:

```
data/                       splits.json, vocab.json
results/                    modelo{A,B,C,D}.json, modeloD_sin_finetuning.json, tabla1.csv, ...
figures/                    curvas_*.png, atencion_modelo*.png, curvas_comparativas.png
modelo{A,B,C}_<cfg>.pt      checkpoints y modelo*_history.json (pérdidas por época)
modeloD/                    runs de fine-tuning (config1, config2)
```

### Local

```bash
git clone https://github.com/EmilianoRL/NLP_Proyecto.git
cd NLP_Proyecto
pip install -r requirements.txt
jupyter notebook
```

Fuera de Colab, las salidas se guardan en `./outputs/`. Se recomienda GPU; en CPU el entrenamiento de C no es práctico.

## Estructura del repositorio

```
common/
  data.py              descarga del corpus, protocolo 80/10/10 y verificación del Test Audit ID
  preprocess.py        clean(): minúsculas, sin acentos, sin puntuación (también normaliza el BLEU)
  vocab.py             vocabularios construidos solo con train (<unk> para lo demás)
  datasets.py          Dataset y collate_fn (truncado a 128, padding_idx=0)
  checkpoint.py        guardado, recarga y reanudación de checkpoints
  metrics.py           BLEU global y por longitud (sacrebleu), perplejidad, latencia
  model_a.py           Modelo A: encoder BiLSTM + decoder LSTM con atención de producto punto
  model_transformer.py Modelos B y C: Transformer encoder–decoder (PositionalEmbedding corregido)
notebooks/
  01_datos_auditoria.ipynb   partición, Test Audit ID, exploración y vocabularios
  02_modeloA.ipynb           BiLSTM + atención
  03_modeloB.ipynb           Transformer compacto
  04_modeloC.ipynb           Transformer base
  05_modeloD.ipynb           fine-tuning de Helsinki-NLP/opus-mt-en-es
  06_consolidacion.ipynb     Tabla 1, curvas, heatmaps y análisis cualitativo
figures/                     figuras finales del reporte
requirements.txt
```