# Plan: tk9 — ТК 9 (ПР5) многослойный персептрон notebook + PDF

## Context

The repo generates each "Текущий контроль" as a Python build script (`tk*/scripts/build_tk*_solution.py`) that emits an `.ipynb` via `utils/shared.py` helpers, executes it with `jupyter nbconvert --execute`, then exports a PDF via `utils/export_pdf.py` (Fira Code for code, STIX-Web for math). The new sources are two zips in `tk9/sources/`: `Текущий контроль 5.zip` (workbook `s5_1.ipynb` + `img/*.png`) and `Многослойный_персептрон_+_обратное_распространение_ошибки.zip` (reference lecture HTML). The source workbook has sparse explanations; per established convention the new notebook must define every term at first introduction (fixed prose, either `термин - это ...` or `термином ... называют ...` — NO randomness; the random helper was deliberately removed earlier), give every graph a title plus at least a second descriptive sentence, and produce the final PDF `tk9/pdf/ТК_9_Валекжанин.pdf`. Title choice (user decision): `# ТК 9 (ПР5): многослойный персептрон и обратное распространение ошибки`, notebook file `Текущий контроль 5 - решение.ipynb`.

## Approach

### 1. Extract sources and set up tk9 tree

- `unzip` FAILS on both zips ("End-of-central-directory signature not found") even though they are complete — use Python instead:
  `uv run python -c "import zipfile; zipfile.ZipFile('tk9/sources/Текущий контроль 5.zip').extractall('/tmp/tk9x')"` (already proven to work this session).
- Copy `Текущий контроль 5_1/img/*.png` (7 files: Act.png, back.png, back1.png, back2.png, Layer.png, Linear.png, Neuron.png) into `tk9/sources/img/`. Skip `.ipynb_checkpoints` and the raw `s5_1.ipynb` (content is reproduced in the build script).
- Do NOT extract the lecture zip into the repo — it is reference material only; it stays as-is in `tk9/sources/`.

### 2. Add torch dependency

- `pyproject.toml` dependencies: add `"torch>=2.0"`. (`scikit-learn` already present for `make_regression`.) Then `uv sync` so `uv run` resolves torch. If `uv sync` is undesirable, `uv run --with torch` works too — prefer editing pyproject since the notebook is a permanent artifact.

### 3. Build script `tk9/scripts/build_tk5_solution.py`

Follow the exact structure of `tk7-8/scripts/build_tk4_solution.py`: `sys.path.insert` three levels up, `from utils.shared import cells, code, md`, `nb = nbf.v4.new_notebook()`, sequential `md(...)`/`code(...)` calls, metadata + `nbf.write(nb, out)` where `out = sys.argv[1] if len(sys.argv) > 1 else "Текущий контроль 5 - решение.ipynb"`. All markdown is fixed prose (no f-strings, no helpers).

Reproduce the workbook's computational flow (same classes, same data, same hyperparameters `lr=0.1`, 100 epochs / 2001 epochs), with these deliberate fixes and enrichments:

- **Case fix**: source markdown references `img/neuron.png` / `img/Act.png` but files are `Neuron.png`/`Act.png`; reference actual filenames via `sources/img/Neuron.png` etc. (no symlinks — notebook runs from `tk9/`).
- **Replace external images with LaTeX** (export pipeline renders `$...$` via MathJax+STIX; external wikimedia/ibb.co URLs are unreliable offline):
  - ReLU formula → `$f(x) = \max(0, x)$`
  - softmax formula → `$\mathrm{softmax}(z_i) = \dfrac{e^{z_i}}{\sum_j e^{z_j}}$`
  - MSE formula → `$\mathrm{MSE} = \dfrac{1}{n}\sum_i (y_i - \hat{y}_i)^2$`
  - Categorical Cross-Entropy → `$L = -\dfrac{1}{n}\sum_i \log \hat{y}_{i, y_i}$`
  These replace the four `<img src="https://...">` tags in the "Функции активации" and "Функции потерь" markdown cells.
- **Latent bug fixes in class code** (keep signatures identical):
  - `MSELoss.forward(self, y_pred, y_true)` in the loss-functions section: body uses global `out` — change to `torch.mean(torch.pow(y_pred - y_true, 2))`.
  - Batch-`Neuron.forward(self, inputs)`: returns `X @ self.weights.T + self.bias` using global X — change to `inputs @ self.weights.T + self.bias`.
  - `Activation_Linear.forward` is missing `return self.output` — add it.
- **Cell 33 `Loss.backward` and one-sample SGD loop**: keep as in source, but after the loop add a plot cell: `plt.plot(losses); plt.title('Сходимость SGD: значение потерь MSE по шагам обучения'); plt.xlabel('шаг обучения'); plt.ylabel('MSE'); plt.show()` — the source accumulates `losses` and never plots them. This is the first graph; it gets a title and the markdown above it gets a second sentence describing what convergence looks like.
- Final approximation figure** (source cell 50): add `fig.suptitle('Аппроксимация параболы сетью 1-10-1 по мере обучения (снимки каждые 200 эпох)')` to the subplots loop cell; markdown describes: scatter = исходные точки $y=x^2$+шум, зелёная линия = предсказание сети; по мере эпох ломаная ReLU-аппроксимация приближается к параболе.

### 4. Dataset for training the model (user decision: breast cancer)

- The trained end-to-end model uses `sklearn.datasets.load_breast_cancer` (569 samples, 30 numeric features, no missing values, binary target; loaded via `sklearn.datasets`, no files, no network, no preprocessing).
- New final training section: full MLP from the notebook's own `Dense`/`Activation_ReLU`/`CategoricalCrossentropyLoss` classes — architecture `Dense(30, 16)` → ReLU → `Dense(16, 2)` → Softmax, CCE loss, manual SGD with `lr=0.05` for 200 epochs on a 70/30 `train_test_split(random_state=42)`; track validation loss and accuracy per epoch and plot both (titled, with 2-sentence markdown description). Report final train/test accuracy in Выводы (~0.95+ expected).
- The earlier single-neuron SGD regression demos keep `make_regression` (synthetic, clean by construction, matches the source pedagogy; not "the model").

### 5. Definitions (fixed prose, first-introduction order)

Each definition is one sentence in `- это` or `... называют` form (pick whichever reads naturally; both forms must appear, as in tk5-6/tk7-8). Exact list:

- Заголовок: `Нейрон - это базовый вычислительный элемент сети, который суммирует входные сигналы, взвешенные по весам связей, и добавляет смещение.`
- Веса и смещение (bias): `Веса - это коэффициенты связей, определяющие вклад каждого входа в выход нейрона; смещением (bias) называют добавочный параметр, сдвигающий суммарный сигнал независимо от входов.`
- Слой: `Слоем называют группу нейронов, получающих одни и те же входы и выдающих вектор выходов.`
- Batch: `Батчем (batch, партия) называют матрицу из нескольких примеров, обрабатываемых слоем за одно матричное умножение.`
- Функция активации: `Функция активации - это нелинейное преобразование выхода нейрона, без которого сеть сводится к одной линейной операции.` (define before ReLU/softmax)
- ReLU: `ReLU - это функция активации $f(x)=\max(0,x)$, обнуляющая отрицательные входы.`
- Softmax: `Softmax - это функция активации, преобразующая вектор произвольных чисел в распределение вероятностей по классам.`
- Функция потерь: `Функция потерь - это скалярная мера расхождения между предсказанием модели и истинным ответом, минимизируемая при обучении.`
- MSE: `Среднеквадратичная ошибка (MSE) - это функция потерь, равная среднему квадрату разности предсказаний и истинных значений.`
- Категориальная кросс-энтропия: `Категориальная кросс-энтропия - это функция потерь, равная среднему отрицательному логарифму вероятности, которую модель присвоила правильному классу.`
- Градиентный спуск: `Градиентный спуск - это итерационный метод оптимизации, на каждом шаге сдвигающий параметры против градиента функции потерь.`
- Стохастический/пакетный вариант + эпоха + learning rate: `Стохастическим градиентным спуском (SGD) называют шаг спуска по оценке градиента на одном примере или малом батче; эпохой называют один проход по всей обучающей выборке; скоростью обучения (learning rate, lr) называют множитель шага, определяющий величину изменения весов за итерацию.`
- Граф вычислений: `Графом вычислений называют представление вычисления выхода сети и её производных как последовательности элементарных операций.`
- Обратное распространение ошибки: `Обратным распространением ошибки (backpropagation) называют применение правила дифференцирования сложной функции в обратном порядке — от функции потерь к входам — для вычисления градиентов по всем параметрам сети.`
- Полносвязный слой (Dense): `Полносвязным слоем (Dense) называют слой, в котором каждый нейрон связан со всеми входами.`

Every markdown section that precedes a figure also gets a second sentence describing the figure (axes, how to read it) — same style as tk5-6/tk7-8.

### 6. Rebuild, execute, export, rename

From repo root (same pipeline as prior TKs):
1. `uv run python tk9/scripts/build_tk5_solution.py "tk9/Текущий контроль 5 - решение.ipynb"`
2. `cd tk9 && uv run jupyter nbconvert --to notebook --execute --inplace "Текущий контроль 5 - решение.ipynb"` (runs from `tk9/` so `sources/img/*.png` resolve)
3. `uv run python utils/export_pdf.py "tk9/Текущий контроль 5 - решение.ipynb" --out-dir tk9/pdf`
4. `mv 'tk9/pdf/Текущий контроль 5 - решение.pdf' 'tk9/pdf/ТК_9_Валекжанин.pdf'`
5. Verify no errors in executed notebook streams (`jq` or python check of `.cells[].outputs` for `ename`).

## Critical files & anchors

- `tk7-8/scripts/build_tk4_solution.py` — template for the new build script (structure, metadata, argv output).
- `/tmp/tk9x/tk5/Текущий контроль 5_1/s5_1.ipynb` — source workbook (extracted this session; re-extract per step 1 if gone). Implementer copies content, not the file.
- `utils/export_pdf.py` — PDF exporter; math via MathJax must be kept (already configured for STIX-Web + Fira Code).
- `pyproject.toml` — add `torch`.
- `tk9/sources/img/` — 7 schematic PNGs (Neuron/Layer/Linear/Act/back/back1/back2) referenced by markdown.

## Verification

1. `pdftotext 'tk9/pdf/ТК_9_Валекжанин.pdf' /tmp/t9.txt && awk '/ - это |называют/' /tmp/t9.txt` — prints every definition line above (≥16 hits).
2. `awk '/plt.title|suptitle/' tk9/scripts/build_tk5_solution.py` — both graphs titled.
3. Render pages: `pdftoppm -png -r 70 'tk9/pdf/ТК_9_Валекжанин.pdf' /tmp/v9` then view the ReLU/softmax-formula page and the two figure pages — confirm formulas render in STIX (not raw `$...$` text), Fira Code in code cells, schematic PNGs visible.
4. Executed-notebook check: all code cells have no `ename` in outputs; `neuron.weights` close to `coef` (printed), final loss < initial loss in the training loops; breast-cancer MLP final test accuracy ≥ 0.90 printed in Выводы.
5. If the exporter fails to embed local `<img src="sources/img/...">` (blank image area in render), fallback: convert those markdown images to code cells using `matplotlib.image.imread` + `plt.imshow` + `plt.title` + `plt.axis('off')` + `plt.show()` and re-export — same visible result.

## Assumptions & contingencies

- Naming fixed by user: title `ТК 9 (ПР5)`, PDF `ТК_9_Валекжанин.pdf`.
- Training dataset fixed by user: `load_breast_cancer` (clean, no preprocessing); digits/iris rejected in favor of it.
- The lecture zip is reference-only, not part of the deliverable.
- `make_regression` is called without `random_state` in the source; keep as-is (values differ per run but structure/conclusions identical). If reproducibility is ever questioned, add `random_state=42` — not required now.
- If `uv sync` fails on torch (network), retry with `UV_INDEX_URL` default PyPI; torch wheels for darwin arm64 exist on PyPI.
