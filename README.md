# GGUF Guillotine + Universal MoE Scanner

> [!WARNING]
> **29 декабря 2026. Qwen4 160E v2 остаётся экспериментальной.** В обычных разговорах мы воспроизвели бессвязные ответы и ошибки в простых условиях. Например, при заказе на 600 ₽ модель неверно поняла «не меньше 500 ₽». Для повседневной работы пока рекомендуем [оригинальную 256E](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF). Если V2 уже скачана, повторная загрузка тех же весов ничего не исправит.
>
> **Experimental model.** We reproduced incoherent replies and mistakes with negation in V2. The original 256E is the safer choice for everyday work. The published V2 weights are unchanged.

### Что важно перед установкой

- **Размер.** После обрезки остаётся 160 из 256 маршрутизируемых экспертов на слой. Ядро занимает 13,73 ГБ, вторая часть 11,52 ГБ. Всего около 25,25 ГБ. Сохранённые блоки копируются без повторного квантования. Удаление экспертов может изменить качество ответов.
- **PolyStrata.** Установщик ниже запускает именно этот движок. Используйте профиль `.prof` от V2, оставьте `--tail-skip` выключенным. Название режима Lossless относится к настройке движка. Сохранность качества после обрезки оценивается отдельно.
- **llama.cpp.** На локальной сборке с оригинальной 256E порядок запросов влиял на результаты при разделении промахов кеша между CPU и GPU. Для повторных проверок на совместимой сборке используйте `--moe-cache-cpu-share 0`, температуру 0, одинаковый seed и новый контекст для каждого вопроса. Параметр относится к llama.cpp. Причину ошибок V2 в PolyStrata ещё проверяем.
- **Если заметили ошибку**, [пришлите пример](https://github.com/disneyyensid6-cmyk/gguf-guillotine/issues) с названием и версией движка, версией модели, настройками, запросом и ответом. Удалите личные данные и ключи. Проверяйте сгенерированный код и команды перед запуском.

**Универсальный сканер MoE-экспертов и физическая обрезка (pruning) прямо в файлах GGUF v3 — без дообучения и без переквантования.**

*Universal MoE Brain MRI scanner (`llama.cpp` patch + calibration runner) and GGUF v3 expert slicer that copies retained quantized blocks without requantization. Works with **Qwen 4, Qwen 3 MoE, DeepSeek V2/V3/R1/4.1, Mixtral, GLM-4.5, Llama 4, Kimi K2, GPT-OSS, OLMoE** and other MoE models supported by `llama.cpp`. 0% re-quantization loss, ~20–45 seconds per cut, native compatibility with `PolyStrata`, `llama.cpp`, `LM Studio`, and `Ollama`.*

📲 **Telegram-канал Vibe Dev:** [https://t.me/ai_svalka](https://t.me/ai_svalka)
🤗 **Готовая обрезанная модель Qwen 4 `160E v2` (13.73 ГБ ядро + 11.52 ГБ Engram) на Hugging Face:** [https://huggingface.co/shpongleholic/Qwen4-35B-A3B-Guillotine-160E-GGUF](https://huggingface.co/shpongleholic/Qwen4-35B-A3B-Guillotine-160E-GGUF)

---

## Установка в 1 команду (Windows: PolyStrata + Qwen 4 `160E v2`)

Откройте **PowerShell** и вставьте одну строку:

```powershell
irm https://raw.githubusercontent.com/disneyyensid6-cmyk/gguf-guillotine/main/install-polystrata-160e.ps1 | iex
```

**Что установщик сделает сам:**
1. Проверит видеокарту NVIDIA (RTX 20–50, 8+ ГБ VRAM), ОЗУ и свободное место; спросит папку установки (по умолчанию `D:\Qwen4-160E`, чтобы не забивать `C:`).
2. Поставит изолированный Python `.venv`, скачает свежий **PolyStrata** ([simplexai-labs/PolyStrata](https://github.com/simplexai-labs/PolyStrata)) и CUDA 13 runtime (`nvidia-cublas` + `nvidia-cuda-runtime`, без установки PyTorch/CUDA Toolkit).
3. Скачает с Hugging Face все 3 файла **`Qwen4-35B-A3B Guillotine 160E v2`** с **докачкой при обрыве** (ядро `13.73 ГБ` + Engram `11.52 ГБ` + профиль `.prof` v2). Если `00002-of-00002.gguf` (Engram) у вас уже есть от стоковой Qwen 4 или v1 — просто укажите путь к нему при запросе, и установщик подключит его без повторного скачивания 11.52 ГБ.
4. Извлечёт токенизатор прямо из GGUF и создаст два готовых ярлыка запуска с настройками под `160E v2` (Lossless `q8_0` KV, v2 `.prof`, без `--tail-skip`):
   - **`Start-Qwen4-160E-v2.bat`** — Lossless 32K (Web UI `http://127.0.0.1:8084/` и OpenAI API `http://127.0.0.1:8084/v1`)
   - **`Start-Qwen4-160E-v2-128K.bat`** — длинный контекст 128K

> **Важно про обычную (закрытую) Strata:** приложение Strata имеет жёсткий белый список размеров моделей (`256` экспертов) и отклонит обрезанную `160E` с ошибкой `this is not a model size Strata knows`. Запускайте `160E v2` через **PolyStrata** (установщик выше) или обычный **`llama.cpp`** — они читают число экспертов напрямую из заголовка GGUF.

Опционально перед командой можно задать папку и путь к уже скачанному Engram:
```powershell
$env:INSTALL_DIR="D:\Qwen4-160E"; $env:ENGRAM_PATH="D:\path\to\00002-of-00002.gguf"; irm https://raw.githubusercontent.com/disneyyensid6-cmyk/gguf-guillotine/main/install-polystrata-160e.ps1 | iex
```

---

## Состав репозитория

```text
gguf-guillotine/
├── install-polystrata-160e.ps1           # Установщик в 1 команду для Windows (PolyStrata + Qwen4 160E v2)
├── gguf_guillotine.py                    # Универсальная гильотина GGUF v3 (1-шардовые и N-шардовые MoE)
├── calib_ru_code_math.json               # Готовая 7-доменная МРТ-карта v2 для Qwen4-35B-A3B (34 458 токенов, вкл. tool_calling и HTML/CSS)
└── scanner/
    ├── calibrate_moe.py                  # Универсальный скрипт-калибратор (7 встроенных доменов + --corpus-dir)
    └── llama_cpp_mri_patch/
        ├── apply_mri_patch.py            # Авто-патчер для любого свежего llama.cpp (без конфликтов)
        ├── llama-moe-mri.h               # Заголовок универсального МРТ-зонда
        ├── llama-moe-mri.cpp             # Универсальный C++ хук (до 256 слоёв × 1024 эксперта × 32 top-k)
        ├── llama-moe-mri.patch           # Чистый unified diff (4 файла llama.cpp)
        └── BUILD_SCANNER.md              # Инструкция сборки под CUDA / Vulkan / Metal / CPU
```

---

## Поддерживаемые MoE-архитектуры (актуально на конец 2026)

| Модель | Слои (Dense + MoE) | Эксперты / `top_k` | Особенности, которые скрипт обрабатывает сам |
| --- | --- | --- | --- |
| **Qwen4-35B-A3B** | `41` MoE | `256` / `8` | 2-шардовый GGUF с Engram (hardlink `00002`, 0 лишних байт), `.prof` для PolyStrata |
| **DeepSeek-V4.1-Flash (552B) / V4-Pro (1.6T)** | MoE + Engram | `384` / `6` | Авто-срез `exp_probs_b.bias` и `exp_probs_b_vl.bias` (vision), многошардовый N-shard GGUF, hardlink Engram |
| **GLM-5 / GLM-5.2 / GLM-5.3 (744B / 320B Flash)** | Dense + MoE | `256` | Авто-пропуск плотных слоёв, многошардовые GGUF, `exp_probs_b.bias` |
| **Kimi K3 / K3.1 Pro (2.8T)** | `1` Dense + `92` MoE | `896` / `16` | До `256` слоёв и `1024` экспертов, LatentMoE (`build_moe_ffn`), нативный REAP для `MXFP4` |
| **Другие MoE (`llama.cpp`)** | до `256` слоёв | до `1024` экспертов | Авто-выбор `weights_norm` / `weights_softmax` / `weights`, группы экспертов (`expert_group_count`), `ffn_gate_up_exps`, `ffn_norm_exps`, bias-тензоры |

---

## Быстрый старт №1 — Готовая обрезка Qwen 4 (35B-A3B) за 30 секунд

Для **Qwen 4 35B-A3B** сканер собирать не нужно — готовая карта МРТ-калибровки **`calib_ru_code_math.json`** уже лежит в корне репозитория и подхватывается автоматически:

```bash
pip install numpy

# 1. Сначала можно посмотреть структуру модели и прогноз экономии (0 записей на диск)
python gguf_guillotine.py --src "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" --inspect

# 2. Экспериментальная обрезка до 160 экспертов (−37,5%, экономия около 6,8 ГБ)
python gguf_guillotine.py \
  --src "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" \
  --out "Qwen4-160E.gguf" \
  --keep 160
```

Готовый файл `Qwen4-160E-00001-of-00002.gguf` (+ hardlink на `00002` + `Qwen4-160E.prof`) запускается без патчей в **PolyStrata**, **llama.cpp**, **LM Studio** и **Ollama**.

> **Важно для PolyStrata:** для обрезанной модели всегда передавайте сгенерированный рядом новый `.prof` (не старый от 256 экспертов) и **отключайте `--tail-skip`** — двойное отсечение экспертов поверх −37.5% может ломать связность речи.

> **Обновление v2 (34 458 токенов, 7 доменов):** в карту `calib_ru_code_math.json` и встроенный калибратор `scanner/calibrate_moe.py` добавлены домены **`tool_calling`** (реальные многошаговые вызовы `tools=[...]`) и **`web_html_css`** (длинные однофайловые HTML+CSS+JS приложения) с `max_protect = 0.55`. В отдельных проверках V2 завершила примеры HTML/CSS без зацикливания и прошла две цепочки вызовов инструментов из двух и трёх шагов. Эти проверки не охватывают обычный диалог.

---

## Быстрый старт №2 — Своя калибровка и обрезка ЛЮБОЙ другой MoE-модели

Для **DeepSeek, Qwen 3 MoE, Mixtral, GLM-4.5, Llama 4** и любой другой MoE-модели процесс состоит из 3 шагов:

### Шаг 1. Собрать `llama-server` с универсальным МРТ-зондом

Патч встраивается в общий граф `build_moe_ffn()` внутри `llama.cpp` и **не даёт никакого оверхеда**, пока не выставлена переменная окружения `LLAMA_MOE_MRI=1`.

```bash
git clone https://github.com/ggml-org/llama.cpp
python scanner/llama_cpp_mri_patch/apply_mri_patch.py --llama-dir llama.cpp

# Сборка (выберите свой бэкенд: -DGGML_CUDA=ON / -DGGML_VULKAN=ON / -DGGML_METAL=ON / без флага для CPU)
cmake -B llama.cpp/build -S llama.cpp -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp/build --config Release --target llama-server -j
```

Подробные команды под Windows, Linux и macOS лежат в [scanner/llama_cpp_mri_patch/BUILD_SCANNER.md](scanner/llama_cpp_mri_patch/BUILD_SCANNER.md).

### Шаг 2. Просканировать модель универсальным калибратором `calibrate_moe.py`

**Вариант А — прицепиться к уже запущенному серверу** (удобно, если вы запускаете огромную модель вроде DeepSeek со своими флагами оффлоада `-ot`, `-ngl`, `--tensor-split` или на CPU):

```bash
# Терминал 1 (Linux/macOS):
LLAMA_MOE_MRI=1 ./llama.cpp/build/bin/llama-server -m DeepSeek-V3-00001-of-00008.gguf -ngl 30 -c 8192 --port 8091

# Терминал 2:
python scanner/calibrate_moe.py --url http://127.0.0.1:8091 --out calib_deepseek.json
```

**Вариант Б — автозапуск и автозакрытие сервера одной командой:**

```bash
python scanner/calibrate_moe.py \
  --server-exe ./llama.cpp/build/bin/llama-server \
  --model Qwen3-30B-A3B-Q4_K_M.gguf \
  --out calib_qwen3_30b.json
```

**Свой язык или домен (например, немецкий + Rust + юриспруденция):**
Разложите свои текстовые/кодовые файлы по подпапкам (`my_corpus/german/`, `my_corpus/rust/`, `my_corpus/ballast/`) и передайте `--corpus-dir`:

```bash
python scanner/calibrate_moe.py \
  --url http://127.0.0.1:8091 \
  --corpus-dir ./my_corpus \
  --corpus-only \
  --out calib_custom.json
```

### Шаг 3. Проверить план (`--dry-run`) и обрезать GGUF

```bash
# Предпросмотр (0 записей на диск: покажет процент сохранённой массы, режим групп и экономию ГБ)
python gguf_guillotine.py \
  --src "DeepSeek-V3-00001-of-00008.gguf" \
  --mri calib_deepseek.json \
  --keep 160 \
  --dry-run

# Боевой срез (автоматически нарежет все MoE-шарды и сделает hardlink для не-MoE шардов!)
python gguf_guillotine.py \
  --src "DeepSeek-V3-00001-of-00008.gguf" \
  --mri calib_deepseek.json \
  --out "DeepSeek-V3-160E.gguf" \
  --keep 160
```

---

## Как работает отбор экспертов (REAP + коррекция маршрутизатора)

В формате **GGUF v3** веса каждого эксперта лежат в тензорах `blk.{L}.ffn_{gate,up,down}_exps.weight` с `n_experts` по внешней оси (`[ne0, ne1, n_experts]`) — **сплошным куском байтов**. Поэтому `gguf_guillotine.py` вообще не распаковывает кванты и копирует выжившие срезы 1-в-1.

Для каждого MoE-слоя `l` и каждого эксперта `e` считается рейтинг выживаемости `score(l, e)`:

1. **Послойная МРТ-телеметрия (`calibrate_moe.py`):**
   Снимает реальную сумму весов роутера (`weight_sum`) и частоту срабатываний в декоде (`decode_hits`) по каждому домену (`code`, `russian`, `math_logic`, `english_tech` и анти-домен `foreign_cjk`, либо ваши домены из `--corpus-dir`):
   ```text
   s_d(l, e) = 0.70 * norm(weight_sum_d[l][e]) + 0.30 * norm(decode_hits_d[l][e])
   ```

2. **Защита узких специалистов (`--max-protect 0.45`):**
   Комбинация среднего и максимума по доменам не даёт «усреднённому середнячку» вытеснить критичного специалиста по Python или русскому языку:
   ```text
   mri(l, e) = (1 - max_protect) * mean_d(s_d(l, e)) + max_protect * max_d(s_d(l, e))
   ```

3. **Взвешивание по силе весов на выходе — REAP (`--reap-alpha 0.5`):**
   Напрямую из квантованных супер-блоков `blk.{l}.ffn_down_exps.weight` (поддерживаются `Q4_0..Q8_0`, `Q2_K..Q6_K`, `IQ1..IQ4`, `MXFP4`, `F16`, `BF16`, `F32`) за пару секунд считается относительная RMS-норма каждого эксперта `||W_down||`. Рейтинг домножается на `(||W_down||)^reap_alpha`.

4. **Мягкий штраф языкового балласта (`--anti-penalty 0.25`):**
   Применяется только к узкоспециализированным экспертам чужих языков (`mri < 0.35 * anti`).

5. **Переиндексация маршрутизатора и сохранение групп DeepSeek:**
   - В том же порядке `keep_plan[l]` подрезаются `ffn_gate_inp.weight`, `ffn_gate_inp.bias`, `exp_probs_b.bias` и все `ffn_*_exps.{weight,bias}`.
   - Если у модели есть групповая маршрутизация (`expert_group_count > 1`, как у DeepSeek-V3/R1), скрипт автоматически режет **внутри каждой группы** (если `--keep` кратно числу групп), сохраняя точную математику группового роутинга; либо автоматически сбрасывает `expert_group_count = 1` при произвольном `--keep` / флаге `--flatten-groups`.

---

## Архивные замеры Qwen 4 (RTX 2060 Super 8 ГБ, 32 ГБ ОЗУ, SATA SSD, PolyStrata)

Результаты ниже относятся к старым прогонам. Оценки 5/5 относятся только к заданиям в соответствующем столбце. В этот набор вошли 10 новых задач, не входивших в калибровку (5 алгоритмов Python с автозапуском юнит-тестов через `exec()` + 5 логических ловушек с `<think>` + поиск иголки в 4K токенов).

| Ступень (`IQ4_XS`) | Ядро GGUF | Старт | В VRAM (L / T) | ОЗУ | Lossless ср. / пик | Turbo ср. / пик | Prefill 4K | Код | Логика |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| Сток `256E` | `20.52 ГБ` | `53.5 с` | `22.6% / 25.2%` | `14.7 ГБ` | `51.0 / 62.8 т/с` | `69.8 / 74.7 т/с` | `773 т/с` | `5/5` | `5/5` |
| `192E` (−25%) | `15.99 ГБ` | `39.0 с` | `30.0% / 33.4%` | `10.2 ГБ` | `53.0 / 66.9 т/с` | `65.7 / 71.7 т/с` | `850 т/с` | `5/5` | `5/5` |
| **`160E` (−37.5%)** | **`13.73 ГБ`** | **`31.5 с`** | `36.0% / 40.2%` | **`8.0 ГБ`** | **`61.7 / 76.9 т/с`** | `68.7 / 71.5 т/с` | **`900 т/с`** | **`5/5`** | **`5/5`** |
| `128E` (−50%) | `11.47 ГБ` | `24.7 с` | `45.1% / 50.3%` | `5.8 ГБ` | `65.0 / 77.4 т/с` | `76.7 / 80.7 т/с` | `1 026 т/с` | `3/5` | `5/5` |
| `96E` (−62.5%) | `9.21 ГБ` | `18.5 с` | `60.2% / 67.1%` | `3.5 ГБ` | `70.1 / 93.4 т/с` | `65.8 / 74.3 т/с` | `966 т/с` | `2/5` | `4/5` |
| `64E` (−75%) | `6.95 ГБ` | `13.9 с` | `90.9% / 88.6%` | `1.3 ГБ` | `80.0 / 126.4 т/с` | `94.0 / 107.0 т/с` | `963 т/с` | `0/5` | `3/5` |

> **Сравнение с полной 2-бит `IQ2_XS` (`12.71 ГБ`):** обрезанная 4-битная `160E` (`13.73 ГБ`) оказалась на **20% быстрее** (`61.7` vs `51.5 т/с`), грузилась на **40% быстрее** (`31.5 с` vs `51.8 с`) и сдала экзамен `10/10` против `9/10` у двухбитки.

---

## Все аргументы CLI

### `gguf_guillotine.py`
```text
--src              Исходный GGUF (или shard 1 для многошардовой модели)
--out              Путь к итоговому GGUF (не нужен при --inspect / --dry-run)
--keep             Число выживших экспертов на слой
--mri              JSON-карта калибровки от scanner/calibrate_moe.py
--prof             Опциональный базовый .prof-файл PolyStrata для подмешивания
--domains          Целевые домены (по умолчанию: code,web_html_css,tool_calling,russian,math_logic,english_tech)
--antidomains      Анти-домены балласта (по умолчанию: foreign_cjk)
--anti-penalty     Штраф балласта (по умолчанию: 0.25)
--reap-alpha       Степень REAP-нормы ||W_down|| (по умолчанию: 0.5; 0 = выкл)
--max-protect      Защита узких специалистов по доменам (по умолчанию: 0.55)
--flatten-groups   Сбросить expert_group_count=1 для произвольного --keep на DeepSeek
--drop-engram      Вырезать таблицу Engram/PLE в один GGUF-файл (для Qwen 4 не рекомендуется)
--inspect          Показать архитектуру MoE, слои, типы весов и прогноз экономии ГБ
--dry-run          Посчитать полный план REAP и статистику без записи на диск
```

### `scanner/calibrate_moe.py`
```text
--url              Подключиться к уже запущенному llama-server с LLAMA_MOE_MRI=1
--server-exe       Путь к собранному llama-server (режим автозапуска)
--model            Путь к GGUF модели (вместе с --server-exe)
--out              Куда сохранить JSON-карту калибровки
--preset           Размер встроенного набора: full (по умолчанию) или quick
--domains          Подмножество доменов через запятую
--corpus-dir       Папка с подпапками своих доменов (любой язык / код / тексты)
--corpus-only      Гонять только свой --corpus-dir без встроенного набора
--thinking         Режим рассуждений: auto / on / off / none
--raw-completions  Использовать /completion вместо /v1/chat/completions (для base-моделей)
--extra-args       Дополнительные флаги для llama-server (в кавычках)
```

---

## Лицензия

MIT License — используйте, форкайте и экспериментируйте свободно.

## Готовые модели сообщества (обрезки этим методом)

- 🤗 **Qwen3.8-Flash-Next Q8_0 `320E`** — 512 → 320 экспертов (−37.5 %), 188.23 → 140.00 ГБ, МРТ-масса целевых доменов сохранена на 90.01 % (калибровка расширенным набором из этого PR, карта `calib_ru_code_math_flash.json`):
  https://huggingface.co/BVA-descen7/Qwen3.8-Flash-Next-Q8_0-Guillotine-320E-GGUF
