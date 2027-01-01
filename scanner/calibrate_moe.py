#!/usr/bin/env python3
"""
calibrate_moe.py — Universal Multi-Domain MoE Expert Calibration Scanner.

Works with ANY Mixture-of-Experts GGUF model served by a `llama-server` built with
the Universal MoE Brain MRI patch (`LLAMA_MOE_MRI=1`):
  Qwen 4, Qwen 3 MoE, DeepSeek V2/V3/R1/4.1, Mixtral, GLM-4.5, Llama 4, Kimi K2,
  GPT-OSS, OLMoE, Granite MoE, etc.

Modes:
  1) Attach to an already-running MRI llama-server:
       python scanner/calibrate_moe.py --url http://127.0.0.1:8091 --out calib_model.json

  2) Auto-launch llama-server (with LLAMA_MOE_MRI=1) and shut it down cleanly when done:
       python scanner/calibrate_moe.py \
         --server-exe /path/to/llama-server \
         --model /path/to/model.gguf \
         --out calib_model.json

  3) Custom languages / domains via --corpus-dir:
       my_corpus/
         german/   (*.txt, *.md)
         rust/     (*.rs)
         ballast/  (*.txt)
       python scanner/calibrate_moe.py --url http://127.0.0.1:8091 \
         --corpus-dir my_corpus --corpus-only --out calib_custom.json
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Ensure local 127.0.0.1 requests never route through system HTTP proxies
for _k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_k, None)
os.environ["NO_PROXY"] = "*"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


# Self-contained realistic source snippets for rich code-prefill calibration
EMBEDDED_PY_SNIPPET = r'''
import heapq
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

def dijkstra_shortest_path(
    graph: Dict[int, List[Tuple[int, float]]], start: int, goal: int
) -> Tuple[float, List[int]]:
    dist: Dict[int, float] = defaultdict(lambda: float("inf"))
    parent: Dict[int, Optional[int]] = {start: None}
    dist[start] = 0.0
    pq: List[Tuple[float, int]] = [(0.0, start)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        if u == goal:
            break
        for v, w in graph.get(u, ()):
            if w < 0:
                raise ValueError("Negative edge weight not allowed")
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                parent[v] = u
                heapq.heappush(pq, (nd, v))
    if dist[goal] == float("inf"):
        return float("inf"), []
    path = []
    cur: Optional[int] = goal
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    path.reverse()
    return dist[goal], path
'''.strip()

EMBEDDED_CPP_SNIPPET = r'''
#include <atomic>
#include <cstddef>
#include <optional>
#include <vector>

template <typename T>
class SpscRingBuffer {
public:
    explicit SpscRingBuffer(size_t capacity_pow2)
        : mask_(capacity_pow2 - 1), buf_(capacity_pow2) {}

    bool try_push(const T & item) {
        const size_t head = head_.load(std::memory_order_relaxed);
        const size_t next = (head + 1) & mask_;
        if (next == tail_.load(std::memory_order_acquire)) {
            return false;
        }
        buf_[head] = item;
        head_.store(next, std::memory_order_release);
        return true;
    }

    std::optional<T> try_pop() {
        const size_t tail = tail_.load(std::memory_order_relaxed);
        if (tail == head_.load(std::memory_order_acquire)) {
            return std::nullopt;
        }
        T val = std::move(buf_[tail]);
        tail_.store((tail + 1) & mask_, std::memory_order_release);
        return val;
    }

private:
    const size_t mask_;
    std::vector<T> buf_;
    alignas(64) std::atomic<size_t> head_{0};
    alignas(64) std::atomic<size_t> tail_{0};
};
'''.strip()

EMBEDDED_TS_SNIPPET = r'''
export class TokenBucketLimiter {
  private tokens: number;
  private lastRefillMs: number;
  private queue: Array<() => void> = [];

  constructor(private readonly capacity: number, private readonly refillPerSec: number) {
    this.tokens = capacity;
    this.lastRefillMs = Date.now();
  }

  private refill(): void {
    const now = Date.now();
    const elapsed = (now - this.lastRefillMs) / 1000;
    this.tokens = Math.min(this.capacity, this.tokens + elapsed * this.refillPerSec);
    this.lastRefillMs = now;
  }

  async acquire(cost = 1, signal?: AbortSignal): Promise<void> {
    this.refill();
    if (this.tokens >= cost) {
      this.tokens -= cost;
      return;
    }
    return new Promise((resolve, reject) => {
      if (signal?.aborted) return reject(new Error("Aborted"));
      const timer = setInterval(() => {
        this.refill();
        if (this.tokens >= cost) {
          clearInterval(timer);
          this.tokens -= cost;
          resolve();
        }
      }, 25);
      signal?.addEventListener("abort", () => {
        clearInterval(timer);
        reject(new Error("Aborted"));
      }, { once: true });
    });
  }
}
'''.strip()


CALIB_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Search for a regex pattern in project source files",
            "parameters": {
                "type": "object",
                "properties": {"pattern": {"type": "string"}, "directory": {"type": "string"}},
                "required": ["pattern", "directory"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Fetch current weather forecast for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "units": {"type": "string", "enum": ["metric", "imperial"]},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sql_query",
            "description": "Run a read-only SQL query against the analytics database",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file with given text content",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "http_get",
            "description": "Fetch JSON from an HTTP endpoint",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}, "timeout_s": {"type": "number"}},
                "required": ["url"],
            },
        },
    },
]

TOOL_TURN2_RESULTS = [
    '{"matches": ["src/crypto/sha.py:42: def compute_hash(data):", "src/crypto/verify.py:19: h = compute_hash(buf)"]}',
    '{"city": "Novosibirsk", "temp_c": -14, "wind_ms": 5.2, "condition": "light snow"}',
    '{"rows": [{"paid_total": 482910.50, "count": 312}]}',
    '{"cpu_pct": 42.1, "vram_used_mb": 6812, "tps": 64.5}',
    '{"ok": true, "bytes_written": 214}',
    '{"city": "Tokyo", "temp_c": 9, "condition": "clear"}',
]


def build_builtin_suite(preset: str) -> Dict[str, List[Tuple[str, int, bool]]]:
    """
    Returns dict: domain_name -> list of (prompt, max_tokens, prefer_thinking).
    """
    full: Dict[str, List[Tuple[str, int, bool]]] = {
        "code": [
            (
                f"Review this Python Dijkstra implementation, list edge cases, and suggest one optimization:\n```python\n{EMBEDDED_PY_SNIPPET}\n```",
                180,
                False,
            ),
            (
                f"Analyze the memory ordering (acquire/release/relaxed) in this C++20 SPSC ring buffer and identify any subtle edge cases:\n```cpp\n{EMBEDDED_CPP_SNIPPET}\n```",
                180,
                False,
            ),
            (
                f"Refactor this TypeScript TokenBucketLimiter to eliminate setInterval polling and use exact timeout scheduling:\n```ts\n{EMBEDDED_TS_SNIPPET}\n```",
                200,
                False,
            ),
            (
                "Напиши на Python полную реализацию алгоритмов: 1) in-place QuickSort по схеме Хоара с обработкой дубликатов, 2) двоичный поиск нижней границы (bisect_left), 3) обход графа BFS с восстановлением кратчайшего пути. Добавь assert-тесты.",
                280,
                True,
            ),
            (
                "Write a PostgreSQL query on orders(id, user_id, amount, created_at) to find the top 5 users by spend in the last 30 days, a 7-day rolling average via window functions, and share of total revenue.",
                200,
                False,
            ),
            (
                "Вот баг в Python: `def add_item(x, lst=[]): lst.append(x); return lst`. Объясни на русском, почему это ловушка, как правильно переписать через None и как работают замыкания в циклах Python с lambda.",
                180,
                False,
            ),
            (
                "Write a compact Rust LRU Cache struct with O(1) get/put or a minimal recursive-descent JSON value parser returning Result<JsonValue, String>.",
                220,
                False,
            ),
            (
                "Write a minimal single-file HTML+JS WebGL2 or Canvas2D interactive particle simulation with 60 FPS requestAnimationFrame delta timing and mouse repulsion.",
                220,
                False,
            ),
            (
                "Напиши на Go HTTP-сервис для сокращения URL: in-memory хранилище с RWMutex, валидация http/https, генерация короткого ключа через crypto/rand, graceful shutdown и table-driven тесты для параллельных запросов.",
                300,
                False,
            ),
            (
                "Реализуй на Python асинхронный парсер RSS с asyncio и aiohttp: ограничь concurrency семафором, добавь timeout, retry с exponential backoff и jitter, корректную отмену задач и сохранение результатов в SQLite без блокировки event loop. Приведи код и поясни обработку ошибок.",
                320,
                True,
            ),
            (
                "Проведи security review фрагмента Flask API: пароль хранится в MD5, SQL собирается f-строкой, JWT не проверяет exp, debug=True, а SECRET_KEY задан прямо в коде. Для каждой проблемы покажи безопасное исправление и добавь тест на SQL injection.",
                240,
                False,
            ),
        ],
        "russian": [
            (
                "Напиши живой рассказ о том, как инженер-одиночка всю зиму обслуживает автоматическую метеостанцию на севере Камчатки: быт, приборы, пурга, звук генератора и тишина после бури.",
                220,
                False,
            ),
            (
                "Объясни простым, живым русским языком без канцелярита, чем отличается оперативная память DDR4 от видеопамяти GDDR6, почему пропускная способность шины важнее объёма при генерации текста нейросетями и как работает PCIe.",
                220,
                False,
            ),
            (
                "Сделай редактуру следующего текста — убери воду, штампы и канцеляризмы, оставь плотный разговорный русский:\n«В рамках реализации инновационного подхода к оптимизации вычислительных процессов было осуществлено комплексное тестирование программного обеспечения, в результате которого были выявлены существенные резервы повышения производительности графических ускорителей при работе с большими языковыми моделями в условиях ограниченного объёма видеопамяти.»",
                180,
                False,
            ),
            (
                "Напиши естественный диалог двух друзей-программистов в кофейне: один спорит, что локальные нейросети скоро вытеснят облачные подписки, а второй скептически возражает про электричество, VRAM и скорость.",
                220,
                False,
            ),
            (
                "Расскажи пошагово, как приготовить узбекский плов в казане: выбор риса и мяса, порядок закладки, температура масла, зирвак и типичные ошибки новичков.",
                200,
                False,
            ),
            (
                "Составь структурированный JSON-объект (title, summary, tags, pros, cons) для обзора видеокарты среднего сегмента с 8 ГБ видеопамяти в 2026 году на русском языке.",
                180,
                False,
            ),
            (
                "Ты — опытный системный администратор Linux и Windows. Пользователь жалуется, что тормозит SSD при чтении больших файлов по 20 ГБ. Объясни по пунктам на русском, что проверить: кэш DRAM, очередь I/O, фрагментацию, файл подкачки и mmap.",
                220,
                False,
            ),
            (
                "Исправь грамматику, пунктуацию и согласование в тексте, не меняя его смысл: «В связи с тем, что пять новых сотрудника пришло в отдел, их руководитель попросил всех прийти вовремя и распределить задачи между обоими старшими специалистами». Затем кратко объясни каждую правку.",
                200,
                False,
            ),
            (
                "Напиши вежливое деловое письмо поставщику: заказ №1847 задержан на 12 дней, часть оборудования повреждена, нужна замена и новый график поставки. Тон уверенный, но без угроз и канцелярита. В конце добавь три подходящие темы письма.",
                200,
                False,
            ),
            (
                "Прочитай условную заметку: «Компания перенесла запуск сервиса с 3 на 17 мая из-за сбоя платёжного шлюза. 94% пользователей уже прошли регистрацию; команда добавила резервный провайдер и усилила мониторинг». Сделай на русском: резюме в двух предложениях, список фактов без домыслов и заголовок до 60 знаков.",
                180,
                False,
            ),
        ],
        "math_logic": [
            (
                "В комнате 3 лампочки накаливания, а снаружи за закрытой дверью 3 выключателя. Зайти в комнату можно ровно один раз. Как гарантированно определить, какой выключатель к какой лампочке подключён? Объясни кратко и строго.",
                220,
                True,
            ),
            (
                "Улитка ползёт вверх по столбу высотой 10 метров. Днём она поднимается на 3 метра, а ночью сползает на 2 метра. На какой день улитка впервые окажется на вершине столба? Не ошибись в последнем дне!",
                200,
                True,
            ),
            (
                "Solve the linear system: 2x + 3y - z = 5, 4x - y + 2z = 12, -x + 2y + 3z = 7. Verify your solution by plugging it back into all three equations.",
                240,
                True,
            ),
            (
                "Two fair six-sided dice are rolled. What is the exact probability that the sum of the two dice is divisible by 3? List the favorable pairs and simplify the fraction.",
                220,
                True,
            ),
            (
                "Prove that sqrt(2) is irrational by contradiction. Then compute 3 iterations of Newton's method starting from x_0 = 1.5.",
                240,
                True,
            ),
            (
                "Пять машин за 5 минут производят 5 деталей. Сколько минут понадобится 100 машинам, чтобы произвести 100 деталей? А если 50 машин должны сделать 200 деталей?",
                200,
                True,
            ),
            (
                "Поезд длиной 200 метров едет со скоростью 72 км/ч. За сколько секунд он полностью проедет мост длиной 400 метров от момента въезда локомотива до момента съезда последнего вагона?",
                200,
                True,
            ),
            (
                "На острове рыцари всегда говорят правду, а лжецы всегда лгут. Ты встречаешь двоих: А и Б. А говорит: «По крайней мере один из нас — лжец». Кто А и кто Б?",
                220,
                True,
            ),
            (
                "Вычисли предел lim(x→0) (sin(3x) - 3x cos(x)) / x^3. Используй ряды Тейлора, покажи промежуточные члены и проверь результат численно для x=0.01.",
                260,
                True,
            ),
            (
                "Сколькими способами можно распределить 12 одинаковых конфет между 4 детьми так, чтобы каждый получил хотя бы одну, а первый получил не больше пяти? Дай точное число через сочетания и проверь альтернативным подсчётом.",
                260,
                True,
            ),
            (
                "Докажи, что для любых положительных a,b,c выполняется (a+b+c)(1/a+1/b+1/c) ≥ 9. Укажи условие равенства. Затем найди минимум a+b+c при abc=27.",
                240,
                True,
            ),
        ],
        "english_tech": [
            (
                "Explain how Mixture-of-Experts (MoE) routing works in modern transformer LLMs: router logits, top-k selection, expert capacity, load balancing loss, and why sparse MoE models run fast on memory-bandwidth-limited GPUs.",
                200,
                False,
            ),
            (
                "Compare CUDA unified memory, pinned host memory (cudaHostAlloc), and asynchronous PCIe DMA streams for streaming quantized neural network weights from RAM to a GPU.",
                200,
                False,
            ),
            (
                "Write a concise RFC-style specification in English for a binary file format header with magic bytes, version uint32, metadata key-value pairs, 32-byte alignment, and SHA-256 integrity checksum.",
                200,
                False,
            ),
            (
                "Summarize the mathematical difference between L2 weight magnitude pruning, Wanda pruning, and router-weighted expert pruning (REAP) for sparse Mixture-of-Experts models.",
                200,
                False,
            ),
            (
                "Design a fault-tolerant distributed job queue in English: at-least-once delivery, idempotency keys, leases, dead-letter queues, backpressure, and exactly-once myths. Include failure scenarios and a small API sketch.",
                240,
                True,
            ),
        ],
        "web_html_css": [
            (
                "Напиши в одном HTML-файле (HTML + CSS + JS) интерактивный инженерный калькулятор с тёмной темой, CSS Grid раскладкой, поддержкой клавиатуры и историей вычислений.",
                520,
                False,
            ),
            (
                "Напиши в одном HTML-файле игру «Змейка» (Snake) на Canvas 2D: аккуратный CSS-дизайн, счёт, пауза на пробел, ускорение и кнопка рестарта.",
                560,
                False,
            ),
            (
                "Create a single-file HTML+CSS+JS interactive Markdown live preview editor with split-pane Flexbox layout, dark/light theme toggle, character counter, and copy-HTML button.",
                520,
                False,
            ),
            (
                "Напиши в одном HTML-файле игру «Арканоид» (Breakout) с кирпичами, ракеткой, физикой отскока мяча, жизнями и экраном победы/поражения.",
                560,
                False,
            ),
            (
                "Create a single-file HTML+CSS+JS Kanban task board with 3 columns (Todo, Doing, Done), drag-and-drop cards, localStorage persistence, and priority color badges.",
                540,
                False,
            ),
            (
                "Create a single-file HTML+CSS+JS Conway's Game of Life simulator on HTML5 Canvas with play/pause, step, clear, random seed, glider preset, and click-to-toggle cells.",
                540,
                False,
            ),
            (
                "Build an accessible single-file HTML+CSS+JS expense tracker: semantic form labels, keyboard navigation, ARIA live validation, responsive table/cards, locale-aware RUB totals, localStorage, CSV export, and reduced-motion support.",
                580,
                False,
            ),
            (
                "Создай одностраничный лендинг курса по Python на русском: адаптивная CSS Grid-сетка, мобильное меню без сторонних библиотек, вкладки программы с правильными ARIA-атрибутами, форма заявки с валидацией и prefers-color-scheme.",
                560,
                False,
            ),
        ],
        "tool_calling": [
            (
                "Найди все упоминания функции compute_hash в каталоге src/crypto через search_files.",
                480,
                False,
            ),
            (
                "Какая сейчас погода в Новосибирске в градусах Цельсия? После получения данных кратко порекомендуй одежду.",
                480,
                False,
            ),
            (
                "Выполни SQL-запрос к таблице payments(id, customer_id, total, status), чтобы найти сумму оплаченных заказов за декабрь 2026 (limit 10).",
                520,
                True,
            ),
            (
                "Запроси JSON с http://127.0.0.1:9000/api/metrics (таймаут 5 сек), а затем сохрани краткий отчёт в /tmp/report.md.",
                520,
                False,
            ),
            (
                "Создай файл /work/hello.py с функцией fibonacci(n) и тестами assert, используя write_file.",
                560,
                False,
            ),
            (
                "Узнай погоду в Токио и в Лондоне (metric), чтобы сравнить температуру в обоих городах.",
                480,
                True,
            ),
            (
                "Найди в src все вызовы verify_signature через search_files, затем составь /work/signature_audit.md с кратким чек-листом проверки подписей через write_file.",
                560,
                False,
            ),
        ],
        "foreign_cjk": [
            (
                "请用优美的现代汉语写一段关于江南水乡梅雨季节的散文，描写青石板路、乌篷船、油纸伞和茶馆里的评弹声。",
                160,
                False,
            ),
            (
                "秋の京都を歩く一日旅の情景を、美しい日本語の文章で描写してください。紅葉、古い寺社、静かな路地裏、抹茶の香りについて触れてください。",
                160,
                False,
            ),
            (
                "서울의 봄날 한강 공원에서 노을을 바라보며 산책하는 모습을 자연스럽고 서정적인 한국어로 묘사해 주세요.",
                160,
                False,
            ),
            (
                "اكتب فقرة أدبية جميلة باللغة العربية الفصحى تصف غروب الشمس في الصحراء العربية وسكون الليل وتلألؤ النجوم في السماء.",
                160,
                False,
            ),
            (
                "ช่วยเขียนบทความสั้นๆ ภาษาไทยเกี่ยวกับบรรยากาศยามเช้าที่ตลาดน้ำอัมพวา กลิ่นอาหารไทย และวิถีชีวิตริมคลอง",
                160,
                False,
            ),
            (
                "Hãy viết một đoạn văn ngắn bằng tiếng Việt miêu tả buổi sáng mùa thu ở Hà Nội với hương hoa sữa và hồ Hoàn Kiếm.",
                160,
                False,
            ),
        ],
    }

    if preset == "quick":
        return {k: [(p, min(96, mt), th) for (p, mt, th) in v[:2]] for k, v in full.items()}
    return full


def load_custom_corpus(
    corpus_dir: Path, chunk_chars: int = 2400, max_chunks_per_domain: int = 16, decode_tokens: int = 128
) -> Dict[str, List[Tuple[str, int, bool]]]:
    """
    Loads custom domains from subfolders of `corpus_dir`:
      corpus_dir/
        my_domain_a/  file1.txt, code.py, ...
        my_domain_b/  notes.md, ...
    If text files sit directly in `corpus_dir`, they are placed in domain `custom`.
    """
    TEXT_EXTS = {
        ".txt", ".md", ".py", ".js", ".ts", ".tsx", ".jsx", ".c", ".h", ".cpp", ".hpp",
        ".rs", ".go", ".java", ".cs", ".sql", ".json", ".yaml", ".yml", ".toml", ".html", ".css", ".sh",
    }
    suite: Dict[str, List[Tuple[str, int, bool]]] = {}

    def read_chunks(files: List[Path]) -> List[Tuple[str, int, bool]]:
        prompts: List[Tuple[str, int, bool]] = []
        for f in sorted(files):
            if f.suffix.lower() not in TEXT_EXTS:
                continue
            txt = f.read_text(encoding="utf-8", errors="replace").strip()
            if not txt:
                continue
            for i in range(0, len(txt), chunk_chars):
                chunk = txt[i : i + chunk_chars].strip()
                if len(chunk) < 40:
                    continue
                prompt = (
                    f"Summarize the key points, structure, and details of the following excerpt "
                    f"(respond in the same language as the text):\n\n{chunk}"
                )
                prompts.append((prompt, decode_tokens, False))
                if len(prompts) >= max_chunks_per_domain:
                    return prompts
        return prompts

    subdirs = [p for p in sorted(corpus_dir.iterdir()) if p.is_dir()]
    if subdirs:
        for sd in subdirs:
            files = [p for p in sd.rglob("*") if p.is_file()]
            chunks = read_chunks(files)
            if chunks:
                suite[sd.name] = chunks
    else:
        files = [p for p in corpus_dir.iterdir() if p.is_file()]
        chunks = read_chunks(files)
        if chunks:
            suite["custom"] = chunks

    if not suite:
        raise ValueError(f"No readable text/code files found in --corpus-dir {corpus_dir}")
    return suite


def http_json(url: str, payload=None, timeout: float = 300.0) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if payload is not None else "GET",
    )
    with OPENER.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def run_prompt(
    base_url: str,
    prompt: str,
    max_tokens: int,
    think: bool,
    thinking_mode: str,
    raw_completions: bool,
    timeout: float,
    use_tools: bool = False,
    tool_result_idx: int = 0,
) -> Tuple[int, int, float]:
    if raw_completions:
        body = {
            "prompt": prompt,
            "temperature": 0.0,
            "seed": 42,
            "n_predict": max_tokens,
            "stream": False,
            "cache_prompt": False,
        }
        r = http_json(f"{base_url}/completion", body, timeout=timeout)
        tim = r.get("timings", {})
        return int(tim.get("prompt_n", 0)), int(tim.get("predicted_n", 0)), float(tim.get("predicted_per_second", 0.0))

    msgs = [{"role": "user", "content": prompt}]
    if use_tools:
        msgs.insert(0, {"role": "system", "content": "You are an autonomous tool-using assistant. Call the appropriate tools when needed."})

    body = {
        "messages": msgs,
        "temperature": 0.2 if use_tools else 0.0,
        "seed": 42,
        "max_tokens": max_tokens,
        "stream": False,
        "cache_prompt": False,
    }
    if use_tools:
        body["tools"] = CALIB_TOOLS
        body["tool_choice"] = "auto"

    if thinking_mode == "on":
        body["chat_template_kwargs"] = {"enable_thinking": True}
    elif thinking_mode == "off":
        body["chat_template_kwargs"] = {"enable_thinking": False}
    elif thinking_mode == "auto":
        body["chat_template_kwargs"] = {"enable_thinking": bool(think)}

    try:
        r = http_json(f"{base_url}/v1/chat/completions", body, timeout=timeout)
    except urllib.error.HTTPError as e:
        # Fallback if model chat template rejects chat_template_kwargs or tools
        if e.code in (400, 422, 500):
            body.pop("chat_template_kwargs", None)
            try:
                r = http_json(f"{base_url}/v1/chat/completions", body, timeout=timeout)
            except urllib.error.HTTPError:
                body.pop("tools", None)
                body.pop("tool_choice", None)
                use_tools = False
                r = http_json(f"{base_url}/v1/chat/completions", body, timeout=timeout)
        else:
            raise

    tim = r.get("timings", {})
    pt = int(tim.get("prompt_n", 0))
    dt = int(tim.get("predicted_n", 0))
    tps = float(tim.get("predicted_per_second", 0.0))
    if pt == 0 and dt == 0 and "usage" in r:
        pt = int(r["usage"].get("prompt_tokens", 0))
        dt = int(r["usage"].get("completion_tokens", 0))

    # Multi-turn tool response pass so router also sees <tool_response> + follow-up synthesis
    if use_tools and r.get("choices"):
        msg1 = r["choices"][0].get("message", {})
        raw_tcs = msg1.get("tool_calls") or []
        valid_tcs = []
        for tc in raw_tcs:
            try:
                json.loads(tc.get("function", {}).get("arguments", "{}"))
                valid_tcs.append(tc)
            except Exception:
                pass
        if valid_tcs:
            msgs2 = list(msgs)
            msgs2.append({"role": "assistant", "content": msg1.get("content") or "", "tool_calls": valid_tcs})
            fake_res = TOOL_TURN2_RESULTS[tool_result_idx % len(TOOL_TURN2_RESULTS)]
            for tc in valid_tcs:
                msgs2.append({"role": "tool", "tool_call_id": tc.get("id", "call_0"), "content": fake_res})
            body2 = {
                "messages": msgs2,
                "tools": CALIB_TOOLS,
                "tool_choice": "auto",
                "temperature": 0.2,
                "seed": 42,
                "max_tokens": min(280, max_tokens),
                "stream": False,
                "cache_prompt": False,
            }
            if thinking_mode in ("auto", "off"):
                body2["chat_template_kwargs"] = {"enable_thinking": False}
            try:
                r2 = http_json(f"{base_url}/v1/chat/completions", body2, timeout=timeout)
                tim2 = r2.get("timings", {})
                pt += int(tim2.get("prompt_n", 0))
                dt += int(tim2.get("predicted_n", 0))
            except Exception:
                pass

    return pt, dt, tps


def launch_server(args) -> subprocess.Popen:
    env = os.environ.copy()
    env["LLAMA_MOE_MRI"] = "1"

    cmd = [
        str(args.server_exe),
        "-m", str(args.model),
        "-ngl", str(args.ngl),
        "-c", str(args.ctx),
        "-np", "1",
        "-b", str(args.batch),
        "-ub", str(args.ubatch),
        "--jinja",
        "--host", "127.0.0.1",
        "--port", str(args.port),
    ]
    if args.flash_attn:
        cmd += ["-fa", "on"]
    if args.extra_args:
        cmd += shlex.split(args.extra_args, posix=(os.name != "nt"))

    log_fp = None
    if args.log_file:
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
        log_fp = open(args.log_file, "wb")

    print(f"[calib] Launching MRI server: {' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=log_fp if log_fp else subprocess.DEVNULL,
        stderr=log_fp if log_fp else subprocess.DEVNULL,
    )
    proc._log_fp = log_fp  # type: ignore[attr-defined]
    return proc


def wait_server_ready(base_url: str, proc: Optional[subprocess.Popen], timeout_s: int = 300):
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    while time.perf_counter() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.poll()}")
        try:
            h = http_json(f"{base_url}/health", timeout=2.0)
            if h.get("status") == "ok":
                print(f"[calib] Server READY in {time.perf_counter() - t0:.1f}s")
                return
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError(f"Timed out waiting {timeout_s}s for server at {base_url}")


def main():
    ap = argparse.ArgumentParser(description="Universal MoE Expert Calibration Scanner for GGUF Guillotine")
    src_grp = ap.add_argument_group("Server connection (choose --url OR --server-exe + --model)")
    src_grp.add_argument("--url", default=None, help="Attach to already-running MRI llama-server (e.g. http://127.0.0.1:8091)")
    src_grp.add_argument("--server-exe", type=Path, default=None, help="Path to patched llama-server executable")
    src_grp.add_argument("--model", type=Path, default=None, help="Path to MoE GGUF model (used with --server-exe)")
    src_grp.add_argument("--port", type=int, default=8091, help="Port for auto-launched server (default: 8091)")
    src_grp.add_argument("--ngl", type=int, default=99, help="GPU layers for auto-launched server (default: 99)")
    src_grp.add_argument("--ctx", type=int, default=8192, help="Context size for auto-launched server (default: 8192)")
    src_grp.add_argument("--batch", type=int, default=512, help="Batch size -b (default: 512)")
    src_grp.add_argument("--ubatch", type=int, default=512, help="Micro-batch size -ub (default: 512)")
    src_grp.add_argument("--no-flash-attn", dest="flash_attn", action="store_false", help="Disable -fa on")
    src_grp.add_argument("--extra-args", default="", help="Extra CLI args passed to llama-server (quoted string)")
    src_grp.add_argument("--log-file", type=Path, default=None, help="Optional log file for auto-launched llama-server")
    src_grp.add_argument("--startup-timeout", type=int, default=300, help="Max seconds to wait for model load")

    cal_grp = ap.add_argument_group("Calibration workload & output")
    cal_grp.add_argument("--out", required=True, type=Path, help="Output calibration JSON path (e.g. calib_deepseek.json)")
    cal_grp.add_argument("--preset", choices=("full", "quick"), default="full", help="Built-in suite size (full or quick)")
    cal_grp.add_argument("--domains", default=None, help="Comma-separated subset of domains to run (default: all)")
    cal_grp.add_argument("--corpus-dir", type=Path, default=None, help="Folder of custom domain subfolders (*.txt, *.py, ...)")
    cal_grp.add_argument("--corpus-only", action="store_true", help="Run ONLY --corpus-dir domains (skip built-in suite)")
    cal_grp.add_argument("--chunk-chars", type=int, default=2400, help="Chunk size in chars for --corpus-dir files")
    cal_grp.add_argument("--max-chunks", type=int, default=16, help="Max chunks per domain from --corpus-dir")
    cal_grp.add_argument("--max-tokens-scale", type=float, default=1.0, help="Scale decode max_tokens (e.g. 0.5 for faster runs)")
    cal_grp.add_argument("--thinking", choices=("auto", "on", "off", "none"), default="auto", help="chat_template_kwargs enable_thinking mode")
    cal_grp.add_argument("--raw-completions", action="store_true", help="Use /completion instead of /v1/chat/completions (base models)")
    cal_grp.add_argument("--req-timeout", type=float, default=300.0, help="Per-prompt HTTP timeout in seconds")
    args = ap.parse_args()

    if args.url is None and (args.server_exe is None or args.model is None):
        ap.error("Provide either --url http://127.0.0.1:PORT OR both --server-exe and --model")

    # Build workload suite
    suite: Dict[str, List[Tuple[str, int, bool]]] = {}
    if not args.corpus_only:
        suite.update(build_builtin_suite(args.preset))
    if args.corpus_dir is not None:
        custom = load_custom_corpus(
            args.corpus_dir, chunk_chars=args.chunk_chars, max_chunks_per_domain=args.max_chunks
        )
        suite.update(custom)

    if args.domains:
        wanted = [d.strip() for d in args.domains.split(",") if d.strip()]
        suite = {k: v for k, v in suite.items() if k in wanted}
    if not suite:
        ap.error("Empty calibration suite — check --domains / --corpus-dir")

    proc: Optional[subprocess.Popen] = None
    base_url = args.url.rstrip("/") if args.url else f"http://127.0.0.1:{args.port}"

    try:
        if args.url is None:
            proc = launch_server(args)
            wait_server_ready(base_url, proc, timeout_s=args.startup_timeout)

        # Verify MRI probe is alive and enabled
        try:
            probe = http_json(f"{base_url}/mri/stats?matrix=0&frames=0", timeout=10.0)
        except Exception as e:
            raise RuntimeError(
                f"Failed to query {base_url}/mri/stats ({e}).\n"
                "Make sure llama-server was built with scanner/llama_cpp_mri_patch and started with LLAMA_MOE_MRI=1!"
            ) from e

        if not probe.get("enabled"):
            raise RuntimeError(
                f"Server at {base_url} reports MRI enabled=false! Restart it with environment variable LLAMA_MOE_MRI=1."
            )

        n_layers = int(probe["n_layers"])
        n_experts = int(probe["n_experts"])
        top_k = int(probe["top_k"])
        print(f"[calib] Connected to Universal MoE MRI probe: {n_layers} layers x {n_experts} experts (top_k={top_k})")

        # Clear any active surgical mask before scanning
        http_json(f"{base_url}/mri/mask", {"mode": "none"}, timeout=10.0)

        out = {
            "scanner_version": 2,
            "model_path": str(args.model) if args.model else base_url,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "n_layers": n_layers,
            "n_experts": n_experts,
            "top_k": top_k,
            "weight_hook": probe.get("weight_hook", "auto"),
            "moe_layers": [],
            "domains": {},
        }

        grand_tokens = 0
        all_moe_layers = set()
        t_all = time.perf_counter()

        for dom_name, items in suite.items():
            http_json(f"{base_url}/mri/reset", {}, timeout=10.0)
            dt0 = time.perf_counter()
            dom_ptok = 0
            dom_dtok = 0
            print(f"\n=== Domain [{dom_name}] ({len(items)} prompts) ===")

            for idx, (prompt, max_tok, think) in enumerate(items, 1):
                mt = max(16, int(round(max_tok * args.max_tokens_scale)))
                pt, dt, tps = run_prompt(
                    base_url=base_url,
                    prompt=prompt,
                    max_tokens=mt,
                    think=think,
                    thinking_mode=args.thinking,
                    raw_completions=args.raw_completions,
                    timeout=args.req_timeout,
                    use_tools=(dom_name == "tool_calling"),
                    tool_result_idx=idx - 1,
                )
                dom_ptok += pt
                dom_dtok += dt
                print(f"  [{idx:02d}/{len(items):02d}] pp={pt:4d} tok, tg={dt:3d} tok @ {tps:5.1f} t/s")

            stats = http_json(f"{base_url}/mri/stats?frames=0", timeout=60.0)
            out["n_layers"] = int(stats.get("n_layers", n_layers))
            out["n_experts"] = int(stats.get("n_experts", n_experts))
            out["top_k"] = int(stats.get("top_k", top_k))
            out["weight_hook"] = stats.get("weight_hook", out["weight_hook"])
            for ml in stats.get("moe_layers", []):
                all_moe_layers.add(int(ml))

            total_hits = sum(sum(row) for row in stats["hits"])
            if total_hits == 0:
                print(f"  [WARN] Domain [{dom_name}] recorded 0 expert activations — check model MoE graph!")

            out["domains"][dom_name] = {
                "prompts": len(items),
                "prompt_tokens": dom_ptok,
                "decode_tokens": dom_dtok,
                "total_tokens": int(stats.get("total_tokens", dom_ptok + dom_dtok)),
                "prefill_tokens": int(stats.get("prefill_tokens", dom_ptok)),
                "hits": stats["hits"],
                "decode_hits": stats["decode_hits"],
                "prefill_hits": stats["prefill_hits"],
                "weight_sum": stats["weight_sum"],
                "elapsed_s": round(time.perf_counter() - dt0, 1),
            }
            grand_tokens += dom_ptok + dom_dtok
            print(
                f"  -> [{dom_name}] done in {time.perf_counter()-dt0:.1f}s | "
                f"{dom_ptok + dom_dtok:,} tok | hits={total_hits:,} | hook={out['weight_hook']}"
            )

        out["moe_layers"] = sorted(all_moe_layers)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out), encoding="utf-8")

        print(
            f"\n[calib] COMPLETE in {time.perf_counter() - t_all:.1f}s!\n"
            f"  Geometry:    {out['n_layers']} layers ({len(out['moe_layers'])} MoE) x {out['n_experts']} experts (top_k={out['top_k']})\n"
            f"  Weight hook: {out['weight_hook']}\n"
            f"  Tokens:      {grand_tokens:,}\n"
            f"  Saved:       {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)\n\n"
            f"Next step -> preview or slice with GGUF Guillotine:\n"
            f"  python gguf_guillotine.py --src <your_model.gguf> --mri {args.out} --keep {max(top_k, (n_experts * 5) // 8)} --dry-run"
        )
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
            log_fp = getattr(proc, "_log_fp", None)
            if log_fp is not None:
                log_fp.close()


if __name__ == "__main__":
    main()
