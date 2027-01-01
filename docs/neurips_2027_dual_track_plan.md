# Master Roadmap (`2027-01-01`): Cash-First Engineering, `Scopus Q1` Publications (`JMLR` & `IEEE TDSC`), Grants & Global Talent Visas

> [!IMPORTANT]
> **Единая каноническая копия плана:** [docs/neurips_2027_dual_track_plan.md](file:///Users/mr_a_i/Developer/personal/Small Model Lab/docs/neurips_2027_dual_track_plan.md) (`100%` контроль входа, `\$0` сборов за публикации, `0` самооплачиваемых поездок, защита грантовых выплат):
> 1. **Ноль зависимости от внешних вахтёров (`OpenReview` и `arXiv`):** все препринты выходят напрямую на **`CNRS/Inria HAL` + `CERN Zenodo`** (`Google Scholar` / `OpenAlex`), а основной трек рецензируемых публикаций идёт в **`Elsevier Scopus Q1` / `Web of Science` журналы с `\$0.00` взносом, `0` поездок и саморегистрацией по email без поручителей** (`JMLR MLOSS`, `JMLR`, `IEEE TDSC <= 12p`). *(Заявка на активацию и склейку `~Andrey_Isachenko1 → ~Andrey_Isachenko2` в OpenReview отправлена `01.01.2027` и остаётся чисто бесплатным опционом: включат — можно без затрат продублировать короткие подачи на воркшопы ICLR с `Virtual-only \$0` / прокси-постером или в `NeurIPS 2027` при наличии внешнего бюджета; не включат — основной план не сдвигается ни на день).*
> 2. **Защита `€15,000` в `NLnet` (правило `nlnet.nl`: *"We cannot make donations for any effort completed prior to the grant"*):** публичный релиз экспортеров `OSV v1.6 / CycloneDX VEX` (`Milestone 1: €7,000`) и `250` контейнеров `SecGym-250` (`Milestone 2: €8,000`) жёстко синхронизирован с решением `NLnet` (`2027-01-130`, фев–март 2027). До ответа `NLnet` статья `Paper B` опирается на уже готовую фактуру (`SecGym v0.4` `n=80` + `Stratified-72` + `24-PR H2H` + `21` реальный `GHSA`), а генератор OCI-контейнеров тестируется только приватно на `15–20` пакетах.
> 3. **Приоритет живых денег, оффера и виз талантов (`US O-1A / EB-1A`, `UK Global Talent Tech`, `UAE Digital Talent / CodersHQ`):** с января (не откладывая на весну) параллельно идут (а) `bounty-engine` строго по платящим кэшем VRP (`Google OSS VRP`, `MSRC`, `Bugcrowd`, `\$0-fee Immunefi`), (б) апстрим-PR в живой `pytorch/torchtitan` (`torchtitan/rl`) и `vLLM` / `llama.cpp` + прямой выход на техлидов (`TII`, `MBZUAI`, `Core42`, remote лабы), и (в) сбор 5 бесплатных юридических доказательств под визы талантов (`CVE` в `NIST NVD`, `JOSS` Judging, профильные ИБ-СМИ, `Independent Expert Letters`).

---

## 1. Сквозной календарь (`Январь — Июль 2027`)

```mermaid
flowchart LR
    A["Январь 2027:\nGPU-прогон v5 (BF16) + Compact-16B (n=80)\nПодача Paper S в JMLR MLOSS\nVRP-снайпинг + PR в torchtitan/vLLM + выходы в лабы"] --> B["Февраль 2027:\nHAL/Zenodo v5 -> Подача Paper A в JMLR\nПриватный пилот автосборщика OCI (15-20 репо)\nРешения NLnet (€35k) и EA Funds ($45.7k)"]
    B --> C["05 - 20 Марта 2027:\nСнятие 90d PVR (15 GHSA -> CVE + пресса ИБ)\nВетка А (NLnet ОК): MoU -> публичный релиз OSV/VEX и SecGym-250 (€15k)\nВетка Б (NLnet отказ): сразу подача Paper B (<=12p) в IEEE TDSC"]
    C --> D["Апрель - Июль 2027:\n01.05: окно JOSS (6 мес. репо) + 5-8 ревью Judging\nКонтур 3 (torchtitan/rl) и Контур 2 (75B+ MoE) на грантовые GPU\n10-20 OSS-репо в Edere Guard -> Norm Hardy Prize ($10k к 31.07)"]
```

---

## 2. Матрица 3 статей `Scopus Q1` (`\$0`, `0` поездок) и грантовых смет (`Zero Overlap`)

| Трек / Смета | Целевая площадка и точный портал | Уникальная зона ответственности | Жёсткие финансовые и формальные правила |
| :--- | :--- | :--- | :--- |
| **Paper S (`tenet-lab` Software)** | **`JMLR — спецтрек MLOSS`** (`Scopus Q1`) · `https://jmlr.csail.mit.edu/manudb/` (`newuser` — любой email) | Архитектура пакета `tenet-lab v0.4.5` (`Apache-2.0`, `O(1)` RAM стриминг, `CKA-GGUF/MLX`, `QR-SVD` `5.21e-9`, `425k+` HF скачиваний) на базе [paper/joss/paper.md](file:///Users/mr_a_i/Developer/personal/Small Model Lab/paper/joss/paper.md) | `\$0.00`, шаблон `jmlr2e.sty` (`5–8` стр.); в *Cover Letter* указать *"Submitted to the JMLR MLOSS special track"*. *(Резерв с `01.05.2027` — `JOSS`)* |
| **Paper A (`engram_moe_v5`)** | **`JMLR` (основной трек)** (`Scopus Q1`) · `https://jmlr.csail.mit.edu/manudb/` | Диссоциация памяти (`PLE`) и вычислений (`SwiGLU`) с сохранением 100% нативных ядер `llama.cpp / vLLM / MLX`: Парето-сдвиг `112 → 80` (`H24a`), `2×4` матрица `H24b`, `mtp.0` (`H25`), `mmap` PSS (`H26`) + микробенчмарк `Zero-HBM Host-PLE` | `\$0.00`, шаблон `jmlr2e.sty`, препринт на `HAL + Zenodo`. `Gemma-4-26B` и `Nemotron-Cascade-3` выступают строго как внешние `non-PLE MoE` контроли |
| **Paper B (`tenet_appsec_v4`)** | **`IEEE TDSC`** (`Scopus Q1` / `IEEE Xplore`) · `https://ieee.submission.researchexchange.com/journal/tdsc-cs` | Теорема и подавление FP `Paired-SAFE`, слепой `--reattack` в `OS-sandbox`, `chunked_grpo_loss`, `SecGym v0.4` (`n=80`), `24-PR H2H Edere v2` (`0%` FP), `21` реальный `GHSA` (`Fix-Bypass`) и `First-Party OSV / Execution-VEX` | **Строго `Traditional / Subscription` (`\$0.00`) и объём `<= 12` стр. в `IEEEtran.cls`** (с 13-й стр. `\$220/стр.`). Канонический DOI `Stratified-72`: **`10.5281/zenodo.25465508`** |
| **Грант `NLnet CodeSupply` (`€35,000`)** | Подан (`2027-01-130`, решения фев–март 2027) | `tree-sitter` taint slicer, экспортеры `OSV v1.6 / CycloneDX VEX` (`M1: €7k`), публичный релиз `SecGym-250` (`M2: €8k`), локальные верификаторы (`M3: €9k`), аудит `500+` пакетов (`M4: €7k`) | **Не публиковать релизы `M1/M2` до подписания `MoU`**, чтобы не потерять `€15,000` по правилу запрета ретроактивной оплаты `nlnet.nl` |
| **Гранты `EA Funds` (`\$45.7k`), `Manifund`, `Foresight` & `Norm Hardy` (`\$10k`)** | `EA` и `Manifund` поданы в дек. 2026; `Norm Hardy`: до `31.07.2027` | `EA Funds` оплачивает `living stipend` (`\$30k`) + мульти-GPU обучение `14B–32B` верификаторов (**Контур 3**); `Norm Hardy` — `Contents: Read-only` `Edere Guard` | Любые очные поездки (`Berlin AI Node` и др.) — **строго при 100% предоплаченном внешнем тревел-гранте** (`\$0` из личного кармана) |

---

## 3. Архитектура `sml/titan` (`pytorch/torchtitan`) и защита текста статей (`Docs == Code`)

1. **Контур 3 (`Subspace-Safe RLVR` → `pytorch/torchtitan/torchtitan/rl`):** строится напрямую поверх живого пакета **`torchtitan/rl`** внутри `pytorch/torchtitan` (`actors/`, `rollout/`, `trainer/`, `FSDP2 ↔ vLLM`), а **не** поверх замороженного `meta-pytorch/torchforge` (*Development paused*). Подключает наш Triton-кернел [chunked_grpo_loss.py](file:///Users/mr_a_i/Developer/personal/Small Model Lab/src/sml/kernels/chunked_grpo_loss.py) и проекционный хук $\tilde{g} = g - P_{\mathcal{A}} g$. Мульти-GPU прогон `14B–32B` запускается после одобрения гранта, переводя `Edere Guard` с платных API на собственные веса.
2. **Контур 1 (`Zero-HBM Host-PLE` → `Paper A` + PR в `pytorch/torchtitan`):** чётко разделяет (а) **системный микробенчмарк PCIe Gen5** на полноразмерной таблице `Qwen4` $W_{\text{PLE}} \in \mathbb{R}^{128 \times 160{,}003{,}584}$ (`20.48B` скаляров $\approx 267\text{ GiB}$ HBM с состояниями Adam $\to \le 34\text{ MiB}$ двухслотовый GPU ring-buffer, $t_{\text{H2D}} < 0.35\text{ ms}$) + `LazyAdamW` на CPU, и (б) каузальный претрейн пары `~1B-A0.25B ± Host-PLE` с пропорциональной таблицей (`~0.6B`), который запускается только при наличии грантового бюджета.
3. **Защита `Paper B` в `Related Work` и сборка `SecGym-250`:**
   * Обязательное сравнение в таблице с **`CVE-Bench (v1/v2)`**, **`SEC-bench`**, **`BountyBench`**, **`CyberSecEval`** (показываем их слепоту к ложным тревогам на чистом коде и `>40%` `Fix-Bypass` против наших `1:1 Paired-SAFE Twins` + `--reattack`) и отстройка от статических third-party VEX-тулов (`cdxgen`, `osv-scanner`, `Trivy`) через **`First-Party OSV v1.6`** + исполняемый **`CycloneDX VEX` (`inline_mitigations_already_exist`)**.
   * Автосборщик `SecGym-250` (4 рантайма в едином базовом образе: `Python/uv + Node/pnpm + Go + .NET`) майнит **уже пропатченные публичные коммиты `2025–2026` из `github/advisory-database` (`MIT/Apache-2.0/BSD`)**; собственные пропатченные `GHSA` (`excel-mcp-server`, `gortex`, `kicad-mcp-pro` + пропатченные из мартовских `15`) идут секцией *In-the-Wild Zero-Day & Fix-Bypass* (`0` эксплойт-контейнеров на непропатченный софт).

---

## 4. Кэш, найм в AI-лабы и 5 артефактов под визы талантов (`O-1A / EB-1A`, `UK Global Talent`, `UAE CodersHQ`)

1. **Деньги и прямой выход на найм с января:**
   * **`bounty-engine` (`Cash-First`):** охота в окне `<14d` диффов строго по платящим программам (`Google OSS VRP`, `MSRC`, `Bugcrowd`, `\$0-fee Immunefi`), плюс ведение 6 уже открытых тикетов в триаже `Google VRP` (`598263253`, `597402412`, `597252421`) и `MSRC` (`Case 211112`, `VULN-298492`, `VULN-300087`).
   * **Входящий и прямой хантинг (`TII / Falcon`, `MBZUAI IFM`, `Core42`, `Mistral`, `Aleph Alpha`, remote inference/security):** `2–3` точечных PR в `pytorch/torchtitan` и `vLLM` / `llama.cpp` + прямые письма техлидам уже в январе с портфелем (`v0.4.5`, `425k+` HF pulls, `NVIDIA #229`, Triton roofline, `21 GHSA`).
   * **`Edere Guard` Feature-Freeze:** `0` новых фич до `10–20` живых внешних OSS-установок через мейнтейнеров закрытых `GHSA` (`\$0` для Public OSS) → база под `Norm Hardy Prize (\$10,000)` к `31.07.2027`.
2. **Пять целевых доказательств под петиции виз талантов (`\$0` затрат):**
   * **Judging (`8 CFR § 204.5(h)(3)(iv)`):** регистрация рецензентом в `JOSS` (`https://joss.theoj.org/reviewer-signup.html`) + готовность рецензировать в `JMLR` и `IEEE TDSC` → набрать `5–8` публично подтверждённых ревью.
   * **Госреестр `NIST NVD` (`CVE-*`) и `Vendor Hall of Fame`:** запрашивать `Request CVE` на каждый опубликованный `GHSA` + фиксировать профили в `Google Bug Hunters Hall of Fame` и `MSRC Acknowledgments`.
   * **Независимые отраслевые СМИ (`8 CFR § 204.5(h)(3)(iii)` + `UK MC`):** за 5–7 дней до истечения 90d PVR (`5–15 марта`) по пачке из `15` AI/MCP-уязвимостей отправить эмбарго-фактшит редакторам `BleepingComputer`, `The Register`, `SecurityWeek`, `Dark Reading`.
   * **Independent Expert Letters (`3` для UK, `4–6` для US):** брать короткие 1-страничные письма у независимых мейнтейнеров крупных репо (`3k–4k+★` и апстрим `NVIDIA / PyTorch / vLLM`) сразу в неделю мержа патча/PR.
   * **Снапшоты внедрения (`§ 204.5(h)(3)(v)` + `UK OC2`):** архивировать дерево `29+` независимых сторонних HF-квантизаций, статистику установок и процент конкурса по выигранным грантам.

---

## 5. График спринтов и проверенный январский GPU Runbook (`~\$45–\$60` на январь)

| Спринт | Окно | Ключевые deliverables |
| :--- | :--- | :--- |
| **Sprint 1** | **Январь 2027** | Дописать `BF16` свип контроля `Qwen3.6` в [engram_v5_gpu.py](file:///Users/mr_a_i/Developer/personal/Small Model Lab/src/sml/evals/engram_v5_gpu.py), прогнать январскую GPU-сессию (`Paper A` `2×4 H24b` + стресс `H26` и `Paper B` `Compact-16B` на `n=80`); синхронизировать 5 квитанций `bounty-engine` в `project_facts.toml`; подать **Paper S** в **`JMLR MLOSS`**; зарегистрироваться ревьюером `JOSS`; отправить 1-й PR в `torchtitan`/`vLLM` и выйти на техлидов лаб ОАЭ/Европы |
| **Sprint 2** | **Февраль 2027** | Досчитать прунинг-бейзлайны (`MoE-Pruner`, `MC-SMoE`) и микробенчмарк `Zero-HBM Host-PLE` → обновить `HAL + Zenodo` и подать **Paper A** в **`JMLR`**; отладить в приватке автосборщик OCI на `15–20` пропатченных пакетах (**не публикуя** `SecGym-250` до ответа `NLnet`) |
| **Sprint 3** | **Март 2027** | **`5–15 марта`:** раскрытие пропатченных `GHSA` из 90d PVR → `Request CVE` + эмбарго-питч в ИБ-СМИ. По решению `NLnet`: **(а) одобрен** → подписание `MoU` и платный релиз `OSV/VEX` + `SecGym-250` (`€15k`), затем подача **Paper B** (`<=12p`) в **`IEEE TDSC`**; **(б) отказ** → немедленная подача **Paper B** (`<=12p`) в **`IEEE TDSC`** на базе `n=80 + Stratified-72 + 24-PR H2H + 21 GHSA` |
| **Sprint 4** | **Апрель — Июль** | `01.05.2027`: открытие 6-мес. окна `JOSS` + накопление `5–8` ревью *Judging* + сбор `4–5` *Independent Letters*; запуск **Контура 3** (`torchtitan/rl` `14B–32B`) и **Контура 2** (`75B+` MoE) на грантовые GPU; `10–20` внешних OSS-репо в `Edere Guard` → подача на **`Norm Hardy Prize (\$10k)`** до `31.07.2027` |

### Проверенный январский GPU Runbook (исправлены `--output-dir` и сигнатура `eval-gguf`)
1. `make pod-preflight POD_HOST=<host>` && `make pod-sync-daemon POD_HOST=<host>`
2. **Smoke (`60s`, Law 2):**
   `UV_NO_SYNC=1 SKIP_UV_SYNC=1 uv run python scripts/eval/run_engram_moe_v5_study.py --smoke --output-dir results/h24_engram_moe_v5_jan2027_smoke --qwen36-bf16-dir /mnt/nvme/tenet-lab/tenet_materialized/Qwen3.6-35B-A3B --gemma4-bf16-dir /mnt/nvme/tenet-lab/tenet_materialized/gemma-4-26B-A4B-it`
3. **Full Paper A (`H24–H26` с `factorial_2x2` в чистый `--output-dir`) + Paper B (`Compact-16B` на `SecGym v0.4`, `n=80`):**
   * `UV_NO_SYNC=1 SKIP_UV_SYNC=1 uv run python scripts/eval/run_engram_moe_v5_study.py --resume --output-dir results/h24_engram_moe_v5_jan2027 --qwen36-bf16-dir /mnt/nvme/tenet-lab/tenet_materialized/Qwen3.6-35B-A3B --gemma4-bf16-dir /mnt/nvme/tenet-lab/tenet_materialized/gemma-4-26B-A4B-it --unsanitized-compact-gguf /mnt/nvme/gguf_work/qwen4_16b_unsanitized_q4_k_m.gguf`
   * `UV_NO_SYNC=1 SKIP_UV_SYNC=1 uv run python scripts/appsec/run_secgym_h2h.py eval-gguf --enable-thinking --llama-server /mnt/nvme/llama.cpp/build/bin/llama-server --eval-jsonl results/secgym_v04/eval.jsonl --base-gguf /mnt/nvme/gguf_work/qwen4_16b_v4/Q4_K_M/Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-Q4_K_M-00001-of-00002.gguf --lora-gguf results/pro_bundles/qwen4_16b_secgym_v04/Tenet-Qwen4-16B-A3B-AppSec-Pro-v4-f16.gguf --model-label compact_16b_v4 --out-json results/appsec_eval_v4/compact_16b_secgym_v04_holdout.json`
4. `make nebius-wait-and-stop POD_MAX_WAIT_SEC=36000`
