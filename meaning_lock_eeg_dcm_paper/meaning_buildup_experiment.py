# -*- coding: utf-8 -*-
"""
意味確定（字逐次提示）実験

単語を一文字ずつ順に提示し、途中は複数の読み・語候補が残り、
lock_step の文字提示で目標語として意味が確定する。

条件: known（既知語）/ pseudo（未知疑似語）
被験者には候補語を事前に教えず、累積表示された文字列を自然に読む。

LSL マーカー（ERP 用）:
  char_onset_{known|pseudo}     … 各文字の提示開始
  word_onset_{known|pseudo}     … 第1文字（単語開始）
  meaning_lock_{known|pseudo}   … 意味確定点（主解析 t=0）
  word_offset_{known|pseudo}    … 最終文字

刺激リスト: disambiguation_items.csv
  item_id, step, char, stim_category, target_word, lock_step

表示: 累積（か→かみ→かみな→かみなり）。系列内は前の文字を消さず、次の1文字を足す。
"""

from psychopy import visual, core, event
from pylsl import StreamInfo, StreamOutlet
import random
import sys
import os
import csv
from datetime import datetime


script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

# =========================================================
# 設定
# =========================================================

# 本試験の単語（項目）数。known + pseudo の合計（各カテゴリ半分）
main_total_items = 60

items_csv = os.path.join(script_dir, "disambiguation_items.csv")

fixation_duration = 0.5
stim_duration = 0.5
isi_min = 1.0
isi_max = 1.5
inter_item_pause = 1.2

practice_item_ids = ("1", "31")

window_size = (1024, 768)
full_screen = True
screen_number = 1
text_height = 0.12

main_block_size = 80
if main_total_items % 2 != 0:
    print(f"エラー: main_total_items は偶数にしてください（現在: {main_total_items}）")
    sys.exit(1)
items_per_category = main_total_items // 2


# =========================================================
# CSV 読み込み
# =========================================================


def load_disambiguation_items(path):
    by_id = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {
            "item_id",
            "step",
            "char",
            "stim_category",
            "target_word",
            "lock_step",
        }
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            print(f"エラー: CSV に必要な列がありません: {sorted(required)}")
            sys.exit(1)
        for row in reader:
            iid = (row.get("item_id") or "").strip()
            step_s = (row.get("step") or "").strip()
            ch = (row.get("char") or "").strip()
            cat = (row.get("stim_category") or "").strip().lower()
            target = (row.get("target_word") or "").strip()
            lock_s = (row.get("lock_step") or "").strip()
            if not iid or not step_s or not ch:
                continue
            if cat not in ("known", "pseudo"):
                print(f"エラー: stim_category は known / pseudo です: {cat!r}")
                sys.exit(1)
            try:
                step = int(step_s)
                lock_step = int(lock_s)
            except ValueError:
                print(f"エラー: step / lock_step が整数ではありません item_id={iid}")
                sys.exit(1)
            by_id.setdefault(iid, []).append(
                {
                    "item_id": iid,
                    "step": step,
                    "char": ch,
                    "stim_category": cat,
                    "target_word": target,
                    "lock_step": lock_step,
                }
            )

    items = []
    for iid, steps in sorted(by_id.items(), key=lambda x: int(x[0]) if x[0].isdigit() else x[0]):
        steps = sorted(steps, key=lambda r: r["step"])
        n = len(steps)
        expected = list(range(1, n + 1))
        if [r["step"] for r in steps] != expected:
            print(f"エラー: item_id={iid} の step が 1 から連番ではありません")
            sys.exit(1)

        targets = {r["target_word"] for r in steps}
        locks = {r["lock_step"] for r in steps}
        cats = {r["stim_category"] for r in steps}
        if len(targets) != 1 or len(locks) != 1 or len(cats) != 1:
            print(f"エラー: item_id={iid} の target_word / lock_step / category が行間で不一致")
            sys.exit(1)

        target_word = targets.pop()
        lock_step = locks.pop()
        stim_category = cats.pop()
        concat = "".join(r["char"] for r in steps)
        if concat != target_word:
            print(
                f"エラー: item_id={iid} 連結 {concat!r} ≠ target_word {target_word!r}"
            )
            sys.exit(1)
        if not (1 <= lock_step <= n):
            print(f"エラー: item_id={iid} lock_step={lock_step} が範囲外（1〜{n}）")
            sys.exit(1)

        items.append(
            {
                "item_id": iid,
                "stim_category": stim_category,
                "target_word": target_word,
                "lock_step": lock_step,
                "n_steps": n,
                "steps": steps,
            }
        )
    return items


if not os.path.isfile(items_csv):
    print(f"エラー: {items_csv} がありません。")
    sys.exit(1)

all_items = load_disambiguation_items(items_csv)
known_pool = [x for x in all_items if x["stim_category"] == "known"]
pseudo_pool = [x for x in all_items if x["stim_category"] == "pseudo"]

if len(known_pool) < 1 or len(pseudo_pool) < 1:
    print(
        f"エラー: known / pseudo の刺激が必要です（"
        f"known={len(known_pool)} pseudo={len(pseudo_pool)}）"
    )
    sys.exit(1)


def select_items(pool, n):
    if n <= len(pool):
        chosen = list(pool)
        random.shuffle(chosen)
        return chosen[:n]
    print(
        f"注意: {pool[0]['stim_category']} はプール {len(pool)} 項目から "
        f"{n} 項目を重複ありで抽選します。"
    )
    return random.choices(pool, k=n)


known_use = select_items(known_pool, items_per_category)
pseudo_use = select_items(pseudo_pool, items_per_category)


def build_session_items(include_ids=None):
    if include_ids is not None:
        id_set = {str(i) for i in include_ids}
        chosen = [x for x in all_items if x["item_id"] in id_set]
        if len(chosen) != len(id_set):
            print(f"エラー: 練習用 item_id が見つかりません: {include_ids}")
            sys.exit(1)
    else:
        chosen = known_use + pseudo_use
    session = list(chosen)
    random.shuffle(session)
    return session


def item_to_trial_specs(item, phase):
    specs = []
    prefix = ""
    n_steps = item["n_steps"]
    lock_step = item["lock_step"]
    cat = item["stim_category"]
    for row in item["steps"]:
        step = row["step"]
        prefix += row["char"]
        specs.append(
            {
                "phase": phase,
                "item_id": item["item_id"],
                "stim_category": cat,
                "target_word": item["target_word"],
                "lock_step": lock_step,
                "step": step,
                "n_steps": n_steps,
                "char": row["char"],
                "cumulative_text": prefix,
                "display_text": prefix,
                "is_word_onset": step == 1,
                "is_meaning_lock": step == lock_step,
                "is_word_offset": step == n_steps,
            }
        )
    return specs


def flatten_items(items, phase):
    trials = []
    for item in items:
        trials.extend(item_to_trial_specs(item, phase))
    return trials


practice_items = build_session_items(practice_item_ids)
main_items = build_session_items()
practice_trials = flatten_items(practice_items, "practice")
main_trials = flatten_items(main_items, "main")

print(f"本試験 単語数: {len(main_items)}（known {items_per_category} + pseudo {items_per_category}）")
print(f"本試験 文字提示数: {len(main_trials)}")
print(f"練習 単語数: {len(practice_items)}  文字提示数: {len(practice_trials)}")


# =========================================================
# LSL
# =========================================================

info = StreamInfo(
    name="MarkerStream",
    type="Markers",
    channel_count=1,
    channel_format="string",
    source_id="psychopy_lexical_disambiguation_v1",
)
outlet = StreamOutlet(info)
outlet.push_sample(["experiment_ready"])
print(
    "LSL 送信開始: MarkerStream / "
    "source_id=psychopy_lexical_disambiguation_v1"
)


def push_markers(trial_spec):
    cat = trial_spec["stim_category"]
    outlet.push_sample([f"char_onset_{cat}"])
    if trial_spec["is_word_onset"]:
        outlet.push_sample([f"word_onset_{cat}"])
    if trial_spec["is_meaning_lock"]:
        outlet.push_sample([f"meaning_lock_{cat}"])
    if trial_spec["is_word_offset"]:
        outlet.push_sample([f"word_offset_{cat}"])
    outlet.push_sample(
        [
            f"item{trial_spec['item_id']}_s{trial_spec['step']}_{cat}"
        ]
    )


# =========================================================
# 結果保存
# =========================================================

result_dir = os.path.join(script_dir, "results_meaning_lock")
os.makedirs(result_dir, exist_ok=True)
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
result_csv = os.path.join(result_dir, f"meaning_lock_{timestamp}.csv")


# =========================================================
# 画面
# =========================================================

win = visual.Window(
    size=window_size,
    fullscr=full_screen,
    screen=screen_number,
    color="black",
    monitor="myMonitor",
    units="height",
)

wait_text = visual.TextStim(
    win,
    text="画面をクリックして説明を開始します。",
    height=0.07,
    color="white",
)

instruction_general = visual.TextStim(
    win,
    text=(
        "【文字逐次読み取り】\n\n"
        "ひらがなが、一文字ずつ順番に足されていきます。\n"
        "（例：か → かみ → かみな → かみなり）\n"
        "すでに出ている文字はそのまま残り、次の1文字が加わります。\n"
        "覚える単語のリストはありません。キー操作は不要です。\n\n"
        "クリックで次へ。ESCキーで中断できます。"
    ),
    height=0.056,
    color="white",
    wrapWidth=1.45,
)

instruction_practice = visual.TextStim(
    win,
    text="【練習】\n\n本試験と同じです。準備ができたらクリックしてください。",
    height=0.06,
    color="white",
    wrapWidth=1.4,
)

instruction_main = visual.TextStim(
    win,
    text=(
        f"【本試験】\n\n"
        f"単語 {len(main_items)} 項目（計 {len(main_trials)} 文字提示）です。\n"
        "各単語の文字順は固定です。準備ができたらクリックしてください。"
    ),
    height=0.058,
    color="white",
    wrapWidth=1.4,
)

break_text = visual.TextStim(
    win,
    text="休憩です。クリックで続けます。",
    height=0.065,
    color="white",
    wrapWidth=1.4,
)

fixation = visual.TextStim(win, text="+", height=0.12, color="white")
stim_text = visual.TextStim(win, text="", height=text_height, color="white")
mouse = event.Mouse(win=win, visible=True)


def run_countdown():
    for i in range(3, 0, -1):
        if event.getKeys(keyList=["escape"]):
            return False
        cd = visual.TextStim(win, text=str(i), height=0.15, color="white")
        cd.draw()
        win.flip()
        core.wait(1.0)
    win.flip()
    core.wait(0.5)
    return True


def wait_escape_poll():
    return bool(event.getKeys(keyList=["escape"]))


def _mouse_left_down():
    pressed = mouse.getPressed()
    return bool(pressed[0])


def _wait_mouse_release():
    while _mouse_left_down():
        if wait_escape_poll():
            return "escape"
        core.wait(0.005)
    return None


def wait_click_or_escape():
    """左クリックで進む。ESC で 'escape' を返す。"""
    mouse.clickReset()
    event.clearEvents()
    if _wait_mouse_release() == "escape":
        return "escape"

    while True:
        if wait_escape_poll():
            return "escape"
        pressed, _ = mouse.getPressed(getTime=True)
        if pressed[0]:
            mouse.clickReset()
            if _wait_mouse_release() == "escape":
                return "escape"
            return "click"
        core.wait(0.005)


def wait_click():
    """左クリックまで待つ。"""
    mouse.clickReset()
    if _wait_mouse_release() == "escape":
        return

    while True:
        pressed, _ = mouse.getPressed(getTime=True)
        if pressed[0]:
            mouse.clickReset()
            _wait_mouse_release()
            return
        core.wait(0.005)


def run_single_trial(trial_spec, global_trial_num, block_idx, trial_in_block, experiment_clock, trial_logs):
    if wait_escape_poll():
        return "interrupt"

    # 単語の第1文字だけ注視点。2文字目以降は前の文字列を残したまま追記する
    if trial_spec["is_word_onset"]:
        fixation.draw()
        win.flip()
        t_fix = experiment_clock.getTime()
        while (experiment_clock.getTime() - t_fix) < fixation_duration:
            if wait_escape_poll():
                return "interrupt"
            core.wait(0.005)

    stim_text.text = trial_spec["display_text"]
    stim_text.draw()
    win.flip()
    stim_onset_time = experiment_clock.getTime()
    push_markers(trial_spec)

    isi = random.uniform(isi_min, isi_max)
    trial_end = stim_onset_time + stim_duration + isi
    isi_phase_started = False
    while experiment_clock.getTime() < trial_end:
        elapsed = experiment_clock.getTime() - stim_onset_time
        if elapsed >= stim_duration and not isi_phase_started:
            isi_phase_started = True
            if trial_spec["is_word_offset"]:
                win.flip()
            else:
                stim_text.draw()
                win.flip()
        if wait_escape_poll():
            return "interrupt"
        core.wait(0.005)

    trial_logs.append(
        {
            "phase": trial_spec["phase"],
            "block": block_idx,
            "trial_in_block": trial_in_block,
            "trial": global_trial_num,
            "item_id": trial_spec["item_id"],
            "stim_category": trial_spec["stim_category"],
            "target_word": trial_spec["target_word"],
            "lock_step": trial_spec["lock_step"],
            "step": trial_spec["step"],
            "n_steps": trial_spec["n_steps"],
            "char": trial_spec["char"],
            "cumulative_text": trial_spec["cumulative_text"],
            "display_text": trial_spec["display_text"],
            "is_word_onset": trial_spec["is_word_onset"],
            "is_meaning_lock": trial_spec["is_meaning_lock"],
            "is_word_offset": trial_spec["is_word_offset"],
            "stim_onset_time": stim_onset_time,
            "isi": round(isi, 4),
        }
    )
    return "ok"


def run_item_sequence(trials, block_idx, experiment_clock, trial_logs, global_trial_num):
    trial_in_block = 0
    for spec in trials:
        trial_in_block += 1
        global_trial_num += 1
        r = run_single_trial(
            spec, global_trial_num, block_idx, trial_in_block, experiment_clock, trial_logs
        )
        if r == "interrupt":
            return global_trial_num, "interrupt"
    return global_trial_num, "ok"


def split_into_blocks(trial_list, max_trials):
    blocks = []
    current = []
    for spec in trial_list:
        if current and len(current) >= max_trials:
            if current[-1]["item_id"] != spec["item_id"]:
                blocks.append(current)
                current = []
        current.append(spec)
    if current:
        blocks.append(current)
    return blocks


def run_phase(trial_list, experiment_clock, trial_logs, global_trial_num):
    blocks = split_into_blocks(trial_list, main_block_size)
    for b, block_trials in enumerate(blocks):
        i = 0
        while i < len(block_trials):
            item_id = block_trials[i]["item_id"]
            chunk = []
            while i < len(block_trials) and block_trials[i]["item_id"] == item_id:
                chunk.append(block_trials[i])
                i += 1
            global_trial_num, status = run_item_sequence(
                chunk, b + 1, experiment_clock, trial_logs, global_trial_num
            )
            if status == "interrupt":
                return global_trial_num, True
            if i < len(block_trials):
                core.wait(inter_item_pause)
        if b < len(blocks) - 1:
            break_text.draw()
            win.flip()
            if wait_click_or_escape() == "escape":
                return global_trial_num, True
    return global_trial_num, False


# =========================================================
# 実行
# =========================================================

wait_text.draw()
win.flip()
if wait_click_or_escape() == "escape":
    win.close()
    core.quit()
    sys.exit()

instruction_general.draw()
win.flip()
if wait_click_or_escape() == "escape":
    win.close()
    core.quit()
    sys.exit()

instruction_practice.draw()
win.flip()
if wait_click_or_escape() == "escape":
    win.close()
    core.quit()
    sys.exit()

experiment_clock = core.Clock()
trial_logs = []
interrupted = False
global_trial_num = 0

if run_countdown():
    global_trial_num, interrupted = run_phase(
        practice_trials, experiment_clock, trial_logs, global_trial_num
    )

if not interrupted:
    instruction_main.draw()
    win.flip()
    if wait_click_or_escape() == "escape":
        interrupted = True
    elif run_countdown():
        global_trial_num, interrupted = run_phase(
            main_trials, experiment_clock, trial_logs, global_trial_num
        )

fieldnames = [
    "phase",
    "block",
    "trial_in_block",
    "trial",
    "item_id",
    "stim_category",
    "target_word",
    "lock_step",
    "step",
    "n_steps",
    "char",
    "cumulative_text",
    "display_text",
    "is_word_onset",
    "is_meaning_lock",
    "is_word_offset",
    "stim_onset_time",
    "isi",
]

with open(result_csv, mode="w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(trial_logs)

print(f"結果CSV: {result_csv}")

main_logs = [r for r in trial_logs if r["phase"] == "main"]
n_lock = sum(1 for r in main_logs if r["is_meaning_lock"])
status_line = "中断" if interrupted else "終了"

result = visual.TextStim(
    win,
    text=(
        f"実験{status_line}\n\n"
        f"本試験 文字提示: {len(main_logs)}\n"
        f"意味確定点: {n_lock}\n"
        f"{os.path.basename(result_csv)}\n\n"
        "クリックで終了"
    ),
    height=0.055,
    color="white",
    wrapWidth=1.5,
)
result.draw()
win.flip()
wait_click()
win.close()
core.quit()
