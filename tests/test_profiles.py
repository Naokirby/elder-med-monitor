"""新增／編輯長者：檔案讀寫與介面上的表單。"""
import json
import shutil
import time
from pathlib import Path

import pytest

from elder_med_monitor.profiles import (OTHER_CLASS, drug_catalog, next_elder_id, parse_caregivers, save_profile,
                                        split_list)
from elder_med_monitor.system import load_profile

MED_SRC = Path(__file__).resolve().parent.parent / "data" / "medications"


@pytest.fixture
def med_dir(tmp_path):
    d = tmp_path / "medications"
    shutil.copytree(MED_SRC, d)
    return d


def _new(**kw):
    d = {"elder_id": "E009", "name": "陳阿嬤", "age": "81", "living_alone": True, "conditions": ["高血脂"],
         "medications": [{"name": "辛伐他汀", "generic": "simvastatin", "drug_class": "statin", "dose": "20 mg"}],
         "caregivers": [{"name": "陳小華", "relation": "女兒", "channel": "console"}]}
    d.update(kw)
    return d


def test_catalog_comes_from_knowledge_base(med_dir):
    cat = drug_catalog(med_dir=med_dir)
    by = {o.generic: o for o in cat}
    assert len(cat) == 26 and by["warfarin"].drug_class == "anticoagulant_vka"
    assert by["simvastatin"].display_name == "辛伐他汀 Simvastatin"     # 沿用現有檔案的中文名
    assert "降血脂" in by["simvastatin"].class_zh


def test_text_helpers():
    assert split_list("高血壓、糖尿病, 失眠；") == ["高血壓", "糖尿病", "失眠"]
    assert parse_caregivers("王小明（兒子）、李美華(女兒)、阿珠") == [
        {"name": "王小明", "relation": "兒子", "channel": "console"},
        {"name": "李美華", "relation": "女兒", "channel": "console"},
        {"name": "阿珠", "relation": "", "channel": "console"}]


def test_save_new_and_edit(med_dir):
    assert next_elder_id(med_dir) == "E004"
    path, prof = save_profile(_new(), med_dir=med_dir)
    assert path.name == "elder_e009.json" and prof.age == 81
    assert load_profile(path).medications[0].generic == "simvastatin"   # 存出來的檔案主程式讀得回來
    with pytest.raises(ValueError, match="已經有人使用"):
        save_profile(_new(name="另一位"), med_dir=med_dir)
    save_profile(_new(name="陳阿嬤（改）", age=82), path=path, med_dir=med_dir)   # 編輯：覆寫同一個檔案
    assert load_profile(path).name == "陳阿嬤（改）" and json.loads(path.read_text("utf-8"))["age"] == 82


@pytest.mark.parametrize("bad, msg", [
    ({"elder_id": ""}, "編號"), ({"elder_id": "陳 01"}, "英文字母"), ({"name": " "}, "姓名"),
    ({"age": "八十"}, "數字"), ({"age": 0}, "1–129"), ({"medications": []}, "至少要有一項用藥"),
])
def test_validation_messages(med_dir, bad, msg):
    with pytest.raises(ValueError, match=msg):
        save_profile(_new(**bad), med_dir=med_dir)


# ---- 介面 ----
def _tk():
    try:
        import tkinter as tk

        root = tk.Tk()
        root.withdraw()
        return root
    except Exception as e:
        pytest.skip(f"無法開啟視窗：{e}")


def _run_until(root, cond, timeout=30.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        root.update()
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_gui_add_then_edit_elder(test_cfg, med_dir):
    from elder_med_monitor.app import MonitorApp
    from elder_med_monitor.tts import NullSpeaker

    test_cfg.notify.channels = ()
    root = _tk()
    app = MonitorApp(root, test_cfg, str(med_dir / "elder_002.json"), source="sim:pomelo_statin",
                     speaker=NullSpeaker(), med_dir=med_dir)
    try:
        # 1. 新增：填表、從清單選 simvastatin、存檔 → 自動切換到新長者
        ed = app.open_new_elder() or app.editor
        assert ed.v_id.get() == "E004"
        ed.v_name.set("陳阿嬤")
        ed.v_age.set("81")
        ed.v_care.set("陳小華（女兒）")
        opt = next(o for o in ed.catalog if o.generic == "simvastatin")
        ed.v_drug.set(opt.label)
        ed._on_drug_chosen()
        assert ed.v_mname.get() == "辛伐他汀 Simvastatin"   # 顯示名稱自動帶入
        ed.v_dose.set("20 mg")
        ed.add_or_update_med()
        ed.v_drug.set("某種新藥")                             # 清單外的藥：可以記錄，但標示不會提醒
        ed.add_or_update_med()
        assert [m["drug_class"] for m in ed.meds] == ["statin", OTHER_CLASS]
        assert ed.save()
        assert app.profile.elder_id == "E004" and (med_dir / "elder_e004.json").exists()
        assert any("陳阿嬤" in v for v in app.elder_box.cget("values"))
        # 新長者有降血脂藥 → 拿柚子是高風險
        assert _run_until(root, lambda: app.current is not None and app.current.profile.elder_id == "E004")
        assert app.current.level == "high"

        # 2. 編輯目前長者：刪掉降血脂藥 → 立即改用新資料
        ed = app.open_edit_elder() or app.editor
        assert str(ed.e_id.cget("state")) == "readonly"     # 編號不能改
        ed.tree.selection_set("0")
        ed.delete_med()
        assert [m["generic"] for m in ed.meds] == ["某種新藥"]
        assert ed.save()
        assert [m.generic for m in app.profile.medications] == ["某種新藥"]
        assert [m.generic for m in load_profile(med_dir / "elder_e004.json").medications] == ["某種新藥"]

        # 3. 表單錯誤：沒有姓名 → 不存檔、顯示原因
        ed = app.open_new_elder() or app.editor
        ed.v_name.set("")
        ed.v_drug.set("warfarin")
        assert not ed.save() and "姓名" in ed.error.cget("text")
        ed.destroy()
    finally:
        app.close()
