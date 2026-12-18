"""介面上的「新增／編輯長者」表單（Tk 視窗）。讀寫檔案交給 profiles.py。"""
from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import Callable, Optional

from .profiles import (CLASS_ZH, MED_DIR, OTHER_CLASS, DrugOption, drug_catalog, format_caregivers, next_elder_id,
                       parse_caregivers, profile_to_dict, save_profile, split_list)
from .schemas import ElderProfile

PRIMARY = "#0f766e"
PRIMARY_DARK = "#115e59"
TEXT = "#1e293b"
MUTED = "#64748b"
BG = "#f8fafc"
ERROR = "#dc2626"
WARN = "#c2410c"


class ProfileEditor(tk.Toplevel):
    """profile=None 為新增；否則編輯 path 這個檔案（編號不能改）。存好後呼叫 on_saved(path, profile)。"""

    def __init__(self, master, fonts: dict, on_saved: Callable[[Path, ElderProfile], None],
                 profile: Optional[ElderProfile] = None, path: Optional[Path] = None, med_dir: Path = MED_DIR):
        super().__init__(master)
        self.f = fonts
        self.on_saved = on_saved
        self.path = path if profile is not None else None
        self.med_dir = Path(med_dir)
        self.catalog = drug_catalog(med_dir=self.med_dir)
        self.by_label = {o.label: o for o in self.catalog}
        self.meds: list[dict] = [dict(m) for m in profile_to_dict(profile)["medications"]] if profile else []
        self._editing: Optional[int] = None   # 正在修改第幾筆用藥
        self._auto_name = ""                  # 顯示名稱是不是自動帶入的（是的話換藥時跟著換）

        self.title("編輯長者資料" if profile else "新增長者")
        self.configure(bg=BG)
        self.transient(master)
        self.resizable(True, True)
        self._build(profile)
        self._refresh_meds()
        self.update_idletasks()
        w, h = max(self.winfo_reqwidth(), 820), self.winfo_reqheight()
        x = master.winfo_rootx() + max((master.winfo_width() - w) // 2, 0)
        y = master.winfo_rooty() + max((master.winfo_height() - h) // 3, 0)
        self.geometry(f"{w}x{h}+{x}+{y}")
        try:
            self.grab_set()    # 表單開著時，主視窗不能操作（監測照常進行）
        except tk.TclError:    # 視窗還沒顯示出來時無法鎖定，不影響使用
            pass
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self.bind("<Escape>", lambda _e: self.destroy())

    # ------------------------------------------------------------------ 版面
    def _label(self, parent, text, **kw):
        return tk.Label(parent, text=text, font=kw.pop("font", self.f["small"]), bg=BG, fg=kw.pop("fg", TEXT), **kw)

    def _build(self, profile: Optional[ElderProfile]) -> None:
        pad = {"padx": 22}
        self._label(self, "編輯長者資料" if profile else "新增長者", font=self.f["h2"], fg=PRIMARY_DARK) \
            .pack(anchor="w", pady=(18, 2), **pad)
        self._label(self, "存檔後會寫入 data/medications/ 的用藥檔案，監測會立即改用新資料。", fg=MUTED) \
            .pack(anchor="w", **pad)

        # ---- 基本資料
        box = tk.Frame(self, bg=BG)
        box.pack(fill="x", pady=(14, 4), **pad)
        box.columnconfigure(1, weight=1)
        self.v_id = tk.StringVar(value=profile.elder_id if profile else next_elder_id(self.med_dir))
        self.v_name = tk.StringVar(value=profile.name if profile else "")
        self.v_age = tk.StringVar(value=str(profile.age) if profile else "75")
        self.v_alone = tk.BooleanVar(value=profile.living_alone if profile else False)
        self.v_cond = tk.StringVar(value="、".join(profile.conditions) if profile else "")
        self.v_care = tk.StringVar(value=format_caregivers(profile.caregivers) if profile else "")

        row0 = tk.Frame(box, bg=BG)
        row0.grid(row=0, column=0, columnspan=3, sticky="w", pady=4)
        self._label(row0, "編號").pack(side="left")
        self.e_id = ttk.Entry(row0, textvariable=self.v_id, width=10, font=self.f["body"])
        self.e_id.pack(side="left", padx=(8, 22))
        if profile:
            self.e_id.config(state="readonly")
        self._label(row0, "年齡").pack(side="left")
        ttk.Spinbox(row0, from_=1, to=129, textvariable=self.v_age, width=5, font=self.f["body"]) \
            .pack(side="left", padx=(8, 22))
        ttk.Style(self).configure("Form.TCheckbutton", background=BG, font=self.f["small"])
        ttk.Checkbutton(row0, text="獨居", variable=self.v_alone, style="Form.TCheckbutton").pack(side="left")

        def field_row(r, label, var, hint=""):
            self._label(box, label).grid(row=r, column=0, sticky="w", pady=4)
            e = ttk.Entry(box, textvariable=var, font=self.f["body"])
            e.grid(row=r, column=1, sticky="ew", padx=(8, 0), pady=4)
            if hint:
                self._label(box, hint, fg=MUTED, font=self.f["tiny"]).grid(row=r + 1, column=1, sticky="w", padx=(10, 0))
            return e

        self.e_name = field_row(1, "姓名", self.v_name)
        field_row(2, "疾病", self.v_cond, "用「、」分隔，例如：高血壓、糖尿病")
        field_row(4, "通知對象", self.v_care, "例如：王小明（兒子）、李美華（女兒）")

        # ---- 用藥清單
        ttk.Separator(self).pack(fill="x", pady=(12, 8), **pad)
        top = tk.Frame(self, bg=BG)
        top.pack(fill="x", **pad)
        self._label(top, "目前用藥", font=self.f["h3"]).pack(side="left")
        self._label(top, "系統用「學名」比對知識庫，請從清單選藥", fg=MUTED, font=self.f["tiny"]).pack(side="left", padx=10)

        cols = (("name", "顯示名稱", 210), ("generic", "學名", 120), ("cls", "類別", 210), ("dose", "劑量", 80),
                ("schedule", "服用時間", 110))
        self.tree = ttk.Treeview(self, columns=[c[0] for c in cols], show="headings", height=5, selectmode="browse")
        for key, text, w in cols:
            self.tree.heading(key, text=text, anchor="w")
            self.tree.column(key, width=w, anchor="w")
        self.tree.tag_configure("other", foreground=WARN)
        self.tree.pack(fill="x", pady=(6, 4), **pad)
        self.tree.bind("<<TreeviewSelect>>", self._on_pick_med)

        # ---- 新增／修改一筆用藥
        form = tk.Frame(self, bg=BG)
        form.pack(fill="x", pady=(4, 0), **pad)
        form.columnconfigure(1, weight=1)
        self.v_drug = tk.StringVar()
        self.v_mname = tk.StringVar()
        self.v_dose = tk.StringVar()
        self.v_sched = tk.StringVar()
        self._label(form, "藥物").grid(row=0, column=0, sticky="w", pady=3)
        self.cb_drug = ttk.Combobox(form, textvariable=self.v_drug, values=[o.label for o in self.catalog],
                                    font=self.f["body"], height=16)
        self.cb_drug.grid(row=0, column=1, columnspan=5, sticky="ew", padx=(8, 0), pady=3)
        self.cb_drug.bind("<<ComboboxSelected>>", self._on_drug_chosen)
        self.v_drug.trace_add("write", lambda *_: self._update_drug_hint())
        self.drug_hint = self._label(form, "", fg=MUTED, font=self.f["tiny"])
        self.drug_hint.grid(row=1, column=1, columnspan=5, sticky="w", padx=(10, 0))
        self._label(form, "顯示名稱").grid(row=2, column=0, sticky="w", pady=3)
        ttk.Entry(form, textvariable=self.v_mname, font=self.f["body"]).grid(row=2, column=1, sticky="ew", padx=(8, 14))
        self._label(form, "劑量").grid(row=2, column=2, sticky="w")
        ttk.Entry(form, textvariable=self.v_dose, width=9, font=self.f["body"]).grid(row=2, column=3, padx=(6, 14))
        self._label(form, "服用時間").grid(row=2, column=4, sticky="w")
        ttk.Entry(form, textvariable=self.v_sched, width=11, font=self.f["body"]).grid(row=2, column=5, padx=(6, 0))
        btns = tk.Frame(self, bg=BG)
        btns.pack(fill="x", pady=(8, 0), **pad)
        self.btn_add = ttk.Button(btns, text="＋ 加入用藥", command=self.add_or_update_med)
        self.btn_add.pack(side="left")
        ttk.Button(btns, text="清空欄位", command=self._clear_med_form).pack(side="left", padx=8)
        self.btn_del = ttk.Button(btns, text="刪除選取的用藥", command=self.delete_med)
        self.btn_del.pack(side="left")

        # ---- 底部
        self.error = self._label(self, "", fg=ERROR, wraplength=760, justify="left")
        self.error.pack(anchor="w", pady=(12, 0), **pad)
        bottom = tk.Frame(self, bg=BG)
        bottom.pack(fill="x", pady=(8, 18), **pad)
        tk.Button(bottom, text="儲存", font=self.f["button"], bg=PRIMARY, fg="white", activebackground=PRIMARY_DARK,
                  activeforeground="white", relief="flat", padx=26, pady=6, cursor="hand2",
                  command=self.save).pack(side="right")
        tk.Button(bottom, text="取消", font=self.f["button"], bg="#e2e8f0", fg=TEXT, relief="flat", padx=20, pady=6,
                  cursor="hand2", command=self.destroy).pack(side="right", padx=10)

    # ------------------------------------------------------------------ 用藥
    def _option(self) -> Optional[DrugOption]:
        text = self.v_drug.get().strip()
        if text in self.by_label:
            return self.by_label[text]
        low = text.lower()
        return next((o for o in self.catalog if o.generic == low), None)

    def _update_drug_hint(self) -> None:
        text = self.v_drug.get().strip()
        opt = self._option()
        if not text:
            self.drug_hint.config(text="從清單選，或直接輸入學名（例如 warfarin）", fg=MUTED)
        elif opt:
            self.drug_hint.config(text=f"類別：{opt.class_zh}", fg=MUTED)
        else:
            self.drug_hint.config(text="⚠ 知識庫沒有這個藥：可以記錄，但系統不會針對它提醒", fg=WARN)

    def _on_drug_chosen(self, _e=None) -> None:
        opt = self._option()
        if opt and (not self.v_mname.get().strip() or self.v_mname.get() == self._auto_name):
            self._auto_name = opt.display_name
            self.v_mname.set(opt.display_name)

    def _med_from_form(self) -> dict:
        text = self.v_drug.get().strip()
        if not text:
            raise ValueError("請選擇或輸入藥物")
        opt = self._option()
        generic = opt.generic if opt else text.split("──")[0].strip().lower()
        med = {"name": self.v_mname.get().strip() or (opt.display_name if opt else text),
               "generic": generic, "drug_class": opt.drug_class if opt else OTHER_CLASS}
        if self.v_dose.get().strip():
            med["dose"] = self.v_dose.get().strip()
        if self.v_sched.get().strip():
            med["schedule"] = self.v_sched.get().strip()
        return med

    def add_or_update_med(self) -> None:
        try:
            med = self._med_from_form()
        except ValueError as e:
            self.error.config(text=str(e))
            return
        dup = [i for i, m in enumerate(self.meds) if m["generic"] == med["generic"] and i != self._editing]
        if dup:
            self.error.config(text=f"{med['generic']} 已經在用藥清單裡了")
            return
        if self._editing is None:
            self.meds.append(med)
        else:
            self.meds[self._editing] = med
        self.error.config(text="")
        self._clear_med_form()
        self._refresh_meds()

    def delete_med(self) -> None:
        sel = self.tree.selection()
        if sel:
            del self.meds[int(sel[0])]
            self._clear_med_form()
            self._refresh_meds()

    def _on_pick_med(self, _e=None) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        i = int(sel[0])
        m = self.meds[i]
        opt = next((o for o in self.catalog if o.generic == m["generic"]), None)
        self._editing = i
        self.v_drug.set(opt.label if opt else m["generic"])
        self.v_mname.set(m.get("name", ""))
        self._auto_name = ""
        self.v_dose.set(m.get("dose", ""))
        self.v_sched.set(m.get("schedule", ""))
        self.btn_add.config(text="✓ 更新這筆用藥")

    def _clear_med_form(self) -> None:
        self._editing = None
        self._auto_name = ""
        for v in (self.v_drug, self.v_mname, self.v_dose, self.v_sched):
            v.set("")
        self.btn_add.config(text="＋ 加入用藥")
        self.tree.selection_remove(self.tree.selection())

    def _refresh_meds(self) -> None:
        self.tree.delete(*self.tree.get_children())
        for i, m in enumerate(self.meds):
            cls = CLASS_ZH.get(m["drug_class"], m["drug_class"])
            self.tree.insert("", "end", iid=str(i), values=(m["name"], m["generic"], cls, m.get("dose", ""),
                                                            m.get("schedule", "")),
                             tags=("other",) if m["drug_class"] == OTHER_CLASS else ())
        self._update_drug_hint()

    # ------------------------------------------------------------------ 儲存
    def form_data(self) -> dict:
        return {
            "elder_id": self.v_id.get().strip(),
            "name": self.v_name.get().strip(),
            "age": self.v_age.get().strip(),
            "living_alone": bool(self.v_alone.get()),
            "conditions": split_list(self.v_cond.get()),
            "medications": list(self.meds),
            "caregivers": parse_caregivers(self.v_care.get()),
        }

    def save(self) -> bool:
        if self.v_drug.get().strip() and self._editing is None:   # 填了藥卻忘了按「加入」
            self.add_or_update_med()
            if self.error.cget("text"):
                return False
        try:
            path, profile = save_profile(self.form_data(), self.path, self.med_dir)
        except (ValueError, OSError) as e:
            self.error.config(text=f"無法儲存：{e}")
            return False
        self.destroy()
        self.on_saved(path, profile)
        return True
