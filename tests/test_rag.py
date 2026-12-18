"""模組二：Personalized RAG。"""
import pytest
import numpy as np

from elder_med_monitor.config import RAGConfig
from elder_med_monitor.rag.embedder import HashingEmbedder
from elder_med_monitor.rag.retriever import FoodAliases, PersonalizedRetriever
from elder_med_monitor.rag.store import ChromaStore, MemoryStore


def test_hashing_embedder_normalized_and_semantic():
    e = HashingEmbedder()
    v = e.embed(["柚子與降血脂藥", "柚子與他汀類降血脂藥", "牛奶與抗生素"])
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
    assert v[0] @ v[1] > v[0] @ v[2]


def test_chroma_and_memory_store_agree():
    e = HashingEmbedder()
    docs = ["柚子 降血脂", "牛奶 抗生素", "酒 安眠藥"]
    emb = e.embed(docs)
    q = e.embed(["柚子 降血脂藥"])[0]
    res = []
    for s in (ChromaStore(collection="t_agree"), MemoryStore()):
        s.add(["a", "b", "c"], emb, docs, [{"x": 1}] * 3)
        assert s.count() == 3
        res.append(s.query(q, 2)[0][0])
    assert res == ["a", "a"]


def test_alias_expansion():
    a = FoodAliases.load(RAGConfig().aliases)
    assert a.canonical("文旦") == "柚子"
    assert a.canonical("葡萄柚") == "柚子"
    assert a.expand("柳橙") == {"柳橙": "direct", "柚子": "similar"}
    assert a.expand("grapefruit")["柚子"] == "direct"


def test_pomelo_statin_top_evidence(retriever, profiles):
    ev = retriever.retrieve(["柚子"], profiles["elder_001"])
    assert ev, "應檢索到證據"
    assert [e.eid for e in ev] == [f"E{i}" for i in range(1, len(ev) + 1)]
    assert len(ev) <= 5
    top = ev[0]
    assert top.is_valid and top.food == "柚子" and top.food_match == "direct"
    kb_ids = {e.kb_id for e in ev if e.is_valid}
    assert {"KB001", "KB003"} <= kb_ids  # simvastatin 與 amlodipine 都要被找出


def test_exact_query_only_uses_elder_meds(retriever, profiles):
    # E003 沒有吃會與柚子交互作用的藥 → 不應有有效證據
    ev = retriever.retrieve(["柚子"], profiles["elder_003"])
    assert not any(e.is_valid for e in ev)


def test_synonym_query(retriever, profiles):
    ev = retriever.retrieve(["文旦"], profiles["elder_001"])
    assert ev[0].kb_id == "KB001" and ev[0].food_match == "direct" and ev[0].query_item == "文旦"


def test_similar_item_added(retriever, profiles):
    ev = retriever.retrieve(["柳橙"], profiles["elder_001"])
    m = {e.kb_id: e.food_match for e in ev if e.is_valid}
    assert m.get("KB005") == "direct"     # 柳橙本身的規則
    assert m.get("KB001") == "similar"    # 相似項目：柚子
    # 直接命中排在相似命中之前
    order = [e.kb_id for e in ev]
    assert order.index("KB005") < order.index("KB001")


def test_no_items_no_valid_evidence(retriever, profiles):
    ev = retriever.retrieve(["蘋果"], profiles["elder_001"])
    assert not any(e.is_valid for e in ev)


def test_multiple_meds_multiple_items(retriever, profiles):
    ev = retriever.retrieve(["菠菜", "牛奶"], profiles["elder_002"])
    valid = {e.kb_id for e in ev if e.is_valid}
    assert {"KB006", "KB011"} <= valid


def test_top_k_respected(profiles):
    r = PersonalizedRetriever(RAGConfig(store="memory", embedder="hashing", top_k=2), embedder=HashingEmbedder())
    assert len(r.retrieve(["柚子", "牛奶", "酒"], profiles["elder_002"])) == 2


# ---- ChromaDB：多個檢索器同時存在、持久化重用（v0.2 修正）----
def test_two_chroma_retrievers_do_not_clobber(profiles):
    """以前第二個 ChromaStore 會刪掉第一個的 collection，導致 NotFoundError。"""
    cfg = RAGConfig(store="chroma", embedder="hashing", chroma_path="")
    r1 = PersonalizedRetriever(cfg, embedder=HashingEmbedder())
    r2 = PersonalizedRetriever(cfg, embedder=HashingEmbedder())
    assert r1.store.name != r2.store.name
    assert r1.retrieve(["柚子"], profiles["elder_001"])[0].kb_id == "KB001"
    assert r2.retrieve(["柚子"], profiles["elder_001"])[0].kb_id == "KB001"


def test_persistent_chroma_reused(tmp_path, profiles):
    cfg = RAGConfig(store="chroma", embedder="hashing", chroma_path=str(tmp_path / "db"))
    calls = []

    class CountingEmbedder(HashingEmbedder):
        def embed(self, texts):
            calls.append(len(texts))
            return super().embed(texts)

    r1 = PersonalizedRetriever(cfg, embedder=CountingEmbedder())
    first = len(calls)
    r2 = PersonalizedRetriever(cfg, embedder=CountingEmbedder())
    assert r1.store.name == r2.store.name and r2.store.count() == 20
    assert len(calls) == first  # 第二次啟動不重新嵌入知識庫
    assert r2.retrieve(["柚子"], profiles["elder_001"])[0].kb_id == "KB001"


# ---- 背景載入 BGE-M3（加快啟動）----
def test_background_embedder_waits_then_works(monkeypatch, profiles):
    import threading

    from elder_med_monitor.rag import embedder as emb_mod

    gate = threading.Event()

    class SlowBGE(HashingEmbedder):
        name = "BAAI/bge-m3"

        def __init__(self):
            gate.wait(5)
            super().__init__()

    monkeypatch.setattr(emb_mod, "BGEM3Embedder", SlowBGE)
    bg = emb_mod.BackgroundEmbedder("auto")
    assert not bg.ready and bg.name == "BAAI/bge-m3"
    r = PersonalizedRetriever(RAGConfig(store="memory", embedder="auto"), embedder=bg)  # 建立時要嵌入 → 等待
    gate.set()
    assert r.retrieve(["柚子"], profiles["elder_001"])[0].kb_id == "KB001"
    assert bg.ready


def test_background_embedder_fallback_rebuilds(monkeypatch, tmp_path, profiles):
    """BGE-M3 載入失敗時（auto）改用 hashing，檢索器要用新模型重建知識庫向量，不能混用兩種向量。"""
    import threading

    from elder_med_monitor.rag import embedder as emb_mod

    gate = threading.Event()

    class BrokenBGE:
        name = "BAAI/bge-m3"

        def __init__(self):
            gate.wait(5)
            raise OSError("no model")

    monkeypatch.setattr(emb_mod, "BGEM3Embedder", BrokenBGE)
    # 模擬「快取已存在」：先用另一個 embedder 建好同名 collection，讓建立時不必嵌入
    cfg = RAGConfig(store="chroma", embedder="auto", chroma_path=str(tmp_path / "db"))

    class FakeBGE(HashingEmbedder):
        name = "BAAI/bge-m3"

    PersonalizedRetriever(cfg, embedder=FakeBGE(dim=64))
    bg = emb_mod.BackgroundEmbedder("auto")
    r = PersonalizedRetriever(cfg, embedder=bg)
    assert r.store.count() == 20  # 直接重用快取，不等模型
    gate.set()
    ev = r.retrieve(["柚子"], profiles["elder_001"])
    assert bg.name == HashingEmbedder.name and ev[0].kb_id == "KB001"
    with pytest.raises(RuntimeError):
        b2 = emb_mod.BackgroundEmbedder("bge-m3")
        b2.wait()


def test_no_wait_uses_exact_match_while_model_loads(monkeypatch, profiles):
    """即時模式：BGE-M3 還沒載完時不等待，先用精確查詢，有效證據與風險不變。"""
    import threading

    from elder_med_monitor.rag import embedder as emb_mod
    from elder_med_monitor.vlm import RuleBasedReasoner

    gate = threading.Event()

    class SlowBGE(HashingEmbedder):
        name = "BAAI/bge-m3"

        def __init__(self):
            gate.wait(10)
            super().__init__()

    monkeypatch.setattr(emb_mod, "BGEM3Embedder", SlowBGE)
    # 先建好「快取」，讓建立檢索器時不必嵌入
    cache = PersonalizedRetriever(RAGConfig(store="memory", embedder="auto"), embedder=HashingEmbedder())
    r = PersonalizedRetriever(RAGConfig(store="memory", embedder="auto"), embedder=emb_mod.BackgroundEmbedder("auto"),
                              store=cache.store)
    r.wait_for_embedder = False
    p = profiles["elder_001"]
    t0 = __import__("time").perf_counter()
    ev = r.retrieve(["柚子"], p)
    assert __import__("time").perf_counter() - t0 < 1.0  # 沒有等模型
    assert ev[0].kb_id == "KB001" and all(e.is_valid for e in ev)
    assert RuleBasedReasoner().assess(None, p, ["柚子"], "柚子", ev).risk_level == "high"
    gate.set()
    r.embedder.wait()
    assert len(r.retrieve(["柚子"], p)) == 5  # 模型載完後恢復語意搜尋
