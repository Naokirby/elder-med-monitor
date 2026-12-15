import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from elder_med_monitor.config import RAGConfig, SystemConfig  # noqa: E402
from elder_med_monitor.notify.notifier import ConsoleChannel, Notifier  # noqa: E402
from elder_med_monitor.rag.embedder import HashingEmbedder  # noqa: E402
from elder_med_monitor.rag.retriever import PersonalizedRetriever  # noqa: E402
from elder_med_monitor.system import load_profile  # noqa: E402

MED_DIR = ROOT / "data" / "medications"


@pytest.fixture(scope="session")
def profiles():
    return {p.stem: load_profile(p) for p in MED_DIR.glob("*.json")}


@pytest.fixture(params=["chroma", "memory"])
def retriever(request):
    cfg = RAGConfig(store=request.param, embedder="hashing", top_k=5, chroma_path="")
    return PersonalizedRetriever(cfg, embedder=HashingEmbedder())


@pytest.fixture
def chroma_retriever():
    return PersonalizedRetriever(RAGConfig(store="chroma", embedder="hashing", chroma_path=""), embedder=HashingEmbedder())


@pytest.fixture
def test_cfg(tmp_path):
    cfg = SystemConfig()
    cfg.rag.embedder = "hashing"
    cfg.rag.chroma_path = ""
    cfg.vlm.backend = "rule"
    cfg.keyframe_dir = str(tmp_path / "keyframes")
    cfg.notify.jsonl_path = str(tmp_path / "notifications.jsonl")
    return cfg


@pytest.fixture
def console_notifier():
    ch = ConsoleChannel()
    return Notifier(channels=[ch]), ch
