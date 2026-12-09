import gradio as gr
from PIL import Image

from src import pipeline
from src.app import build_ui, run_query, select_item


def test_run_query_and_select(text_pdf, cfg):
    pipeline.clear_cache()
    out = run_query(str(text_pdf), "Какой размер залога?", cfg)
    assert out["choices"] and "30000" in out["markdown"] and "```" in out["markdown"]
    assert isinstance(out["image"], Image.Image)
    assert "30000" in out["quote"]
    img, quote = select_item(out["choices"][-1], out["state"], cfg)
    assert isinstance(img, Image.Image) and quote


def test_not_found(text_pdf, cfg):
    out = run_query(str(text_pdf), "квантовая хромодинамика глюонов", cfg)
    assert "не найдено" in out["markdown"] and out["choices"] == []


def test_build_ui(cfg):
    assert isinstance(build_ui(cfg), gr.Blocks)
